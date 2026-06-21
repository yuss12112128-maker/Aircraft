"""
发动机模型模块 — 速高特性

提供发动机推力随马赫数和高度变化的模型:
1. 表格插值: 由输入的 thrust = f(Mach, altitude) 二维数据表插值查询
2. 解析模型: 简化的涡扇/活塞发动机推力模型（用于缺少详细数据时）
"""

import numpy as np
from .utils import interp2d
from .atmosphere import get_atmosphere, speed_of_sound


# 参考总压恢复系数（发动机数据表对应的基准值）
_REF_INLET_RECOVERY = 0.97


class Engine:
    """
    基于速高特性数据表的发动机模型。

    通过二维数据表定义推力特性:
        thrust_table[i, j] = 推力 @ Mach=mach_grid[i], Altitude=alt_grid[j]

    使用双线性插值查询任意 (Mach, 高度) 处的可用推力。

    总压恢复修正:
        发动机实际推力受进气道总压恢复系数 σ_inlet 影响。
        T_actual = T_table * (σ_inlet / σ_ref)
        其中 σ_ref = 0.97（数据表基准值），σ_inlet 默认为 0.97。
        进气道设计越好，σ_inlet 越接近 1.0，推力损失越小。
        此效应在高速 (> M0.6) 时更为显著。

    参数:
        mach_grid: 马赫数离散点，shape (n_mach,)，单调递增
        alt_grid:  高度离散点 [m]，shape (n_alt,)，单调递增
        thrust_table: 推力 [N]，shape (n_mach, n_alt)
        inlet_pressure_recovery: 进气道总压恢复系数，0~1，默认 0.97
    """

    def __init__(self, mach_grid: np.ndarray, alt_grid: np.ndarray,
                 thrust_table: np.ndarray, name: str = "Engine",
                 inlet_pressure_recovery: float = 0.97):
        self.mach_grid = np.asarray(mach_grid, dtype=float)
        self.alt_grid = np.asarray(alt_grid, dtype=float)
        self.thrust_table = np.asarray(thrust_table, dtype=float)
        self.name = name
        self.inlet_pressure_recovery = inlet_pressure_recovery
        self._recovery_factor = inlet_pressure_recovery / _REF_INLET_RECOVERY

        # 验证维度
        expected_shape = (len(self.mach_grid), len(self.alt_grid))
        if self.thrust_table.shape != expected_shape:
            raise ValueError(
                f"thrust_table 形状 {self.thrust_table.shape} "
                f"与 (mach={len(self.mach_grid)}, alt={len(self.alt_grid)}) 不匹配"
            )

    def thrust(self, mach: float, altitude_m: float) -> float:
        """
        查询给定马赫数和高度处的可用推力（含总压恢复修正）。

        参数:
            mach: 马赫数（无量纲）
            altitude_m: 几何高度 [m]

        返回:
            可用推力 [N]
        """
        base_thrust = interp2d(
            self.mach_grid, self.alt_grid,
            self.thrust_table,
            mach, altitude_m
        )
        return base_thrust * self._recovery_factor

    def thrust_at_speed(self, tas: float, altitude_m: float) -> float:
        """
        查询给定真空速和高度处的可用推力。

        参数:
            tas: 真空速 (True Airspeed) [m/s]
            altitude_m: 几何高度 [m]

        返回:
            可用推力 [N]
        """
        a = speed_of_sound(altitude_m)
        mach = tas / a
        return self.thrust(mach, altitude_m)

    def available_thrust_curve(self, velocities: np.ndarray,
                               altitude_m: float) -> np.ndarray:
        """
        计算给定高度上一组速度对应的可用推力。

        参数:
            velocities: 真空速数组 [m/s]
            altitude_m: 高度 [m]

        返回:
            可用推力数组 [N]
        """
        a = speed_of_sound(altitude_m)
        machs = velocities / a
        thrusts = np.array([
            self.thrust(float(m), altitude_m) for m in machs
        ])
        return thrusts

    def __repr__(self) -> str:
        return (
            f"Engine('{self.name}'): "
            f"Mach ∈ [{self.mach_grid[0]:.1f}, {self.mach_grid[-1]:.1f}], "
            f"Alt ∈ [{self.alt_grid[0] / 1000:.1f}, {self.alt_grid[-1] / 1000:.1f}] km, "
            f"sigma_inlet={self.inlet_pressure_recovery:.2f}"
        )


# =============================================================================
# 解析发动机模型
# =============================================================================

class PistonEngine(Engine):
    """
    简化的活塞螺旋桨发动机模型。

    功率随高度近似变化: P(H) = P0 * (ρ/ρ0)  （假设进气压力补偿有限）
    推力由功率和效率换算: T = η * P / V

    参数:
        max_power: 海平面最大功率 [W]
        propeller_efficiency: 螺旋桨效率 η (0~1)，默认 0.8
        inlet_pressure_recovery: 进气道总压恢复系数，默认 0.97
        name: 发动机名称
    """

    def __init__(self, max_power: float, propeller_efficiency: float = 0.80,
                 inlet_pressure_recovery: float = 0.97,
                 name: str = "PistonEngine"):
        self.max_power = max_power
        self.propeller_efficiency = propeller_efficiency
        self.name = name

        # 生成简化的速高数据表供 thrust() 查询
        self._mach_grid = np.linspace(0.0, 0.6, 7)
        self._alt_grid = np.linspace(0, 10000, 11)
        self._thrust_table = np.zeros((len(self._mach_grid), len(self._alt_grid)))

        for i, mach in enumerate(self._mach_grid):
            for j, alt in enumerate(self._alt_grid):
                atm = get_atmosphere(alt)
                tas = mach * atm.speed_of_sound
                if tas > 10.0:  # 避免低速除零
                    power = self.max_power * atm.density_ratio
                    self._thrust_table[i, j] = self.propeller_efficiency * power / tas
                else:
                    self._thrust_table[i, j] = 0.0

        # 初始化基类（base thrust + recovery correction）
        super().__init__(self._mach_grid, self._alt_grid, self._thrust_table,
                         name, inlet_pressure_recovery=inlet_pressure_recovery)

    def power_at_altitude(self, altitude_m: float) -> float:
        """获取指定高度的可用功率 [W]"""
        atm = get_atmosphere(altitude_m)
        return self.max_power * atm.density_ratio

    def __repr__(self) -> str:
        return (
            f"PistonEngine('{self.name}'): "
            f"P0={self.max_power / 1000:.1f} kW, "
            f"eta_prop={self.propeller_efficiency:.2f}, "
            f"sigma_inlet={self.inlet_pressure_recovery:.2f}"
        )


class TurbojetEngine(Engine):
    """
    简化的涡喷/涡扇发动机模型。

    推力随高度近似变化: T(H) = T0 * (ρ/ρ0)^n
    推力随马赫数近似变化: T(M) = T0 * f(M)

    参数:
        sea_level_thrust: 海平面静止推力 [N]
        bypass_ratio: 涵道比 (0=纯涡喷, 5~10=大涵道比涡扇)
        density_exponent: 推力随密度变化指数，默认 1.0（涡喷），涡扇可用 0.7~0.9
        inlet_pressure_recovery: 进气道总压恢复系数，默认 0.97
        name: 发动机名称
    """

    def __init__(self, sea_level_thrust: float,
                 bypass_ratio: float = 0.0,
                 density_exponent: float = 1.0,
                 inlet_pressure_recovery: float = 0.97,
                 name: str = "TurbojetEngine"):
        self.sea_level_thrust = sea_level_thrust
        self.bypass_ratio = bypass_ratio
        self.density_exponent = density_exponent
        self.name = name

        # 生成速高数据表
        self._mach_grid = np.linspace(0.0, 0.9, 10)
        self._alt_grid = np.linspace(0, 15000, 16)
        self._thrust_table = np.zeros((len(self._mach_grid), len(self._alt_grid)))

        for i, mach in enumerate(self._mach_grid):
            for j, alt in enumerate(self._alt_grid):
                atm = get_atmosphere(alt)
                # 推力模型: T = T0 * (ρ/ρ0)^n * f(M)
                density_factor = atm.density_ratio ** self.density_exponent
                # 简化的马赫数效应（涡扇推力随马赫数先增后减）
                mach_factor = 1.0 - 0.3 * mach ** 2
                self._thrust_table[i, j] = (
                    self.sea_level_thrust * density_factor * mach_factor
                )

        super().__init__(self._mach_grid, self._alt_grid, self._thrust_table,
                         name, inlet_pressure_recovery=inlet_pressure_recovery)

    def __repr__(self) -> str:
        return (
            f"TurbojetEngine('{self.name}'): "
            f"T0={self.sea_level_thrust / 1000:.1f} kN, "
            f"BPR={self.bypass_ratio:.1f}, "
            f"sigma_inlet={self.inlet_pressure_recovery:.2f}"
        )


# =============================================================================
# 工厂函数 — 从外部文件加载发动机数据
# =============================================================================

def load_engine_from_excel(filepath: str, name: str = "Engine",
                          inlet_pressure_recovery: float = 0.97) -> Engine:
    """
    从 Excel 文件加载发动机速高特性表。

    Excel 格式要求 (Sheet1):
        - 第一行: 高度 (km)，B1 开始 (A1 可为标签)
        - 第一列: 马赫数，A2 开始
        - 中间区域: 推力 [N]，shape = (n_mach, n_alt)

    参数:
        filepath: Excel 文件路径 (.xlsx)
        name: 发动机名称
        inlet_pressure_recovery: 进气道总压恢复系数，默认 0.97

    返回:
        Engine 对象（基于表格插值）

    使用示例:
        engine = load_engine_from_excel("data/engines/turbofan_engine.xlsx")
    """
    from openpyxl import load_workbook

    wb = load_workbook(filepath, data_only=True)
    ws = wb.active

    # 读取所有数据
    rows = list(ws.iter_rows(min_row=1, values_only=True))
    if len(rows) < 3:
        raise ValueError(f"Excel 文件 {filepath} 数据不足（至少需要 2x2 数据区域）")

    # 第一行: 高度值 (跳过 A1 标签)
    alt_km = []
    for cell in rows[0][1:]:
        if cell is not None and isinstance(cell, (int, float)):
            alt_km.append(float(cell))
    if len(alt_km) < 2:
        raise ValueError(f"无法从第一行读取高度值，请检查 Excel 格式")

    # 第一列: 马赫数 (从第二行开始), 其余列为推力
    mach_list, thrust_rows = [], []
    for row in rows[1:]:
        if row[0] is None or not isinstance(row[0], (int, float)):
            continue
        mach_list.append(float(row[0]))
        thrust_row = []
        for cell in row[1:1 + len(alt_km)]:
            if cell is None or not isinstance(cell, (int, float)):
                thrust_row.append(0.0)
            else:
                thrust_row.append(float(cell))
        if len(thrust_row) == len(alt_km):
            thrust_rows.append(thrust_row)

    if len(mach_list) < 2 or len(thrust_rows) < 2:
        raise ValueError(f"无法从 Excel 读取足够的马赫数/推力数据")

    mach_grid = np.array(mach_list)
    alt_grid = np.array(alt_km) * 1000.0  # km → m
    thrust_table = np.array(thrust_rows)

    return Engine(mach_grid, alt_grid, thrust_table, name=name,
                  inlet_pressure_recovery=inlet_pressure_recovery)
