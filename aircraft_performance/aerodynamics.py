"""
气动模型模块 — 升阻极曲线

支持两种极曲线表示方式:
1. ParabolicPolar:  CD = CD0 + K * CL²（抛物线极曲线）
2. TabulatedPolar: 离散 (CL, CD) 数据点插值
"""

import numpy as np
from abc import ABC, abstractmethod
from .utils import interp1d


class LiftDragPolar(ABC):
    """升阻极曲线抽象基类"""

    @abstractmethod
    def cd(self, cl: float) -> float:
        """给定升力系数 CL，返回阻力系数 CD"""
        ...

    @abstractmethod
    def lift_drag_ratio(self, cl: float) -> float:
        """给定升力系数 CL，返回升阻比 CL/CD"""
        ...

    @abstractmethod
    def cl_for_max_ld(self) -> float:
        """返回最大升阻比对应的 CL"""
        ...

    @abstractmethod
    def max_lift_drag_ratio(self) -> float:
        """返回最大升阻比 K_max = (CL/CD)_max"""
        ...


# =============================================================================
# 抛物线极曲线
# =============================================================================

class ParabolicPolar(LiftDragPolar):
    """
    抛物线升阻极曲线: CD = CD0 + K * CL²

    参数:
        cd0: 零升阻力系数
        k:   诱导阻力因子 (k = 1 / (π * AR * e))
             也可直接给定 k，或通过展弦比 AR 和 Oswald 效率因子 e 计算。

    使用示例:
        polar = ParabolicPolar(cd0=0.025, ar=8.0, e=0.8)
        polar = ParabolicPolar(cd0=0.025, k=0.05)  # 直接给定 k
    """

    def __init__(self, cd0: float, k: float | None = None,
                 ar: float | None = None, e: float | None = None):
        """
        初始化抛物线极曲线。

        可选用 k 直接给定，或通过 ar 和 e 计算 k = 1/(π * AR * e)。
        """
        if k is not None:
            self._k = k
        elif ar is not None and e is not None:
            self._k = 1.0 / (np.pi * ar * e)
        else:
            raise ValueError(
                "必须提供 k（诱导阻力因子），"
                "或同时提供 ar（展弦比）和 e（Oswald 效率因子）"
            )

        self.cd0 = cd0
        self.k = self._k

    @property
    def ar(self) -> float | None:
        """展弦比（若由 k 反推则有假设效率的不确定性）"""
        return None  # 无法反推，因为 e 未知

    def cd(self, cl: float) -> float:
        return self.cd0 + self.k * cl ** 2

    def lift_drag_ratio(self, cl: float) -> float:
        cd_val = self.cd(cl)
        if cd_val == 0.0:
            return float('inf')
        return cl / cd_val

    def cl_for_max_ld(self) -> float:
        """
        最大升阻比对应的 CL。

        对 CD = CD0 + K*CL²:
        d/dCL (CL/CD) = 0  →  CL* = sqrt(CD0 / K)

        此时: CD* = 2*CD0,  Kmax = 1 / (2*sqrt(CD0*K))
        """
        return np.sqrt(self.cd0 / self.k)

    def max_lift_drag_ratio(self) -> float:
        """最大升阻比 K_max"""
        return 1.0 / (2.0 * np.sqrt(self.cd0 * self.k))

    def cl_for_min_power(self) -> float:
        """
        最小需用功率对应的 CL。

        需用功率 Pr = D * V ∝ CD * CL^(-3/2)
        对抛物线极曲线: CL_min_power = sqrt(3 * CD0 / K)
        """
        return np.sqrt(3.0 * self.cd0 / self.k)

    def cl_for_min_thrust(self) -> float:
        """
        最小需用推力对应的 CL（与最大升阻比相同）。
        Treq ∝ CD/CL，最小 Treq 出现在 (CL/CD)max 处。
        """
        return self.cl_for_max_ld()

    def __repr__(self) -> str:
        cl_star = self.cl_for_max_ld()
        return (
            f"ParabolicPolar(CD0={self.cd0:.4f}, K={self.k:.4f})\n"
            f"  Kmax = {self.max_lift_drag_ratio():.2f}"
            f" @ CL* = {cl_star:.3f}"
        )


# =============================================================================
# 表格插值极曲线
# =============================================================================

class TabulatedPolar(LiftDragPolar):
    """
    离散数据点插值的升阻极曲线。

    参数:
        cl_array: 升力系数数组
        cd_array: 阻力系数数组（与 cl_array 一一对应）

    使用示例:
        cl_data = np.array([0.0, 0.2, 0.5, 0.8, 1.0, 1.2])
        cd_data = np.array([0.02, 0.022, 0.035, 0.06, 0.10, 0.15])
        polar = TabulatedPolar(cl_data, cd_data)
    """

    def __init__(self, cl_array: np.ndarray, cd_array: np.ndarray):
        cl_array = np.asarray(cl_array, dtype=float)
        cd_array = np.asarray(cd_array, dtype=float)

        if len(cl_array) != len(cd_array):
            raise ValueError(f"CL 和 CD 数组长度必须相同: {len(cl_array)} vs {len(cd_array)}")
        if len(cl_array) < 3:
            raise ValueError("至少需要 3 个数据点")

        self.cl_array = cl_array
        self.cd_array = cd_array

        # 预计算升阻比
        with np.errstate(divide='ignore', invalid='ignore'):
            self._ld_array = np.where(cd_array > 0, cl_array / cd_array, 0.0)

        # 找到最大升阻比
        self._max_ld_idx = int(np.argmax(self._ld_array))
        self._max_ld = float(self._ld_array[self._max_ld_idx])
        self._cl_max_ld = float(cl_array[self._max_ld_idx])

    def cd(self, cl: float) -> float:
        cl = float(cl)
        if cl < self.cl_array[0] or cl > self.cl_array[-1]:
            raise ValueError(f"CL={cl:.4f} 超出数据范围 [{self.cl_array[0]:.4f}, {self.cl_array[-1]:.4f}]")
        return float(interp1d(self.cl_array, self.cd_array, cl))

    def lift_drag_ratio(self, cl: float) -> float:
        cd_val = self.cd(cl)
        if cd_val == 0.0:
            return float('inf')
        return cl / cd_val

    def cl_for_max_ld(self) -> float:
        return self._cl_max_ld

    def max_lift_drag_ratio(self) -> float:
        return self._max_ld

    def cl_for_min_power(self) -> float:
        """
        最小需用功率对应的 CL。
        对于表格数据，通过数值搜索 CD/CL^(3/2) 的最小值来确定。
        """
        # Pr ∝ CD * CL^(-3/2)，在离散点上搜索
        cl_fine = np.linspace(self.cl_array[0], self.cl_array[-1], 1000)
        cd_fine = np.array([self.cd(cl) for cl in cl_fine])
        # 等效：最小化 CD / CL^(3/2)（忽略常数系数）
        with np.errstate(divide='ignore', invalid='ignore'):
            power_factor = cd_fine / (cl_fine ** 1.5)
        best_idx = int(np.nanargmin(power_factor))
        return float(cl_fine[best_idx])

    def __repr__(self) -> str:
        return (
            f"TabulatedPolar(n={len(self.cl_array)}, "
            f"CL∈[{self.cl_array[0]:.2f}, {self.cl_array[-1]:.2f}])\n"
            f"  Kmax = {self.max_lift_drag_ratio():.2f}"
            f" @ CL* = {self.cl_for_max_ld():.3f}"
        )


# =============================================================================
# 工厂函数 — 从外部文件加载极曲线
# =============================================================================

def load_polar_from_csv(filepath: str) -> TabulatedPolar:
    """
    从 CSV 文件加载升阻极曲线。

    CSV 格式要求:
        - 两列数据: CL, CD
        - 第一行为表头（自动跳过，如果第一行无法转为 float）
        - CL 必须单调递增

    参数:
        filepath: CSV 文件路径

    返回:
        TabulatedPolar 对象

    使用示例:
        polar = load_polar_from_csv("data/polars/my_airfoil.csv")
    """
    import csv
    import os

    cl_list, cd_list = [], []

    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        for row in reader:
            # 跳过空行
            if not row or all(c.strip() == '' for c in row):
                continue
            try:
                cl_val = float(row[0])
                cd_val = float(row[1])
                cl_list.append(cl_val)
                cd_list.append(cd_val)
            except (ValueError, IndexError):
                # 表头行或无效行，跳过
                continue

    if len(cl_list) < 3:
        raise ValueError(
            f"从 {filepath} 读取的有效数据点不足 3 个，"
            f"请检查文件格式（需要 CL, CD 两列数据）"
        )

    cl_array = np.array(cl_list)
    cd_array = np.array(cd_list)

    # 确保 CL 单调递增
    if not np.all(np.diff(cl_array) > 0):
        sort_idx = np.argsort(cl_array)
        cl_array = cl_array[sort_idx]
        cd_array = cd_array[sort_idx]

    return TabulatedPolar(cl_array, cd_array)
