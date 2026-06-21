"""
平飞性能计算模块

定常平飞基本关系:
    L = W   →   CL = 2W / (ρ * V² * S)
    D = T   →   Treq = 0.5 * ρ * V² * S * CD

功能:
- 需用推力 / 可用推力计算
- 最大/最小平飞速度
- 巡航性能（最大航程、最大航时）
- 速度包线
- Breguet 航程/航时公式
"""

import os
import numpy as np
from .aircraft import Aircraft
from .atmosphere import get_atmosphere, speed_of_sound
from .utils import GRAVITY, find_root_bracket, find_root_bracket_multi


# =============================================================================
# 飞行包线计算配置 — 修改此处改变高度步长
# =============================================================================

ALTITUDE_STEP = 1000.0      # 高度计算步长 [m]，默认 1000 m，减小可获更精细包线
CEILING_TOLERANCE = 50.0    # 升限搜索精度 [m]
V_MIN_FACTOR = 1.2          # V_min = V_MIN_FACTOR * V_stall，安全余量系数，> 1.0


# =============================================================================
# 辅助函数
# =============================================================================

def calc_cl(aircraft: Aircraft, velocity: float, altitude_m: float) -> float:
    """
    由定常平飞条件计算升力系数。

    L = W  →  CL = 2W / (ρ * V² * S)
    """
    atm = get_atmosphere(altitude_m)
    return (2.0 * aircraft.weight) / (atm.density * velocity ** 2 * aircraft.wing_area)


def calc_velocity_from_cl(aircraft: Aircraft, cl: float, altitude_m: float) -> float:
    """
    由升力系数反算平飞速度。

    V = sqrt(2W / (ρ * S * CL))
    """
    atm = get_atmosphere(altitude_m)
    return np.sqrt((2.0 * aircraft.weight) / (atm.density * aircraft.wing_area * cl))


# =============================================================================
# 需用推力 (Required Thrust)
# =============================================================================

def required_thrust(aircraft: Aircraft, velocity: float, altitude_m: float) -> float:
    """
    计算定常平飞需用推力。

    由平飞关系:
        Treq = D = 0.5 * ρ * V² * S * CD(CL)
    其中 CL = 2W / (ρ * V² * S)

    对于抛物线极曲线 CD = CD0 + K*CL²:
        Treq = 0.5*ρ*V²*S*CD0 + 2*K*W²/(ρ*V²*S)
    第一项为零升阻力，第二项为诱导阻力。
    """
    atm = get_atmosphere(altitude_m)
    cl = calc_cl(aircraft, velocity, altitude_m)
    cd = aircraft.polar.cd(cl)
    return 0.5 * atm.density * velocity ** 2 * aircraft.wing_area * cd


def required_thrust_curve(aircraft: Aircraft, altitude_m: float,
                          velocities: np.ndarray) -> np.ndarray:
    """
    计算给定高度上一组速度对应的需用推力。

    参数:
        aircraft: Aircraft 对象
        altitude_m: 高度 [m]
        velocities: 真空速数组 [m/s]

    返回:
        需用推力数组 [N]
    """
    return np.array([required_thrust(aircraft, v, altitude_m) for v in velocities])


def required_power(aircraft: Aircraft, velocity: float, altitude_m: float) -> float:
    """
    需用功率 Pr = Treq * V [W]
    """
    return required_thrust(aircraft, velocity, altitude_m) * velocity


# =============================================================================
# 可用推力 (Available Thrust)
# =============================================================================

def available_thrust(aircraft: Aircraft, velocity: float, altitude_m: float) -> float:
    """
    查询发动机在给定速度和高度下的可用推力。
    """
    return aircraft.engine.thrust_at_speed(velocity, altitude_m)


def available_thrust_curve(aircraft: Aircraft, altitude_m: float,
                           velocities: np.ndarray) -> np.ndarray:
    """
    计算给定高度上一组速度对应的可用推力。
    """
    return aircraft.engine.available_thrust_curve(velocities, altitude_m)


def excess_thrust(aircraft: Aircraft, velocity: float, altitude_m: float) -> float:
    """
    剩余推力 ΔT = Tavail - Treq [N]

    正值表示有加速/爬升能力，负值表示无法维持平飞。
    """
    return available_thrust(aircraft, velocity, altitude_m) - required_thrust(
        aircraft, velocity, altitude_m
    )


# =============================================================================
# 特征速度
# =============================================================================

def stall_speed(aircraft: Aircraft, altitude_m: float,
                cl_max: float | None = None) -> float:
    """
    计算失速速度（最小平飞速度）。

    V_stall = sqrt(2W / (ρ * S * CLmax))

    参数:
        cl_max: 最大升力系数，默认使用 aircraft.cl_max
    """
    if cl_max is None:
        cl_max = aircraft.cl_max
    atm = get_atmosphere(altitude_m)
    return np.sqrt((2.0 * aircraft.weight) / (atm.density * aircraft.wing_area * cl_max))


def cruise_speed_max_ld(aircraft: Aircraft, altitude_m: float) -> float:
    """
    最大升阻比对应的巡航速度（最大航程巡航速度，对喷气机）。

    出现在最小需用推力点，即 (CL/CD)max 处。
    V = sqrt(2W / (ρ * S * CL*))
    """
    cl_star = aircraft.polar.cl_for_max_ld()
    return calc_velocity_from_cl(aircraft, cl_star, altitude_m)


def cruise_speed_min_power(aircraft: Aircraft, altitude_m: float) -> float:
    """
    最小需用功率对应的巡航速度（最大航时巡航速度，对所有类型）。

    对螺旋桨飞机也是最大航程巡航速度（因为 SFC 基于功率）。
    """
    cl_mp = aircraft.polar.cl_for_min_power()
    return calc_velocity_from_cl(aircraft, cl_mp, altitude_m)


def max_level_speed(aircraft: Aircraft, altitude_m: float,
                    v_guess: float | None = None) -> float | None:
    """
    求解最大平飞速度（Treq = Tavail 的高速交点）。

    从略高于失速的速度开始搜索，寻找剩余推力由正转负的高速交点。

    参数:
        v_guess: 搜索上界，默认为 0.9 倍声速
    """
    a = speed_of_sound(altitude_m)
    if v_guess is None:
        v_guess = 0.9 * a

    v_stall = stall_speed(aircraft, altitude_m)
    # 从略高于失速速度开始搜索（不用 V_max_ld，因为近升限时剩余推力
    # 峰值可能在 V_max_ld 以下）
    v_low = v_stall * 1.15

    if v_low >= v_guess:
        return None

    def delta_t(v):
        return excess_thrust(aircraft, v, altitude_m)

    # 调整边界: 若下界已为负，说明升限附近，向下扩展到失速速度
    if delta_t(v_low) < 0:
        v_low = v_stall * 1.02
        if delta_t(v_low) < 0:
            return None  # 失速速度处也为负，已超过升限

    # 若上界为正，向上扩展 (不太可能发生，但作保护)
    if delta_t(v_guess) > 0:
        v_guess = 0.95 * a

    root = find_root_bracket(delta_t, v_low, v_guess, n_points=200)
    return root


def min_level_speed(aircraft: Aircraft, altitude_m: float,
                    cl_max: float | None = None) -> float:
    """
    最小平飞速度。

    由最大升力系数限制（失速速度 × 安全余量 1.2）。
    """
    return stall_speed(aircraft, altitude_m, cl_max) * V_MIN_FACTOR


# =============================================================================
# 速度包线
# =============================================================================

class SpeedEnvelope:
    """
    平飞速度包线结果。

    属性:
        altitude_m: 高度 [m]
        v_stall:    失速速度 [m/s]
        v_min:      最小平飞速度（1.2 × V_stall）[m/s]
        v_max:      最大平飞速度（Treq=Tavail 交点）[m/s]
        v_max_ld:   最大升阻比速度（最大航程，喷气）[m/s]
        v_min_power: 最小功率速度（最大航时）[m/s]
    """

    def __init__(self, aircraft: Aircraft, altitude_m: float,
                 cl_max: float | None = None):
        self.altitude_m = altitude_m
        self._a = speed_of_sound(altitude_m)  # 声速，用于 Ma 换算
        self.v_stall = stall_speed(aircraft, altitude_m, cl_max)
        self.v_min = self.v_stall * V_MIN_FACTOR
        self.v_max = max_level_speed(aircraft, altitude_m)
        self.v_max_ld = cruise_speed_max_ld(aircraft, altitude_m)
        self.v_min_power = cruise_speed_min_power(aircraft, altitude_m)
        self.aircraft_name = aircraft.name

    # ---- 马赫数属性 ----
    @property
    def v_stall_mach(self) -> float:
        return self.v_stall / self._a

    @property
    def v_min_mach(self) -> float:
        return self.v_min / self._a

    @property
    def v_max_mach(self) -> float | None:
        return self.v_max / self._a if self.v_max is not None else None

    @property
    def v_max_ld_mach(self) -> float:
        return self.v_max_ld / self._a

    @property
    def v_min_power_mach(self) -> float:
        return self.v_min_power / self._a

    def __repr__(self) -> str:
        lines = [
            f"Speed Envelope for '{self.aircraft_name}' @ {self.altitude_m:.0f} m",
            f"  V_stall     = {self.v_stall:.1f} m/s  (M={self.v_stall_mach:.3f})",
            f"  V_min ({V_MIN_FACTOR:.1f}Vs) = {self.v_min:.1f} m/s  (M={self.v_min_mach:.3f})",
        ]
        if self.v_max is not None:
            lines.append(
                f"  V_max       = {self.v_max:.1f} m/s  (M={self.v_max_mach:.3f})"
            )
        else:
            lines.append("  V_max       = N/A (Treq > Tavail 在整个速度范围)")
        lines.append(
            f"  V_max_L/D   = {self.v_max_ld:.1f} m/s  (M={self.v_max_ld_mach:.3f})  [max range, jet]"
        )
        lines.append(
            f"  V_min_power = {self.v_min_power:.1f} m/s  (M={self.v_min_power_mach:.3f})  [max endurance]"
        )
        return "\n".join(lines)


# =============================================================================
# Breguet 航程与航时
# =============================================================================

def range_breguet_jet(aircraft: Aircraft, altitude_m: float,
                      fuel_mass: float, sfc: float) -> float:
    """
    Breguet 航程公式 — 喷气飞机。

    假设在恒定 CL（因而恒定 L/D）下巡航。

    R = (V / sfc) * (L/D) * ln(m0 / m1)

    参数:
        aircraft: 飞行器（初始质量 = m0）
        altitude_m: 巡航高度 [m]
        fuel_mass: 可用燃油质量 [kg]
        sfc: 单位推力燃油消耗率 [kg/(N·s)] 或 [N/(N·s)]

    返回:
        航程 [m]

    注: 使用最大升阻比巡航速度 V_max_ld，假定保持 (L/D)max 不变。
        实际飞行中因质量变化 V 会逐渐减小,本公式使用初始 V 作为近似。
    """
    m0 = aircraft.mass
    m1 = m0 - fuel_mass

    if m1 <= 0:
        raise ValueError(f"燃油质量 {fuel_mass} 超过总质量 {m0}")

    v_cruise = cruise_speed_max_ld(aircraft, altitude_m)
    ld_max = aircraft.polar.max_lift_drag_ratio()

    range_m = (v_cruise / sfc) * ld_max * np.log(m0 / m1)
    return range_m


def range_breguet_prop(aircraft: Aircraft, altitude_m: float,
                       fuel_mass: float, sfc: float) -> float:
    """
    Breguet 航程公式 — 螺旋桨飞机。

    R = (η / sfc) * (L/D) * ln(m0 / m1)

    参数:
        aircraft: 飞行器
        altitude_m: 巡航高度 [m]
        fuel_mass: 可用燃油质量 [kg]
        sfc: 单位功率燃油消耗率 [kg/(W·s)]

    返回:
        航程 [m]

    注: 使用最大升阻比以获得最大航程。
        η 为螺旋桨效率，由 PistonEngine 提供。
    """
    from .propulsion import PistonEngine

    m0 = aircraft.mass
    m1 = m0 - fuel_mass

    if m1 <= 0:
        raise ValueError(f"燃油质量 {fuel_mass} 超过总质量 {m0}")

    ld_max = aircraft.polar.max_lift_drag_ratio()

    if isinstance(aircraft.engine, PistonEngine):
        eta = aircraft.engine.propeller_efficiency
    else:
        eta = 0.80  # 默认螺旋桨效率

    range_m = (eta / sfc) * ld_max * np.log(m0 / m1)
    return range_m


def endurance_breguet_jet(aircraft: Aircraft, altitude_m: float,
                          fuel_mass: float, sfc: float) -> float:
    """
    Breguet 航时公式 — 喷气飞机。

    在最小需用推力（最大 L/D）点巡航时航时最大。

    E = (1 / sfc) * (L/D) * ln(m0 / m1)

    参数:
        aircraft: 飞行器
        altitude_m: 巡航高度 [m]
        fuel_mass: 可用燃油质量 [kg]
        sfc: 单位推力燃油消耗率 [kg/(N·s)]

    返回:
        航时 [s]
    """
    m0 = aircraft.mass
    m1 = m0 - fuel_mass

    if m1 <= 0:
        raise ValueError(f"燃油质量 {fuel_mass} 超过总质量 {m0}")

    ld_max = aircraft.polar.max_lift_drag_ratio()

    endurance_s = (1.0 / sfc) * ld_max * np.log(m0 / m1)
    return endurance_s


def endurance_breguet_prop(aircraft: Aircraft, altitude_m: float,
                           fuel_mass: float, sfc: float) -> float:
    """
    Breguet 航时公式 — 螺旋桨飞机。

    在最小需用功率点巡航时航时最大。

    E = (η / sfc) * (CL^1.5 / CD) * sqrt(2ρS) * (1/sqrt(m1) - 1/sqrt(m0))

    参数:
        aircraft: 飞行器（初始质量）
        altitude_m: 巡航高度 [m]
        fuel_mass: 可用燃油质量 [kg]
        sfc: 单位功率燃油消耗率 [kg/(W·s)]

    返回:
        航时 [s]
    """
    from .propulsion import PistonEngine

    m0 = aircraft.mass
    m1 = m0 - fuel_mass

    if m1 <= 0:
        raise ValueError(f"燃油质量 {fuel_mass} 超过总质量 {m0}")

    atm = get_atmosphere(altitude_m)
    cl_mp = aircraft.polar.cl_for_min_power()
    cd_mp = aircraft.polar.cd(cl_mp)

    if isinstance(aircraft.engine, PistonEngine):
        eta = aircraft.engine.propeller_efficiency
    else:
        eta = 0.80

    factor = (cl_mp ** 1.5 / cd_mp) * np.sqrt(2.0 * atm.density * aircraft.wing_area)

    endurance_s = (eta / sfc) * factor * (
        1.0 / np.sqrt(m1 * GRAVITY) - 1.0 / np.sqrt(m0 * GRAVITY)
    )
    return endurance_s


# =============================================================================
# 综合性能报告
# =============================================================================

def performance_report(aircraft: Aircraft, altitude_m: float,
                       fuel_mass: float = 0.0,
                       sfc_jet: float | None = None,
                       sfc_prop: float | None = None,
                       cl_max: float | None = None) -> str:
    """
    生成综合平飞性能报告。

    参数:
        aircraft: Aircraft 对象
        altitude_m: 高度 [m]
        fuel_mass: 燃油质量（用于航程/航时计算，0 则跳过）
        sfc_jet: 喷气发动机 SFC [kg/(N·s)]
        sfc_prop: 螺旋桨 SFC [kg/(W·s)]
        cl_max: 最大升力系数

    返回:
        格式化的多行报告字符串
    """
    atm = get_atmosphere(altitude_m)
    env = SpeedEnvelope(aircraft, altitude_m, cl_max)
    ld_max = aircraft.polar.max_lift_drag_ratio()
    cl_star = aircraft.polar.cl_for_max_ld()

    lines = [
        "=" * 60,
        f"  平飞性能报告 - {aircraft.name}",
        "=" * 60,
        "",
        f"飞行条件: 高度 = {altitude_m:.0f} m, ISA 标准大气",
        f"  密度比 sigma = {atm.density_ratio:.4f}",
        f"  温度   T = {atm.temperature:.2f} K",
        f"  声速   a = {atm.speed_of_sound:.1f} m/s",
        "",
        f"飞行器参数:",
        f"  质量   m = {aircraft.mass:.0f} kg",
        f"  翼载 W/S = {aircraft.wing_loading:.1f} N/m2",
        f"  翼面积 S = {aircraft.wing_area:.1f} m2",
        f"  最大升阻比 Kmax = {ld_max:.2f} (CL*={cl_star:.3f})",
        "",
        "速度包线:",
        f"  V_stall  = {env.v_stall:.1f} m/s  (M={env.v_stall_mach:.3f})",
        f"  V_min    = {env.v_min:.1f} m/s  (M={env.v_min_mach:.3f})",
    ]
    if env.v_max is not None:
        a = atm.speed_of_sound
        mach_max = env.v_max / a
        lines.append(
            f"  V_max    = {env.v_max:.1f} m/s  (M={mach_max:.3f})"
        )
    else:
        lines.append("  V_max    = N/A（Treq 始终 > Tavail）")

    lines += [
        f"  V_最大航程 = {env.v_max_ld:.1f} m/s  (M={env.v_max_ld_mach:.3f})",
        f"  V_最大航时 = {env.v_min_power:.1f} m/s  (M={env.v_min_power_mach:.3f})",
        "",
        "需用推力 @ 特征速度:",
        f"  Treq(V_stall)    = {required_thrust(aircraft, env.v_stall, altitude_m):.1f} N",
        f"  Treq(V_max_ld)   = {required_thrust(aircraft, env.v_max_ld, altitude_m):.1f} N",
    ]
    if env.v_max is not None:
        lines.append(
            f"  Treq(V_max)      = {required_thrust(aircraft, env.v_max, altitude_m):.1f} N"
        )
        tavail_max = available_thrust(aircraft, env.v_max, altitude_m)
        lines.append(
            f"  Tavail(V_max)    = {tavail_max:.1f} N"
        )

    # Breguet 航程/航时
    if fuel_mass > 0:
        lines += ["", f"Breguet 估算 (燃油 = {fuel_mass:.0f} kg):"]
        if sfc_jet is not None:
            r_jet = range_breguet_jet(aircraft, altitude_m, fuel_mass, sfc_jet)
            e_jet = endurance_breguet_jet(aircraft, altitude_m, fuel_mass, sfc_jet)
            lines.append(f"  喷气 — 航程: {r_jet / 1000:.1f} km, "
                         f"航时: {e_jet / 3600:.2f} h")
        if sfc_prop is not None:
            r_prop = range_breguet_prop(aircraft, altitude_m, fuel_mass, sfc_prop)
            e_prop = endurance_breguet_prop(aircraft, altitude_m, fuel_mass, sfc_prop)
            lines.append(f"  螺旋桨 — 航程: {r_prop / 1000:.1f} km, "
                         f"航时: {e_prop / 3600:.2f} h")

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


# =============================================================================
# 升限计算
# =============================================================================

def find_ceiling(aircraft: Aircraft, alt_start: float = 0.0,
                 alt_step: float | None = None,
                 tol: float | None = None) -> float:
    """
    搜索平飞升限（V_max 与 V_stall 重合的高度，即剩余推力为零的高度）。

    算法:
        1. 从 alt_start 开始，以 alt_step 步进
        2. 每步检查各速度下的最大剩余推力
        3. 一旦最大剩余推力 ≤ 0，在最后两步间二分搜索精确值

    参数:
        aircraft: Aircraft 对象
        alt_start: 起始搜索高度 [m]
        alt_step: 搜索步长 [m]，默认使用 ALTITUDE_STEP
        tol: 搜索精度 [m]，默认使用 CEILING_TOLERANCE

    返回:
        升限 [m]
    """
    if alt_step is None:
        alt_step = ALTITUDE_STEP
    if tol is None:
        tol = CEILING_TOLERANCE

    def has_excess_thrust(alt: float) -> bool:
        """检查某高度是否存在正剩余推力"""
        atm = get_atmosphere(alt)
        a = atm.speed_of_sound
        v_stall_val = stall_speed(aircraft, alt)
        v_low = v_stall_val * 1.1
        v_high = a * 0.9  # 搜索到 0.9 马赫

        if v_low >= v_high:
            return False

        # 在速度范围内采样检查
        for v in np.linspace(v_low, v_high, 30):
            try:
                treq = required_thrust(aircraft, v, alt)
                tavail = available_thrust(aircraft, v, alt)
                if tavail > treq:
                    return True
            except (ValueError, ZeroDivisionError):
                continue
        return False

    # Step 1: 大步长搜索
    alt = alt_start
    alt_last_ok = alt_start

    while has_excess_thrust(alt):
        alt_last_ok = alt
        alt += alt_step
        # 防止死循环
        if alt > 50000:
            return 50000.0

    if alt == alt_start:
        # 海平面就没有剩余推力
        return alt_start

    # Step 2: 二分法精确搜索
    alt_low, alt_high = alt_last_ok, alt
    for _ in range(50):
        alt_mid = (alt_low + alt_high) / 2.0
        if alt_high - alt_low < tol:
            return alt_mid
        if has_excess_thrust(alt_mid):
            alt_low = alt_mid
        else:
            alt_high = alt_mid

    return (alt_low + alt_high) / 2.0


# =============================================================================
# 飞行包线数据
# =============================================================================

def flight_envelope_data(aircraft: Aircraft, alt_start: float = 0.0,
                         alt_step: float | None = None,
                         alt_end: float | None = None) -> dict:
    """
    生成多高度的飞行包线数据（用于制表或绘图）。

    参数:
        aircraft: Aircraft 对象
        alt_start: 起始高度 [m]，默认 0
        alt_step: 高度步长 [m]，默认 ALTITUDE_STEP (1000 m)
        alt_end: 终止高度 [m]，默认自动计算升限

    返回:
        dict:
            altitudes:     高度数组 [m]
            v_stall:       失速速度 [m/s]
            v_min:         最小速度 (V_MIN_FACTOR * V_stall) [m/s]
            v_max:         最大速度 [m/s] (升限以上为 None)
            v_max_ld:      最大航程速度 [m/s]
            v_min_power:   最大航时速度 [m/s]
            ceiling:       升限 [m]
            mach:          各速度对应的 Ma（嵌套 dict）
    """
    if alt_step is None:
        alt_step = ALTITUDE_STEP

    # 自动确定升限
    ceiling = find_ceiling(aircraft, alt_start, alt_step)
    if alt_end is None:
        alt_end = ceiling

    altitudes = np.arange(alt_start, alt_end, alt_step)
    # 若最后一个网格点未达到升限，追加升限点使包线闭合
    if altitudes[-1] < ceiling - alt_step * 0.1:
        altitudes = np.append(altitudes, ceiling)
    n = len(altitudes)

    v_stall_arr = np.zeros(n)
    v_min_arr = np.zeros(n)
    v_max_arr = np.full(n, np.nan)
    v_max_ld_arr = np.zeros(n)
    v_min_power_arr = np.zeros(n)

    for i, alt in enumerate(altitudes):
        v_stall_arr[i] = stall_speed(aircraft, alt)
        v_min_arr[i] = v_stall_arr[i] * V_MIN_FACTOR
        v_max_ld_arr[i] = cruise_speed_max_ld(aircraft, alt)
        v_min_power_arr[i] = cruise_speed_min_power(aircraft, alt)

        # 升限以上不再搜索 V_max
        if alt <= ceiling:
            v_max_val = max_level_speed(aircraft, alt)
            if v_max_val is not None and v_max_val > v_stall_arr[i]:
                v_max_arr[i] = v_max_val

    # 升限处: V_max = V_min（包线闭合点）
    # 若 max_level_speed 未找到（剩余推力区域过于窄小），手动闭合
    if np.isnan(v_max_arr[-1]):
        v_max_arr[-1] = v_min_arr[-1]

    return {
        "altitudes": altitudes,
        "altitudes_km": altitudes / 1000.0,
        "v_stall": v_stall_arr,
        "v_min": v_min_arr,
        "v_max": v_max_arr,
        "v_max_ld": v_max_ld_arr,
        "v_min_power": v_min_power_arr,
        "ceiling": ceiling,
        "aircraft_name": aircraft.name,
    }


# =============================================================================
# 飞行包线性能表
# =============================================================================

def flight_envelope_table(aircraft: Aircraft, alt_start: float = 0.0,
                          alt_step: float | None = None,
                          alt_end: float | None = None) -> str:
    """
    打印多高度平飞性能数据表（可复制到 Excel）。

    参数:
        aircraft: Aircraft 对象
        alt_start: 起始高度 [m]
        alt_step: 高度步长 [m]
        alt_end: 终止高度 [m]
    """
    data = flight_envelope_data(aircraft, alt_start, alt_step, alt_end)

    altitudes = data["altitudes"]
    v_stall = data["v_stall"]
    v_min = data["v_min"]
    v_max = data["v_max"]
    v_max_ld = data["v_max_ld"]
    v_min_power = data["v_min_power"]
    ceiling = data["ceiling"]

    lines = [
        f"飞行包线性能表 - {aircraft.name}",
        f"升限: {ceiling:.0f} m",
        "",
        f"{'H':>6s} {'V_stall':>8s} {'V_min':>8s} {'V_max':>8s} "
        f"{'V_max_ld':>9s} {'V_min_pwr':>9s}",
        f"{'(m)':>6s} {'(m/s)':>8s} {'(m/s)':>8s} {'(m/s)':>8s} "
        f"{'(m/s)':>9s} {'(m/s)':>9s}",
        "-" * 56,
    ]

    for i in range(len(altitudes)):
        alt = altitudes[i]
        vs = v_stall[i]
        vm = v_min[i]
        vx = v_max[i]
        vl = v_max_ld[i]
        vp = v_min_power[i]

        vx_str = f"{vx:8.1f}" if not np.isnan(vx) else "       —"
        lines.append(
            f"{alt:6.0f} {vs:8.1f} {vm:8.1f} {vx_str} {vl:9.1f} {vp:9.1f}"
        )

    # Ma 值对照
    lines.append("")
    lines.append("--- 马赫数对照 ---")
    lines.append(
        f"{'H':>6s} {'M_stall':>8s} {'M_min':>8s} {'M_max':>8s} "
        f"{'M_max_ld':>9s} {'M_min_pwr':>9s}"
    )
    lines.append("-" * 48)

    for i in range(len(altitudes)):
        alt = altitudes[i]
        a = speed_of_sound(alt)
        ms = v_stall[i] / a
        mm = v_min[i] / a
        mx = v_max[i] / a if not np.isnan(v_max[i]) else float('nan')
        ml = v_max_ld[i] / a
        mp = v_min_power[i] / a

        mx_str = f"{mx:8.3f}" if not np.isnan(mx) else "       —"
        lines.append(
            f"{alt:6.0f} {ms:8.3f} {mm:8.3f} {mx_str} {ml:9.3f} {mp:9.3f}"
        )

    return "\n".join(lines)


# =============================================================================
# 飞行包线绘图
# =============================================================================

def _draw_envelope(aircraft: Aircraft, data: dict, x_mode: str,
                   show: bool, save_path: str | None):
    """
    飞行包线绘图内部实现。

    参数:
        x_mode: 'tas' → X轴 真空速 [m/s]; 'mach' → X轴 马赫数
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    alt_km = data["altitudes_km"]
    v_stall = data["v_stall"]
    v_min = data["v_min"]
    v_max = data["v_max"]
    v_max_ld = data["v_max_ld"]
    ceiling = data["ceiling"]

    # 根据 x_mode 选择 X 轴数据
    if x_mode == 'mach':
        a_sound = np.array([speed_of_sound(alt) for alt in data["altitudes"]])
        x_stall = v_stall / a_sound
        x_min = v_min / a_sound
        x_max = v_max / a_sound
        x_max_ld = v_max_ld / a_sound
        xlabel = 'Mach Number'
        title_suffix = '(Mach)'
    else:
        x_stall = v_stall
        x_min = v_min
        x_max = v_max
        x_max_ld = v_max_ld
        xlabel = 'True Airspeed [m/s]'
        title_suffix = '(TAS)'

    fig, ax = plt.subplots(figsize=(10, 7))

    # 填充可行飞行区域
    valid = ~np.isnan(x_max)
    if np.any(valid):
        ax.fill_betweenx(
            alt_km[valid], x_min[valid], x_max[valid],
            alpha=0.15, color='skyblue', label='Flight Envelope'
        )

    # V_stall — 失速边界（红色虚线）
    ax.plot(x_stall, alt_km, 'r--', linewidth=1.2, label='V_stall (stall)')

    # V_min — 最小平飞速度（红色实线）
    ax.plot(x_min, alt_km, 'r-', linewidth=1.5, label=f'V_min ({V_MIN_FACTOR:.1f} V_stall)')

    # V_max — 最大平飞速度（蓝色实线）
    if np.any(valid):
        ax.plot(x_max[valid], alt_km[valid], 'b-', linewidth=2.0,
                label='V_max')

    # V_max_ld — 最佳巡航速度（绿色点划线）
    ax.plot(x_max_ld, alt_km, 'g-.', linewidth=1.2,
            label='V_max L/D (best cruise)')

    # 升限标注
    ax.axhline(y=ceiling / 1000, color='gray', linestyle=':',
               linewidth=1.0)
    # 包线闭合点: V_min = V_max
    closure_x = x_min[-1]
    ax.annotate(
        f'Ceiling: {ceiling:.0f} m',
        xy=(closure_x, ceiling / 1000),
        xytext=(closure_x + (0.02 if x_mode == 'mach' else 15),
                ceiling / 1000 + 0.3),
        fontsize=10, color='gray',
        arrowprops=dict(arrowstyle='->', color='gray', lw=1.0),
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Altitude [km]', fontsize=12)
    ax.set_title(f'Level Flight Envelope — {aircraft.name} {title_suffix}',
                 fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))

    # 图例在左上角
    ax.legend(loc='upper left', fontsize=9)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"Flight envelope saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_flight_envelope(aircraft: Aircraft, alt_start: float = 0.0,
                         alt_step: float | None = None,
                         alt_end: float | None = None,
                         show: bool = True,
                         save_path: str | None = None):
    """
    绘制高度-真空速飞行包线 (V-H 图, TAS)。

    X 轴: 真空速 [m/s]
    Y 轴: 高度 [km]
    """
    data = flight_envelope_data(aircraft, alt_start, alt_step, alt_end)
    return _draw_envelope(aircraft, data, 'tas', show, save_path)


def plot_flight_envelope_mach(aircraft: Aircraft, alt_start: float = 0.0,
                              alt_step: float | None = None,
                              alt_end: float | None = None,
                              show: bool = True,
                              save_path: str | None = None):
    """
    绘制高度-马赫数飞行包线 (Ma-H 图)。

    X 轴: 马赫数
    Y 轴: 高度 [km]
    """
    data = flight_envelope_data(aircraft, alt_start, alt_step, alt_end)
    return _draw_envelope(aircraft, data, 'mach', show, save_path)


# =============================================================================
# 推力曲线图（各高度需用推力 vs 可用推力）
# =============================================================================

def plot_thrust_curves(aircraft: Aircraft, alt_start: float = 0.0,
                       alt_step: float | None = None,
                       alt_end: float | None = None,
                       save_dir: str = "available_Thrust"):
    """
    为每个高度生成需用推力 vs 可用推力曲线图。

    每个高度一张图:
        - X 轴: 真空速 [m/s]
        - Y 轴: 推力 [N]
        - 红色实线: 需用推力 Treq
        - 蓝色实线: 可用推力 Tavail
        - 灰色虚线: V_stall, V_max（若存在）
        - 绿色区域: 剩余推力 (Tavail > Treq)

    参数:
        aircraft: Aircraft 对象
        alt_start: 起始高度 [m]
        alt_step: 高度步长 [m]
        alt_end: 终止高度 [m]
        save_dir: 输出目录，默认 "available_Thrust"
    """
    import matplotlib.pyplot as plt

    data = flight_envelope_data(aircraft, alt_start, alt_step, alt_end)
    altitudes = data["altitudes"]
    v_stall = data["v_stall"]
    v_max = data["v_max"]
    ceiling = data["ceiling"]

    os.makedirs(save_dir, exist_ok=True)

    for i, alt in enumerate(altitudes):
        a = speed_of_sound(alt)
        v_low = v_stall[i] * 1.05
        v_high = min(a * 0.9, 300.0)  # 上限 300 m/s or 0.9 Ma

        # 若有 V_max，延展到 V_max * 1.1
        if not np.isnan(v_max[i]):
            v_high = max(v_high, v_max[i] * 1.15)

        n_pts = 80
        vs = np.linspace(v_low, v_high, n_pts)
        treq = np.array([required_thrust(aircraft, v, alt) for v in vs])
        tavail = np.array([available_thrust(aircraft, v, alt) for v in vs])

        fig, ax = plt.subplots(figsize=(10, 6))

        # 剩余推力填充
        ax.fill_between(vs, treq, np.minimum(tavail, treq),
                        alpha=0.08, color='gray')
        excess_mask = tavail > treq
        if np.any(excess_mask):
            ax.fill_between(vs, treq, np.where(excess_mask, tavail, treq),
                            alpha=0.20, color='green', label='Excess Thrust')

        # Treq — 红色
        ax.plot(vs, treq, 'r-', linewidth=1.8, label='Treq (Required)')
        # Tavail — 蓝色
        ax.plot(vs, tavail, 'b-', linewidth=1.8, label='Tavail (Available)')

        # V_stall 标注
        ax.axvline(x=v_stall[i], color='red', linestyle='--', alpha=0.5,
                   linewidth=1.0)
        ax.annotate(f'V_stall={v_stall[i]:.0f}',
                    xy=(v_stall[i], ax.get_ylim()[1] * 0.9),
                    fontsize=8, color='red', rotation=90, va='top')

        # V_max 标注
        if not np.isnan(v_max[i]):
            ax.axvline(x=v_max[i], color='blue', linestyle='--', alpha=0.5,
                       linewidth=1.0)
            ax.annotate(f'V_max={v_max[i]:.0f}',
                        xy=(v_max[i], ax.get_ylim()[1] * 0.9),
                        fontsize=8, color='blue', rotation=90, va='top')

        # 交点
        if not np.isnan(v_max[i]):
            treq_at_max = required_thrust(aircraft, v_max[i], alt)
            ax.plot(v_max[i], treq_at_max, 'ko', markersize=6)

        ax.set_xlabel('True Airspeed [m/s]', fontsize=11)
        ax.set_ylabel('Thrust [N]', fontsize=11)
        status = "CEILING" if alt >= ceiling else f"M={v_max[i]/a:.3f}" if not np.isnan(v_max[i]) else "NO Vmax"
        ax.set_title(f'Thrust — {aircraft.name} @ {alt:.0f} m  [{status}]',
                     fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        safe_name = aircraft.name.replace(' ', '_').replace('/', '_')
        fname = f"{save_dir}/{safe_name}_H{alt:.0f}m.png"
        fig.savefig(fname, dpi=120)
        plt.close(fig)

    print(f"Thrust curves saved to: {save_dir}/ ({len(altitudes)} files)")
