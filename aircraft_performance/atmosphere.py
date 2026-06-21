"""
ISA 标准大气模型 (International Standard Atmosphere, 1976)

提供大气参数计算：温度、压强、密度、声速、动力粘度。
覆盖高度范围：0 ~ 20 km（对流层 0–11 km + 下平流层 11–20 km）

参考文献:
- ISO 2533:1975 Standard Atmosphere
- U.S. Standard Atmosphere, 1976
"""

import numpy as np
from typing import NamedTuple

# =============================================================================
# ISA 常数
# =============================================================================

# 海平面标准值
T0 = 288.15           # 海平面温度 [K]
P0 = 101325.0         # 海平面压强 [Pa]
RHO0 = 1.225          # 海平面密度 [kg/m³]
A0 = 340.294          # 海平面声速 [m/s]

# 物理常数
GAMMA = 1.4           # 空气比热比
R = 287.058           # 空气气体常数 [J/(kg·K)]
G = 9.80665           # 重力加速度 [m/s²]

# 温度梯度 [K/m]
LAPSE_RATE_TROPOSPHERE = -0.0065   # 对流层温度递减率

# 对流层顶
H_TROPOPAUSE = 11000.0  # 对流层顶高度 [m]
T_TROPOPAUSE = 216.65   # 对流层顶温度 [K]

# Sutherland 公式常数 (用于动力粘度)
MU0 = 1.716e-5          # 参考动力粘度 [Pa·s] at T=273.15K
SUTHERLAND_C = 110.4    # Sutherland 常数 [K]
T_REF_MU = 273.15       # 参考温度 [K]


# =============================================================================
# 大气参数结果
# =============================================================================

class AtmosphereResult(NamedTuple):
    """大气参数计算结果"""
    altitude: float          # 高度 [m]
    temperature: float       # 温度 [K]
    pressure: float          # 压强 [Pa]
    density: float           # 密度 [kg/m³]
    speed_of_sound: float    # 声速 [m/s]
    dynamic_viscosity: float # 动力粘度 [Pa·s]
    density_ratio: float     # 密度比 ρ/ρ0
    pressure_ratio: float    # 压强比 P/P0

    def __repr__(self) -> str:
        return (
            f"Atmosphere @ {self.altitude:.0f} m:\n"
            f"  T   = {self.temperature:.3f} K\n"
            f"  P   = {self.pressure:.2f} Pa  ({self.pressure_ratio:.4f} P0)\n"
            f"  rho = {self.density:.4f} kg/m3 ({self.density_ratio:.4f} rho0)\n"
            f"  a   = {self.speed_of_sound:.2f} m/s\n"
            f"  mu  = {self.dynamic_viscosity:.3e} Pa·s"
        )


# =============================================================================
# 大气计算函数
# =============================================================================

def get_atmosphere(altitude_m: float) -> AtmosphereResult:
    """
    计算给定高度处的 ISA 大气参数。

    参数:
        altitude_m: 几何高度 [m]，范围建议 0 ~ 20000

    返回:
        AtmosphereResult: 包含所有大气参数
    """
    if altitude_m < 0:
        raise ValueError(f"高度不能为负值，当前: {altitude_m} m")

    if altitude_m <= H_TROPOPAUSE:
        # === 对流层 (0 ~ 11 km) ===
        # T = T0 + L*H,  L = -0.0065 K/m
        temperature = T0 + LAPSE_RATE_TROPOSPHERE * altitude_m

        # P/P0 = (T/T0)^(g/(R*L)) = (T/T0)^5.2561
        exponent = G / (R * -LAPSE_RATE_TROPOSPHERE)  # ≈ 5.2561
        pressure = P0 * (temperature / T0) ** exponent

    else:
        # === 平流层下部 (11 ~ 20 km) ===
        # T = 常数 = 216.65 K
        temperature = T_TROPOPAUSE

        # P/P0 = P_trop/P0 * exp(-g*(H - H_trop) / (R*T_trop))
        # 先计算对流层顶的压强比
        t_trop = T0 + LAPSE_RATE_TROPOSPHERE * H_TROPOPAUSE
        exponent = G / (R * -LAPSE_RATE_TROPOSPHERE)
        p_trop_ratio = (t_trop / T0) ** exponent
        p_trop = P0 * p_trop_ratio

        pressure = p_trop * np.exp(
            -G * (altitude_m - H_TROPOPAUSE) / (R * T_TROPOPAUSE)
        )

    # 密度由理想气体状态方程: ρ = P / (R * T)
    density = pressure / (R * temperature)

    # 声速: a = sqrt(γ * R * T)
    speed_of_sound = np.sqrt(GAMMA * R * temperature)

    # 动力粘度 (Sutherland 公式):
    # μ = μ0 * (T/T0)^(3/2) * (T0 + C) / (T + C)
    dynamic_viscosity = (
        MU0
        * (temperature / T_REF_MU) ** 1.5
        * (T_REF_MU + SUTHERLAND_C)
        / (temperature + SUTHERLAND_C)
    )

    return AtmosphereResult(
        altitude=altitude_m,
        temperature=temperature,
        pressure=pressure,
        density=density,
        speed_of_sound=speed_of_sound,
        dynamic_viscosity=dynamic_viscosity,
        density_ratio=density / RHO0,
        pressure_ratio=pressure / P0,
    )


def get_atmosphere_array(altitudes_m: np.ndarray) -> dict[str, np.ndarray]:
    """
    批量计算多个高度的大气参数。

    参数:
        altitudes_m: 高度数组 [m]

    返回:
        dict: 包含各物理量的数组，键名与 AtmosphereResult 字段对应
    """
    results = [get_atmosphere(h) for h in altitudes_m]
    return {
        "altitude": np.array([r.altitude for r in results]),
        "temperature": np.array([r.temperature for r in results]),
        "pressure": np.array([r.pressure for r in results]),
        "density": np.array([r.density for r in results]),
        "speed_of_sound": np.array([r.speed_of_sound for r in results]),
        "dynamic_viscosity": np.array([r.dynamic_viscosity for r in results]),
        "density_ratio": np.array([r.density_ratio for r in results]),
        "pressure_ratio": np.array([r.pressure_ratio for r in results]),
    }


# =============================================================================
# 便捷函数
# =============================================================================

def density(altitude_m: float) -> float:
    """获取指定高度的空气密度 [kg/m³]"""
    return get_atmosphere(altitude_m).density


def speed_of_sound(altitude_m: float) -> float:
    """获取指定高度的声速 [m/s]"""
    return get_atmosphere(altitude_m).speed_of_sound


def mach_to_tas(mach: float, altitude_m: float) -> float:
    """将马赫数转换为真空速 [m/s]"""
    return mach * speed_of_sound(altitude_m)


def tas_to_mach(tas: float, altitude_m: float) -> float:
    """将真空速 [m/s] 转换为马赫数"""
    return tas / speed_of_sound(altitude_m)


def eas_to_tas(eas: float, altitude_m: float) -> float:
    """
    将当量空速转换为真空速。

    EAS 与 TAS 的关系: TAS = EAS / sqrt(ρ/ρ0)
    """
    rho_ratio = get_atmosphere(altitude_m).density_ratio
    return eas / np.sqrt(rho_ratio)


def tas_to_eas(tas: float, altitude_m: float) -> float:
    """将真空速转换为当量空速。"""
    rho_ratio = get_atmosphere(altitude_m).density_ratio
    return tas * np.sqrt(rho_ratio)
