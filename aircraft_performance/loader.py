"""
飞行器加载器 — 从配置字典构建 Aircraft 对象。

自动处理:
- 极曲线: 优先从 CSV 文件加载, 否则使用抛物线参数
- 发动机: 优先从 Excel 文件加载, 否则使用解析模型
"""

import os
from .aircraft import Aircraft
from .aerodynamics import ParabolicPolar, LiftDragPolar, load_polar_from_csv
from .propulsion import (
    Engine, PistonEngine, TurbojetEngine,
    load_engine_from_excel,
)

# 包根目录（用于解析相对路径）
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_path(relative_path: str) -> str:
    """将相对路径解析为绝对路径（相对于包根目录）"""
    if os.path.isabs(relative_path):
        return relative_path
    return os.path.join(_PACKAGE_DIR, relative_path)


def _build_polar(cfg: dict) -> LiftDragPolar:
    """
    从配置字典构建升阻极曲线。

    优先使用 polar_source (CSV 文件), 否则使用抛物线参数。
    """
    source = cfg.get("polar_source", "")
    if source:
        path = _resolve_path(source)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"极曲线数据文件不存在: {path}\n"
                f"  请检查 aircraft_configs.py 中的 polar_source 路径"
            )
        return load_polar_from_csv(path)

    # 回退: 抛物线极曲线
    cd0 = cfg.get("polar_cd0")
    k = cfg.get("polar_k")
    ar = cfg.get("polar_ar")
    e = cfg.get("polar_e")

    if cd0 is None:
        raise ValueError(
            "极曲线配置缺少参数: 请提供 polar_source (CSV文件) 或 polar_cd0 (抛物线)"
        )

    if k is not None:
        return ParabolicPolar(cd0=cd0, k=k)
    elif ar is not None and e is not None:
        return ParabolicPolar(cd0=cd0, ar=ar, e=e)
    else:
        raise ValueError(
            "抛物线极曲线需要 polar_k 或 (polar_ar + polar_e) 参数"
        )


def _build_engine(cfg: dict) -> Engine:
    """
    从配置字典构建发动机模型。

    优先使用 engine_source (Excel 文件), 否则使用解析模型。
    """
    source = cfg.get("engine_source", "")
    name = cfg.get("name", "Aircraft") + " Engine"

    sigma = cfg.get("inlet_pressure_recovery", 0.97)

    if source:
        path = _resolve_path(source)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"发动机数据文件不存在: {path}\n"
                f"  请检查 aircraft_configs.py 中的 engine_source 路径"
            )
        return load_engine_from_excel(path, name=name,
                                      inlet_pressure_recovery=sigma)

    # 回退: 解析模型
    engine_type = cfg.get("engine_type", "turbojet")

    if engine_type == "piston":
        power_hp = cfg.get("engine_power_hp")
        prop_eff = cfg.get("engine_prop_eff", 0.80)
        if power_hp is None:
            raise ValueError("活塞发动机需要 engine_power_hp 参数")
        return PistonEngine(
            max_power=power_hp * 745.7,   # hp → W
            propeller_efficiency=prop_eff,
            inlet_pressure_recovery=sigma,
            name=name,
        )

    elif engine_type == "turbojet":
        thrust_n = cfg.get("engine_thrust_n")
        bypass = cfg.get("engine_bypass", 0.0)
        if thrust_n is None:
            raise ValueError("涡喷/涡扇发动机需要 engine_thrust_n 参数")
        return TurbojetEngine(
            sea_level_thrust=thrust_n,
            bypass_ratio=bypass or 0.0,
            inlet_pressure_recovery=sigma,
            name=name,
        )

    else:
        raise ValueError(f"未知发动机类型: '{engine_type}'，应为 'piston' 或 'turbojet'")


def build_aircraft(cfg: dict) -> Aircraft:
    """
    从配置字典构建完整的 Aircraft 对象。

    参数:
        cfg: 配置字典，格式见 aircraft_configs.py 中的 AIRCRAFT_CONFIGS

    返回:
        Aircraft 对象，可直接用于性能计算

    使用示例:
        from aircraft_performance.aircraft_configs import AIRCRAFT_CONFIGS
        from aircraft_performance.loader import build_aircraft

        aircraft = build_aircraft(AIRCRAFT_CONFIGS["light_piston"])
    """
    polar = _build_polar(cfg)
    engine = _build_engine(cfg)

    return Aircraft(
        name=cfg.get("name", "Unnamed"),
        mass=cfg["mass_kg"],
        wing_area=cfg["wing_area_m2"],
        polar=polar,
        engine=engine,
        cl_max=cfg.get("cl_max", 1.5),
        cl_max_flaps=cfg.get("cl_max_flaps", 2.0),
    )
