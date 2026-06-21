"""
飞行器参数配置文件
===================
在这里定义所有飞行器。每架飞行器是一个字典，修改参数或添加新飞行器只需编辑此文件。

使用方式:
    from aircraft_performance.aircraft_configs import AIRCRAFT_CONFIGS
    from aircraft_performance.loader import build_aircraft

    aircraft = build_aircraft(AIRCRAFT_CONFIGS["light_piston"])

================================================================================
参数说明
================================================================================
  name            : 飞行器名称
  mass_kg         : 总质量 [kg]
  wing_area_m2    : 机翼参考面积 [m2]
  cl_max          : 最大升力系数（干净构型）
  cl_max_flaps    : 最大升力系数（襟翼放下）

  --- 极曲线（二选一）---
  polar_source    : CSV 文件路径 → 加载表格插值极曲线（优先）
                    留空字符串 "" → 使用下方抛物线参数
  polar_cd0       : 零升阻力系数 CD0
  polar_k         : 诱导阻力因子 K。填 None 则自动用 polar_ar + polar_e 计算
  polar_ar        : 展弦比（仅 polar_k=None 时使用）
  polar_e         : Oswald 效率因子（仅 polar_k=None 时使用）

  --- 发动机（二选一）---
  engine_source   : Excel 文件路径 → 加载速高特性表（优先）
                    留空字符串 "" → 使用下方解析模型参数
  engine_type     : "piston"（活塞螺旋桨）或 "turbojet"（涡喷/涡扇）
  engine_power_hp : [piston] 海平面最大功率 [hp]
  engine_prop_eff : [piston] 螺旋桨效率 (0~1)
  engine_thrust_n : [turbojet] 海平面静止推力 [N]
  engine_bypass   : [turbojet] 涵道比 (0=纯涡喷)

  --- 进气道 ---
  inlet_pressure_recovery : 进气道总压恢复系数 σ_inlet，默认 0.97 (97%)
                            推力修正: T_actual = T_base × (σ_inlet / 0.97)
                            影响: σ↓ → 推力↓ 油耗↑，高速时更显著 (> M0.6)
================================================================================
"""

AIRCRAFT_CONFIGS = {

    # ============================================================
    # 轻型螺旋桨飞机（类 Cessna 172 / Lycoming O-360）
    # ============================================================
    "light_piston": {
        "name":           "Light Piston Aircraft",
        "mass_kg":        1100,
        "wing_area_m2":   16.2,
        "cl_max":         1.6,
        "cl_max_flaps":   2.2,

        # -- 极曲线 --
        "polar_source":   "data/polars/light_piston_polar.csv",  # CSV文件优先；删掉此行则用下方抛物线
        "polar_cd0":      0.027,        # [备用] 零升阻力系数
        "polar_k":        None,         # [备用] None = 自动从 ar/e 计算
        "polar_ar":       7.5,          # [备用] 展弦比
        "polar_e":        0.80,         # [备用] Oswald 效率因子

        # -- 发动机 --
        "engine_source":  "data/engines/piston_engine.xlsx",  # Excel文件优先；删掉此行则用下方模型
        "engine_type":    "piston",
        "engine_power_hp": 180,
        "engine_prop_eff": 0.82,
        "engine_thrust_n": None,
        "engine_bypass":  None,

        # -- 进气道 --
        "inlet_pressure_recovery": 0.97,
    },

    # ============================================================
    # 小型喷气飞机
    # ============================================================
    "light_jet": {
        "name":           "Light Jet Aircraft",
        "mass_kg":        5500,
        "wing_area_m2":   28.0,
        "cl_max":         1.5,
        "cl_max_flaps":   2.0,

        # -- 极曲线 --
        "polar_source":   "data/polars/light_jet_polar.csv",  # CSV文件优先；删掉此行则用下方抛物线
        "polar_cd0":      0.022,        # [备用] 零升阻力系数
        "polar_k":        None,         # [备用] None = 自动从 ar/e 计算
        "polar_ar":       8.5,          # [备用] 展弦比
        "polar_e":        0.85,         # [备用] Oswald 效率因子

        # -- 发动机 --
        "engine_source":  "data/engines/turbofan_engine.xlsx",  # Excel文件优先；删掉此行则用下方模型
        "engine_type":    "turbojet",
        "engine_power_hp": None,
        "engine_prop_eff": None,
        "engine_thrust_n": 15000,
        "engine_bypass":  4.0,

        # -- 进气道 --
        "inlet_pressure_recovery": 0.97,
    },
}
