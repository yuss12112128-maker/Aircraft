"""
平飞性能计算示例

模拟一架轻型涡桨飞机的平飞性能（近似 Cessna 172 / 类似机型参数）。
演示完整的计算流程：大气模型 → 气动模型 → 发动机模型 → 性能计算。
"""

import sys
import os

# 将父目录加入路径以便直接运行此脚本
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from aircraft_performance.atmosphere import get_atmosphere
from aircraft_performance.aerodynamics import ParabolicPolar
from aircraft_performance.propulsion import PistonEngine, TurbojetEngine
from aircraft_performance.aircraft import Aircraft
from aircraft_performance.level_flight import (
    SpeedEnvelope,
    required_thrust,
    required_thrust_curve,
    available_thrust,
    available_thrust_curve,
    excess_thrust,
    performance_report,
    range_breguet_prop,
    endurance_breguet_prop,
    range_breguet_jet,
    endurance_breguet_jet,
)
from aircraft_performance.atmosphere import speed_of_sound

# =============================================================================
# 示例 1: 轻型螺旋桨飞机
# =============================================================================

def example_piston_aircraft():
    print("\n" + "=" * 60)
    print("  示例 1: 轻型螺旋桨飞机平飞性能")
    print("=" * 60)

    # 气动参数（近似 Cessna 172 类型）
    polar = ParabolicPolar(cd0=0.027, ar=7.5, e=0.80)
    print("\n气动模型:\n", polar)

    # 发动机参数（Lycoming O-360 类型，180 HP）
    engine = PistonEngine(
        max_power=180 * 745.7,   # 180 hp → W (≈134 kW)
        propeller_efficiency=0.82,
        name="Lycoming O-360"
    )
    print("\n发动机模型:\n", engine)

    # 飞行器
    aircraft = Aircraft(
        name="Light Piston Aircraft",
        mass=1100.0,       # 1100 kg (最大起飞重量)
        wing_area=16.2,    # 16.2 m²
        polar=polar,
        engine=engine,
        cl_max=1.6,        # 干净构型最大 CL
    )
    print("\n飞行器定义:\n", aircraft)

    # --- 海平面性能 ---
    altitude = 0.0  # m
    print("\n" + "-" * 40)
    print(performance_report(aircraft, altitude,
                             fuel_mass=150.0,
                             sfc_prop=3.0e-7))  # kg/(W·s)

    # --- 3000m 高度性能 ---
    altitude = 3000.0
    print(performance_report(aircraft, altitude,
                             fuel_mass=150.0,
                             sfc_prop=3.0e-7))

    # --- 需用推力 vs 可用推力 曲线对比 ---
    print("\n" + "-" * 40)
    print("海平面需用推力 vs 可用推力对比:")
    altitude = 0.0
    env = SpeedEnvelope(aircraft, altitude)
    v_min = env.v_min
    v_max = env.v_max if env.v_max else 80.0

    velocities = [v_min + i * (v_max - v_min) / 10 for i in range(11)]
    a = speed_of_sound(altitude)
    print(f"{'V (m/s)':>8s} {'Ma':>8s} {'Treq (N)':>10s} {'Tavail (N)':>10s} {'ΔT (N)':>10s}")
    print("-" * 48)
    for v in velocities:
        treq = required_thrust(aircraft, v, altitude)
        tavail = available_thrust(aircraft, v, altitude)
        dt = tavail - treq
        print(f"{v:8.1f} {v/a:8.3f} {treq:10.1f} {tavail:10.1f} {dt:+10.1f}")

    # --- 特征速度汇总 ---
    print("\n" + "-" * 40)
    print("多高度速度包线汇总:")
    print(f"{'H (m)':>6s} {'V_stall':>10s} {'V_min':>10s} {'V_max':>10s} "
          f"{'V_ld':>10s} {'V_mp':>10s}")
    print(f"{'':>6s} {'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s} "
          f"{'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s}")
    print("-" * 68)
    for alt in [0, 1000, 2000, 3000, 4000, 5000]:
        env = SpeedEnvelope(aircraft, alt)
        vmax_str = f"{env.v_max:8.1f} {env.v_max_mach:8.3f}" if env.v_max is not None else "     N/A"
        print(f"{alt:6.0f} {env.v_stall:5.1f} {env.v_stall_mach:5.3f} "
              f"{env.v_min:5.1f} {env.v_min_mach:5.3f} {vmax_str} "
              f"{env.v_max_ld:5.1f} {env.v_max_ld_mach:5.3f} "
              f"{env.v_min_power:5.1f} {env.v_min_power_mach:5.3f}")


# =============================================================================
# 示例 2: 小型喷气飞机
# =============================================================================

def example_jet_aircraft():
    print("\n\n" + "=" * 60)
    print("  示例 2: 小型喷气飞机平飞性能")
    print("=" * 60)

    # 气动参数
    polar = ParabolicPolar(cd0=0.022, ar=8.5, e=0.85)
    print("\n气动模型:\n", polar)

    # 涡扇发动机（海平面静止推力 ~15 kN 级别）
    engine = TurbojetEngine(
        sea_level_thrust=15000.0,   # 15 kN
        bypass_ratio=4.0,
        density_exponent=0.85,
        name="Small Turbofan"
    )
    print("\n发动机模型:\n", engine)

    # 飞行器
    aircraft = Aircraft(
        name="Light Jet Aircraft",
        mass=5500.0,       # 5500 kg
        wing_area=28.0,    # 28 m²
        polar=polar,
        engine=engine,
        cl_max=1.5,
    )
    print("\n飞行器定义:\n", aircraft)

    # --- 海平面性能 ---
    altitude = 0.0
    print(performance_report(aircraft, altitude,
                             fuel_mass=1200.0,
                             sfc_jet=1.8e-5))  # kg/(N·s)

    # --- 8000m 高度（典型巡航） ---
    altitude = 8000.0
    print(performance_report(aircraft, altitude,
                             fuel_mass=1200.0,
                             sfc_jet=1.8e-5))

    # --- 多高度速度包线 ---
    atm = get_atmosphere(0)
    print("\n" + "-" * 40)
    print("多高度速度包线汇总:")
    print(f"{'H (m)':>6s} {'V_stall':>10s} {'V_min':>10s} {'V_max':>10s} "
          f"{'V_ld':>10s} {'V_mp':>10s}")
    print(f"{'':>6s} {'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s} "
          f"{'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s} {'m/s':>5s} {'Ma':>5s}")
    print("-" * 68)
    for alt in [0, 2000, 4000, 6000, 8000, 10000]:
        env = SpeedEnvelope(aircraft, alt)
        vmax_str = f"{env.v_max:5.1f} {env.v_max_mach:5.3f}" if env.v_max is not None else "     N/A"
        print(f"{alt:6.0f} {env.v_stall:5.1f} {env.v_stall_mach:5.3f} "
              f"{env.v_min:5.1f} {env.v_min_mach:5.3f} {vmax_str} "
              f"{env.v_max_ld:5.1f} {env.v_max_ld_mach:5.3f} "
              f"{env.v_min_power:5.1f} {env.v_min_power_mach:5.3f}")


# =============================================================================
# 示例 3: 大气模型验证
# =============================================================================

def example_atmosphere():
    print("\n\n" + "=" * 60)
    print("  示例 3: ISA 大气模型验证")
    print("=" * 60)

    test_altitudes = [0, 1000, 3000, 5000, 8000, 10000, 11000, 15000, 20000]
    print(f"{'H (m)':>8s} {'T (K)':>8s} {'P (Pa)':>12s} {'rho(kg/m3)':>12s} {'a (m/s)':>8s} {'sigma':>8s}")
    print("-" * 60)
    for h in test_altitudes:
        atm = get_atmosphere(h)
        print(f"{h:8.0f} {atm.temperature:8.2f} {atm.pressure:12.2f} "
              f"{atm.density:12.5f} {atm.speed_of_sound:8.1f} {atm.density_ratio:8.4f}")


# =============================================================================
# 示例 4: 飞行包线
# =============================================================================

def example_flight_envelope():
    from aircraft_performance.level_flight import (
        flight_envelope_table, plot_flight_envelope, plot_flight_envelope_mach,
        plot_thrust_curves,
        find_ceiling, ALTITUDE_STEP,
    )
    from aircraft_performance.aircraft_configs import AIRCRAFT_CONFIGS
    from aircraft_performance.loader import build_aircraft

    print("\n\n" + "=" * 60)
    print("  示例 4: 飞行包线 + 推力曲线")
    print("=" * 60)

    # 创建输出目录
    import os
    os.makedirs("Envelope", exist_ok=True)
    os.makedirs("available_Thrust", exist_ok=True)

    for key in AIRCRAFT_CONFIGS:
        ac = build_aircraft(AIRCRAFT_CONFIGS[key])
        ceiling = find_ceiling(ac)
        print(f"\n>>> {ac.name}")
        print(f"    升限: {ceiling:.0f} m  (步长 = {ALTITUDE_STEP} m)")

        # 打印性能表
        print(flight_envelope_table(ac))

        try:
            import matplotlib
            matplotlib.use('Agg')

            # 飞行包线 (存入 Envelope/)
            safe = ac.name.replace(' ', '_')
            plot_flight_envelope(ac, show=False,
                                save_path=f"Envelope/{safe}_TAS.png")
            plot_flight_envelope_mach(ac, show=False,
                                      save_path=f"Envelope/{safe}_Mach.png")

            # 推力曲线 (存入 available_Thrust/)
            plot_thrust_curves(ac, save_dir="available_Thrust")

        except ImportError:
            print(f"  (需要 matplotlib 才能绘图，跳过)")

    print("\n图表已保存: Envelope/ 包线图, available_Thrust/ 推力曲线图。")


# =============================================================================
# 主函数
# =============================================================================

if __name__ == '__main__':
    example_atmosphere()
    example_piston_aircraft()
    example_jet_aircraft()
    example_flight_envelope()
    print("\n所有示例运行完成！")
