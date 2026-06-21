"""
飞行器数据模型

定义 Aircraft 类，整合质量、几何、气动和动力系统参数，
作为各性能计算模块的统一输入接口。
"""

from dataclasses import dataclass, field
from .aerodynamics import LiftDragPolar
from .propulsion import Engine
from .utils import GRAVITY


@dataclass
class Aircraft:
    """
    飞行器定义。

    整合飞行器性能计算所需的全部参数。

    属性:
        name:      飞行器名称
        mass:      总质量 [kg]
        wing_area: 机翼参考面积 [m²]
        polar:     升阻极曲线 (LiftDragPolar)
        engine:    发动机模型 (Engine)
        cl_max:    最大升力系数（无襟翼），用于计算失速速度，默认 1.5
        cl_max_flaps: 最大升力系数（襟翼放下），默认 2.0

    使用示例:
        from aircraft_performance import (
            Aircraft, ParabolicPolar, TurbojetEngine
        )

        polar = ParabolicPolar(cd0=0.025, ar=8.0, e=0.80)
        engine = TurbojetEngine(sea_level_thrust=8000.0)
        aircraft = Aircraft(
            name="Example Jet",
            mass=5000.0,
            wing_area=30.0,
            polar=polar,
            engine=engine,
        )
    """

    name: str
    mass: float
    wing_area: float
    polar: LiftDragPolar
    engine: Engine
    cl_max: float = 1.5
    cl_max_flaps: float = 2.0

    @property
    def weight(self) -> float:
        """飞行器重力 [N]"""
        return self.mass * GRAVITY

    @property
    def wing_loading(self) -> float:
        """翼载荷 W/S [N/m²]"""
        return self.weight / self.wing_area

    def update_mass(self, new_mass: float):
        """更新质量（如燃油消耗后）"""
        self.mass = new_mass

    def __repr__(self) -> str:
        return (
            f"Aircraft('{self.name}'):\n"
            f"  Mass       = {self.mass:.0f} kg\n"
            f"  Wing Area  = {self.wing_area:.1f} m2\n"
            f"  Wing Load  = {self.wing_loading:.1f} N/m2\n"
            f"  CLmax      = {self.cl_max:.2f}\n"
            f"  Polar      = {self.polar}\n"
            f"  Engine     = {self.engine}"
        )
