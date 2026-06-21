"""
数值工具模块 — 插值、求根、单位换算

提供独立于 scipy 的基础数值工具，减少外部依赖。
"""

import numpy as np
from typing import Callable

# =============================================================================
# 单位换算常量
# =============================================================================

# 长度
FT_TO_M = 0.3048          # 英尺 → 米
M_TO_FT = 1.0 / FT_TO_M   # 米 → 英尺
NM_TO_M = 1852.0           # 海里 → 米
M_TO_NM = 1.0 / NM_TO_M   # 米 → 海里

# 速度
KT_TO_MS = 0.514444       # 节 → m/s
MS_TO_KT = 1.0 / KT_TO_MS # m/s → 节
KMH_TO_MS = 1.0 / 3.6     # km/h → m/s
MS_TO_KMH = 3.6            # m/s → km/h

# 质量
LB_TO_KG = 0.453592       # 磅 → 千克
KG_TO_LB = 1.0 / LB_TO_KG # 千克 → 磅

# 力
LBF_TO_N = 4.44822         # 磅力 → 牛顿
N_TO_LBF = 1.0 / LBF_TO_N # 牛顿 → 磅力

# 功率
HP_TO_W = 745.7            # 马力 → 瓦
W_TO_HP = 1.0 / HP_TO_W   # 瓦 → 马力

# 物理常数
GRAVITY = 9.80665          # 重力加速度 m/s²
R_AIR = 287.058            # 空气气体常数 J/(kg·K)


# =============================================================================
# 插值工具
# =============================================================================

def interp1d(x: np.ndarray, y: np.ndarray, xq: float | np.ndarray) -> float | np.ndarray:
    """
    一维线性插值。

    参数:
        x: 已知点的 x 坐标（必须单调递增）
        y: 已知点的 y 值
        xq: 查询点

    返回:
        插值结果。超出范围时进行外推（使用最近两点线性延伸）。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xq = np.asarray(xq, dtype=float)

    if len(x) != len(y):
        raise ValueError(f"x 和 y 长度必须相等，当前 len(x)={len(x)}, len(y)={len(y)}")
    if len(x) < 2:
        raise ValueError("插值至少需要 2 个点")

    # 查找 xq 在 x 中的位置
    idx = np.searchsorted(x, xq)

    scalar = xq.ndim == 0

    # 处理下界
    idx = np.clip(idx, 1, len(x) - 1)

    x0 = x[idx - 1]
    x1 = x[idx]
    y0 = y[idx - 1]
    y1 = y[idx]

    frac = (xq - x0) / (x1 - x0)
    result = y0 + frac * (y1 - y0)

    return float(result) if scalar else result


def interp2d(x: np.ndarray, y: np.ndarray, z: np.ndarray,
             xq: float, yq: float) -> float:
    """
    二维双线性插值。

    参数:
        x: 第一维坐标（必须单调递增），shape (nx,)
        y: 第二维坐标（必须单调递增），shape (ny,)
        z: 函数值，shape (nx, ny)，z[i, j] = f(x[i], y[j])
        xq: 查询点 x 坐标
        yq: 查询点 y 坐标

    返回:
        插值结果 f(xq, yq)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if z.shape != (len(x), len(y)):
        raise ValueError(
            f"z 的形状 {z.shape} 与 x({len(x)}), y({len(y)}) 不匹配，"
            f"期望 ({len(x)}, {len(y)})"
        )

    # 查找索引
    ix = np.searchsorted(x, xq)
    iy = np.searchsorted(y, yq)

    ix = np.clip(ix, 1, len(x) - 1)
    iy = np.clip(iy, 1, len(y) - 1)

    # 四个角点
    x0, x1 = x[ix - 1], x[ix]
    y0, y1 = y[iy - 1], y[iy]
    z00, z10 = z[ix - 1, iy - 1], z[ix, iy - 1]
    z01, z11 = z[ix - 1, iy], z[ix, iy]

    # 双线性插值
    tx = (xq - x0) / (x1 - x0)
    ty = (yq - y0) / (y1 - y0)

    z_bottom = z00 + tx * (z10 -  z00)
    z_top    = z01 + tx * (z11 - z01)

    return float(z_bottom + ty * (z_top - z_bottom))


# =============================================================================
# 求根工具
# =============================================================================

def bisect(f: Callable[[float], float], a: float, b: float,
           tol: float = 1e-6, max_iter: int = 100) -> float | None:
    """
    二分法求根。

    在区间 [a, b] 上求解 f(x) = 0。要求 f(a) 和 f(b) 异号。

    参数:
        f: 目标函数
        a: 区间下界
        b: 区间上界
        tol: 容差
        max_iter: 最大迭代次数

    返回:
        根 x，使得 |f(x)| < tol。若初始区间不满足异号条件，返回 None。
    """
    fa, fb = f(a), f(b)

    if fa * fb > 0:
        # 尝试在区间内搜索异号子区间
        return None

    for _ in range(max_iter):
        c = (a + b) / 2.0
        fc = f(c)

        if abs(fc) < tol:
            return c

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return (a + b) / 2.0


def find_root_bracket(f: Callable[[float], float],
                      x_min: float, x_max: float,
                      n_points: int = 50) -> float | None:
    """
    通过在区间上采样来寻找 f(x)=0 的根。

    扫描区间寻找符号变化，然后用二分法精确求解。

    参数:
        f: 目标函数
        x_min: 搜索区间下界
        x_max: 搜索区间上界
        n_points: 扫描采样点数

    返回:
        找到的根，若无符号变化则返回 None
    """
    xs = np.linspace(x_min, x_max, n_points)
    fvals = np.array([f(x) for x in xs])

    # 寻找符号变化
    for i in range(len(xs) - 1):
        if fvals[i] * fvals[i + 1] <= 0:
            root = bisect(f, xs[i], xs[i + 1])
            if root is not None:
                return root

    return None


def find_root_bracket_multi(f: Callable[[float], float],
                            x_min: float, x_max: float,
                            n_points: int = 100) -> list[float]:
    """
    在区间上寻找 f(x)=0 的所有根。

    返回:
        找到的所有根列表，按从小到大排序。
    """
    xs = np.linspace(x_min, x_max, n_points)
    fvals = np.array([f(x) for x in xs])

    roots = []
    for i in range(len(xs) - 1):
        if fvals[i] * fvals[i + 1] <= 0:
            root = bisect(f, xs[i], xs[i + 1])
            if root is not None:
                # 避免重复
                if not roots or abs(root - roots[-1]) > 1e-3:
                    roots.append(root)

    return roots
