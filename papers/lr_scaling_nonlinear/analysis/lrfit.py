"""최적 log2 학습률 추정(3차 적합, 델타법 표준오차)과 곡률 적합. 부트스트랩은 쓰지 않는다."""
import numpy as np


def cubic_min(x, y, clip=True):
    """3차 최소제곱의 국소 최소점 b와 델타법 SE. 반환 (b, se, status)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if len(np.unique(x)) < 4:
        return np.nan, np.nan, "few"
    X = np.vander(x, 4)  # [x^3 x^2 x 1]
    coef, res, rk, _ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ coef) ** 2))
    dof = max(n - 4, 1)
    cov = rss / dof * np.linalg.inv(X.T @ X)

    def root(c):
        al, be, ga, _ = c
        disc = be * be - 3 * al * ga
        if disc < 0 or abs(al) < 1e-14:
            return None
        r = [(-be + s * np.sqrt(disc)) / (3 * al) for s in (1, -1)]
        r = [t for t in r if 6 * al * t + 2 * be > 0]  # p'' > 0
        return r[0] if r else None

    b = root(coef)
    if b is None:
        return np.nan, np.nan, "nomin"
    g = np.zeros(4)
    for i in range(4):
        d = 1e-6 * max(1, abs(coef[i]))
        c2 = coef.copy(); c2[i] += d
        b2 = root(c2)
        g[i] = (b2 - b) / d if b2 is not None else 0.0
    se = float(np.sqrt(g @ cov @ g))
    status = "ok"
    if clip and (b < x.min() or b > x.max()):
        b = float(np.clip(b, x.min(), x.max())); status = "clipped"
    return float(b), se, status


def quad_min_window(x, y, w=2):
    """격자 최솟값 주변 ±w 칸의 포물선 꼭짓점."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(y); x, y = x[m], y[m]
    i = int(np.argmin(y))
    sel = np.abs(x - x[i]) <= w
    if sel.sum() < 3:
        return np.nan
    c = np.polyfit(x[sel], y[sel], 2)
    return float(-c[1] / (2 * c[0])) if c[0] > 0 else np.nan


def quad_coef(u, y, se=None):
    """y = a u^2 + b u + c 최소제곱. 반환 a (와 가중치 있으면 SE)."""
    u = np.asarray(u, float); y = np.asarray(y, float)
    w = None if se is None else 1 / np.asarray(se, float)
    X = np.vander(u, 3)
    if w is None:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        s2 = r @ r / max(len(u) - 3, 1)
        cov = s2 * np.linalg.inv(X.T @ X)
    else:
        Xw = X * w[:, None]; yw = y * w
        coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        cov = np.linalg.inv(Xw.T @ Xw)
    return float(coef[0]), float(np.sqrt(cov[0, 0])), coef
