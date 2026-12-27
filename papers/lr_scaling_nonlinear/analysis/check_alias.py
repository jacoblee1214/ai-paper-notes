"""격자 해상도 점검(결정적): 손실 곡선의 모양을 D와 무관하게 고정하고 최적점만 정확히 로그 선형으로 옮기면,
간격 1 격자 위의 3차 적합이 가짜 곡률을 만드는가. 잡음 없는 합성 곡선이라 몬테카를로가 아니다.
모양은 공개 표의 실제 곡선(D = 100B, 3차 스플라인 보간)을 쓴다. 결과: check_alias_results.json"""
import json, os, sys
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import grid, PARAMS
from lrfit import cubic_min, quad_coef

HERE = os.path.dirname(os.path.abspath(__file__))
g = grid()
out = {}
for dim in (256, 512, 768, 1536):
    steps, ks, V = g[dim]
    i = len(steps) - 1
    m = np.isfinite(V[i])
    x = -ks[m].astype(float); y = V[i][m]
    o = np.argsort(x); x, y = x[o], y[o]
    cs = CubicSpline(x, y)
    # 모양 g(u): 격자 최솟값 근처 u = x - b0 가 되도록 b0 = 스플라인 최소점
    xx = np.linspace(x.min(), x.max(), 4001)
    b0 = xx[np.argmin(cs(xx))]
    res = {}
    for span in (2.0, 2.5):          # 실제 데이터에서 η*가 이동한 폭(log2 η) 2.0-2.5
        u = np.linspace(0, 1, 39)     # log2 D 에 선형인 매개변수(곡률 0인 참 최적점 b(u) = b_start - span*u)
        bstart = b0 + span / 2
        bs, est = [], []
        for uu in u:
            b = bstart - span * uu
            sx = -np.arange(7, 17, dtype=float)
            sx = np.sort(sx)
            # 모양을 b만큼 옮김: 손실(x) = cs(x - b + b0); 격자 밖은 스플라인 외삽이므로 구간 안으로 제한
            ok = (sx - b + b0 >= x.min()) & (sx - b + b0 <= x.max())
            if ok.sum() < 8:
                continue
            bs.append(b); est.append(cubic_min(sx[ok], cs(sx[ok] - b + b0))[0])
        bs = np.array(bs); est = np.array(est); uu = u[: len(bs)]
        a, _, _ = quad_coef(uu * 4.32, est)  # log2 D 구간 길이 4.32(5B-100B)
        res[f"span{span}"] = {"n": int(len(bs)), "max_abs_bias": float(np.max(np.abs(est - bs))),
                              "ripple_sd": float(np.std((est - bs) - np.polyval(np.polyfit(uu, est - bs, 2), uu))),
                              "fake_a": a, "bias_range": [float(np.min(est - bs)), float(np.max(est - bs))]}
    out[int(PARAMS[dim] / 1e6)] = res
json.dump(out, open(os.path.join(HERE, "check_alias_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
