"""그림 3a(이론 한 단계 지형)에서 읽은 값에 맞는 sigma_c를 격자로 찾는다. 논문은 sigma_c를 적지 않았다.

읽은 값(그림 3a, 250 dpi 확대): (Delta=0, r=0.5) log 비 약 0.0-0.25, (Delta=0, r=0.2) 약 0.75 이상,
영 등고선(log 비 = 0)은 r=0.1-0.5에서 Delta 약 0.32.
모형: p=8, n0=100, n1=800(남은 개수), sigma=1, 편향 Delta를 8축에 균등 분배, mu_j^2 = n0.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tn import moments, gh

XQ, WQ = gh(120)
p, n0, n1 = 8, 100, 800


def mse1(delta, w):
    e = XQ / np.sqrt(n0)
    m1, m2, _ = moments(delta - w - e, delta + w - e)
    return p * (np.sum(WQ * m2) / n1 + np.sum(WQ * (m1 + e) ** 2))


def logratio(D, r, sc):
    return 0.5 * np.log((p / n0) / mse1(D / np.sqrt(p), r + sc))


def breakeven(r, sc):
    lo, hi = 0.0, 1.5
    for _ in range(60):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if logratio(mid, r, sc) > 0 else (lo, mid)
    return lo


out = []
for sc in (0.0, 0.4, 0.8, 1.0, 1.2, 1.4, 1.5, 2.0):
    out.append(dict(sigma_c=sc,
                    lr_D0_r01=float(logratio(0, 0.1, sc)), lr_D0_r02=float(logratio(0, 0.2, sc)),
                    lr_D0_r05=float(logratio(0, 0.5, sc)),
                    be_r01=float(breakeven(0.1, sc)), be_r05=float(breakeven(0.5, sc))))


def single_dir_breakeven(w, n1_=800):
    """방향 하나, 편향 delta, 정확 구적 MSE가 실데이터 1/n0와 같아지는 delta (이분법)."""
    def ratio(d):
        e = XQ / np.sqrt(n0)
        m1, m2, _ = moments(d - w - e, d + w - e)
        return (np.sum(WQ * m2) / n1_ + np.sum(WQ * (m1 + e) ** 2)) * n0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ratio(mid) < 1 else (lo, mid)
    return lo


single = {str(w): single_dir_breakeven(w) for w in (0.5, 1.0, 1.5)}
print("single-direction break-even delta (n1=800):", single)
out.append(dict(single_direction_breakeven_n1_800=single))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig3a_sigma_c_scan_results.json"), "w"), indent=1)
for o in out[:-1]:
    print({k: round(v, 3) for k, v in o.items()})
