"""CoTracker3 그림 1(왼쪽)의 값을 PDF 렌더링(400 dpi)에서 눈금 기준으로 읽은 값으로 두고, 데이터 규모 곡선을 다시 맞춘다.

실행: python3 -I analysis/fig1_fit.py   -> analysis/fig1_fit_results.json
읽은 값의 오차는 약 +-0.15(축 눈금 사이 픽셀 보간)이다. 논문에는 이 곡선의 표가 없다. 데이터 규모는 본문 §4.2의
0.1k, 1k, 5k, 15k, 30k, 100k 목록을 따른다(그림의 x 눈금 라벨 위치와 점 위치가 조금 어긋나 목록을 우선했다).
numpy만 쓴다.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).with_name("fig1_fit_results.json")
N = np.array([100, 1000, 5000, 15000, 30000, 100000], float)
READ = {  # 0 영상(Kubric만), 이어서 N 순서
    "CoTracker3 offline": (75.05, [75.5, 76.0, 76.6, 76.9, 77.25, 77.5]),
    "CoTracker3 online": (74.5, [75.5, 75.7, 76.5, 76.8, 77.1, 77.15]),
    "LocoTrack": (74.7, [75.4, 76.0, 76.35, 76.7, 77.0, 77.15]),
    "CoTracker": (72.3, [72.4, 73.45, 74.03, 74.5, 74.8, 75.2]),
}
POINTS = {"TAPIR (Kub)": 67.57, "BootsTAPIR (15M)": 76.03}
R = {"read_values": {k: {"0": v[0], **{str(int(n)): y for n, y in zip(N, v[1])}} for k, v in READ.items()}, "points": POINTS,
     "read_error_estimate": 0.15}

x = np.log10(N)


def fit_loglin(xx, yy):
    A = np.vstack([np.ones_like(xx), xx]).T
    c, *_ = np.linalg.lstsq(A, yy, rcond=None)
    return c


def fit_sat(NN, yy):
    """y = a - b * N^-c, c 를 격자로 찾고 a, b 는 최소제곱."""
    best = None
    for c in np.linspace(0.05, 1.5, 291):
        A = np.vstack([np.ones_like(NN), -(NN / 1e3) ** (-c)]).T
        co, res, *_ = np.linalg.lstsq(A, yy, rcond=None)
        sse = float(((A @ co - yy) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, co[0], co[1], c)
    return best


F = {}
for name, (y0, ys) in READ.items():
    y = np.array(ys)
    d = {}
    c = fit_loglin(x, y)
    d["loglinear_all6"] = {"slope_per_decade": round(float(c[1]), 3), "rmse": round(float(np.sqrt(((c[0] + c[1] * x - y) ** 2).mean())), 3)}
    # 마지막 두 점(30k, 100k) 남겨 두고 4점(0.1k-15k)으로 맞춰 외삽
    c4 = fit_loglin(x[:4], y[:4])
    s4 = fit_sat(N[:4], y[:4])
    pl = [c4[0] + c4[1] * xx for xx in x[4:]]
    ps = [s4[1] - s4[2] * (nn / 1e3) ** (-s4[3]) for nn in N[4:]]
    d["holdout_last2 (fit 0.1k-15k, predict 30k, 100k)"] = {
        "actual": [float(v) for v in y[4:]], "loglinear_pred": [round(float(v), 2) for v in pl], "loglinear_err": [round(float(p - a), 2) for p, a in zip(pl, y[4:])],
        "saturating_pred": [round(float(v), 2) for v in ps], "saturating_err": [round(float(p - a), 2) for p, a in zip(ps, y[4:])],
        "saturating_params (a, b, c)": [round(float(s4[1]), 2), round(float(s4[2]), 3), round(float(s4[3]), 2)]}
    # 6점 전체 포화 적합과 10배·100배 외삽
    s6 = fit_sat(N, y)
    a, b, cc = s6[1], s6[2], s6[3]
    d["saturating_all6"] = {"a_asymptote": round(float(a), 2), "b": round(float(b), 3), "c": round(float(cc), 2),
                            "pred_1M": round(float(a - b * (1e6 / 1e3) ** (-cc)), 2), "pred_15M": round(float(a - b * (15e6 / 1e3) ** (-cc)), 2)}
    d["loglinear_pred_1M"] = round(float(c[0] + c[1] * 6), 2)
    d["loglinear_pred_15M"] = round(float(c[0] + c[1] * np.log10(15e6)), 2)
    d["total_gain_0_to_100k"] = round(float(y[-1] - y0), 2)
    d["gain_30k_to_100k"] = round(float(y[-1] - y[-2]), 2)
    d["data_points_to_reach_BootsTAPIR_76.03 (first read point >= 76.03)"] = next((int(n) for n, v in zip(N, y) if v >= 76.03), None)
    F[name] = d
R["fits"] = F

# 구조(0 영상) 간격 대 데이터 이득
off, old = READ["CoTracker3 offline"], READ["CoTracker"]
R["architecture_vs_data"] = {
    "CT3 offline minus CoTracker at 0 videos": round(off[0] - old[0], 2),
    "CT3 offline minus CoTracker at 100k": round(off[1][-1] - old[1][-1], 2),
    "CoTracker gain 0->100k": round(old[1][-1] - old[0], 2),
    "CT3 offline gain 0->100k": round(off[1][-1] - off[0], 2),
    "CoTracker at 100k minus CT3 offline Kubric-only": round(old[1][-1] - off[0], 2),
    "LocoTrack at 100k minus CT3 online at 100k": round(READ["LocoTrack"][1][-1] - READ["CoTracker3 online"][1][-1], 2),
    "CT3 offline at 100k minus LocoTrack at 100k": round(off[1][-1] - READ["LocoTrack"][1][-1], 2),
}

# 표 10(15k 영상, 반복 수만 바꿈, 4개 평균 d)과 그림 1(반복 수 = 영상 수)의 비교
T10 = {1000: 75.6, 15000: 76.8, 30000: 76.8, 60000: 77.0}
fig1_off = {int(n): v for n, v in zip(N, READ["CoTracker3 offline"][1])}
R["steps_vs_videos_confound"] = {
    "rule (appendix C)": "반복 수 = 영상 수, 배치 32(영상마다 32회 반복)",
    "table10 (15k videos, steps varied) d": T10,
    "fig1 offline (videos = steps) d, read": fig1_off,
    "same 1k steps: 15k videos (table 10) minus 1k videos (fig 1 read)": round(T10[1000] - fig1_off[1000], 2),
    "15k videos: 1k steps -> 15k steps (table 10)": round(T10[15000] - T10[1000], 2),
    "fig 1 offline gain 100 -> 15k videos (steps 100 -> 15k)": round(fig1_off[15000] - fig1_off[100], 2),
    "fraction of the 100->15k gain reproduced by steps alone (table 10 gain / fig 1 gain)": round((T10[15000] - T10[1000]) / (fig1_off[15000] - fig1_off[100]), 2),
    "caveat": "표 10과 그림 1의 학습률 일정, 교사 구성, 평가 판이 같은지 논문에 없다. 읽은 값 오차 0.15, 표본 오차 MDE 0.8(sigma_d 5). 해석은 '분리되지 않는다'이지 '반증'이 아니다."}
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
