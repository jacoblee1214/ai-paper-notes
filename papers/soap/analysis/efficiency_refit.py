"""그림 2에서 읽은 점(analysis/fig_reads.json)으로 효율 이득을 다시 계산한다 (numpy, scipy).

1) 논문 §5 방식: SOAP의 최종 손실 5점(학습 길이 0.5..1.0)에 a + b*N^(-beta)를 적합하고, AdamW·Shampoo의 최종 손실과 만나는 N을 구한다.
2) 그림에 표시된 세로선(논문이 계산한 값)과 비교한다.
3) 민감도: AdamW·Shampoo 손실을 +-0.003 옮긴 경우(시드 간 잡음 대리값; 같은 저장소 fantastic_optimizers 분석의 0.001-0.0045),
   SOAP 점 하나를 뺀 경우의 교차점 변화.
4) 단계당 비용: 벽시계 칸과 단계 칸의 x 비로 SOAP·Shampoo의 AdamW 대비 단계당 시간을 읽는다.
표본 추출은 없다(결정적 적합). 실행: python3 analysis/efficiency_refit.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

ROOT = Path(__file__).resolve().parents[1]
fr = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())["fig2"]
KB = "vline_blue_x(SOAP가 AdamW 손실에 닿는 위치)"
KG = "vline_green_x(Shampoo 손실에 닿는 위치 및 Shampoo 점)"


def fit_curve(x, y, p0=None):
    f = lambda p, x: p[0] + p[1] * x ** (-p[2])
    best = None
    for b0 in (0.05, 0.2, 1.0):
        for e0 in (0.3, 1.0, 2.0):
            r = least_squares(lambda p: f(p, x) - y, [y.min() - 0.05, b0, e0], bounds=([0, 0, 0.01], [10, 50, 20]))
            if best is None or r.cost < best.cost:
                best = r
    return best.x, float(np.sqrt(2 * best.cost / len(x))), f


def cross(p, f, level, lo=0.05, hi=1.5):
    g = lambda x: f(p, x) - level
    if g(lo) * g(hi) > 0:
        return None
    return float(brentq(g, lo, hi))


res = {}
for name in ("360m_2m", "660m_2m", "360m_256k"):
    st = fr[name + "_steps"]
    wl = fr[name + "_wall"]
    x = np.array([p["x"] for p in st["soap_points"]])
    y = np.array([p["loss"] for p in st["soap_points"]])
    xw = np.array([p["x"] for p in wl["soap_points"]])
    soap_step_cost = float(np.mean(xw / x))
    a_loss, s_loss = st["adamw_loss"], st["shampoo_loss"]
    p, rmse, f = fit_curve(x, y)
    xa, xs = cross(p, f, a_loss), cross(p, f, s_loss)
    # 논문 세로선
    ann_a = st[KB][0]
    ann_s = [v for v in st[KG] if v < 0.999][0] if any(v < 0.999 for v in st[KG]) else st[KG][0]
    # 벽시계에서 읽은 AdamW 점 위치(1.0), Shampoo 점 위치
    wall_a = wl[KB][0]
    wall_s_cross = wl[KG][0]
    shampoo_wall_total = wl[KG][-1]
    # 민감도
    sens = {}
    for d in (-0.003, 0.0, 0.003):
        sens[f"AdamW 손실 {d:+.3f}"] = cross(p, f, a_loss + d)
    for d in (-0.003, 0.0, 0.003):
        sens[f"Shampoo 손실 {d:+.3f}"] = cross(p, f, s_loss + d)
    loo = []
    for i in range(5):
        m = np.arange(5) != i
        pi, _, _ = fit_curve(x[m], y[m])
        loo.append({"빼낸 점": float(x[i]), "AdamW 교차": cross(pi, f, a_loss), "Shampoo 교차": cross(pi, f, s_loss)})
    # 3점 정확 적합(자유도 0)
    p3 = fit_curve(x[[0, 2, 4]], y[[0, 2, 4]])[0]
    res[name] = {
        "SOAP 점(x, loss)": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)],
        "AdamW 최종 손실": round(a_loss, 4), "Shampoo 최종 손실": round(s_loss, 4),
        "적합 a,b,beta": [round(float(v), 4) for v in p], "적합 RMSE": round(rmse, 5),
        "교차 AdamW(적합)": xa, "교차 Shampoo(적합)": xs,
        "논문 세로선 AdamW": ann_a, "논문 세로선 Shampoo": ann_s,
        "단계 감소 vs AdamW(적합, %)": None if xa is None else round(100 * (1 - xa), 1),
        "단계 감소 vs AdamW(논문 세로선, %)": round(100 * (1 - ann_a), 1),
        "단계 감소 vs Shampoo(논문 세로선, %)": round(100 * (1 - ann_s), 1),
        "SOAP 단계당 시간(AdamW=1)": round(soap_step_cost, 3),
        "Shampoo 총 벽시계(AdamW=1)": shampoo_wall_total,
        "벽시계 감소 vs AdamW(그림 세로선, %)": round(100 * (1 - wall_a), 1),
        "벽시계 감소 vs Shampoo(교차/Shampoo 총, %)": round(100 * (1 - wall_s_cross / shampoo_wall_total), 1),
        "벽시계 감소 vs AdamW(단계 감소x단계당 비용으로 재계산, %)": round(100 * (1 - ann_a * soap_step_cost), 1),
        "민감도(교차 N)": {k: (None if v is None else round(v, 4)) for k, v in sens.items()},
        "점 하나 빼기": [{k: (None if v is None else round(v, 4)) for k, v in d.items()} for d in loo],
        "3점 적합(0.5, 0.75, 1.0) a,b,beta": [round(float(v), 4) for v in p3],
        "최종(1.0) 손실 차이 AdamW-SOAP": round(a_loss - float(y[-1]), 4),
        "최종(1.0) 손실 차이 Shampoo-SOAP": round(s_loss - float(y[-1]), 4),
    }

# 그림 5(긴 학습 100x): 3점뿐이라 선형 보간
f5 = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())["fig5_long_run_100x"]
pts = f5["soap_points_left_panel(steps fraction 0.5,0.75,1.0)"]
xs_ = [q["frac"] for q in pts]
ys_ = [q["loss"] for q in pts]
a5 = f5["adamw_final_loss_left_panel"]
# 로그 단계 선형 보간으로 0.5 와 0.75 사이 교차
t = (ys_[0] - a5) / (ys_[0] - ys_[1])
lin = xs_[0] + t * (xs_[1] - xs_[0])
res["fig5_100x"] = {"AdamW 최종": round(a5, 4), "SOAP 점": [[a, round(b, 4)] for a, b in zip(xs_, ys_)],
                    "손실 차이 AdamW-SOAP(1.0)": round(a5 - ys_[2], 4), "0.5-0.75 선형 보간 교차": round(lin, 3),
                    "단계 감소(선형 보간, %)": round(100 * (1 - lin), 1),
                    "비고": "점 3개라 적합하지 않음. 곡선이 아래로 볼록이라 선형 보간은 교차를 조금 크게(이득을 작게) 잡는다"}

# 그림 4 왼쪽: 토큰 비용과 선형 스케일링 이탈
f4 = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())["fig4_left_steps_to_loss_2.842"]
tab = []
for opt in ("adamw", "soap"):
    pts = f4[opt]
    base = pts[0]["batch_k"] * pts[0]["steps_to_2.842"]
    row = []
    for q in pts:
        tok = q["batch_k"] * q["steps_to_2.842"]
        row.append({"배치(k)": q["batch_k"], "단계": round(q["steps_to_2.842"]), "토큰 비용(256k 대비)": round(tok / base, 3)})
    slope = np.polyfit(np.log2([q["batch_k"] for q in pts]), np.log2([q["steps_to_2.842"] for q in pts]), 1)[0]
    res[f"fig4_{opt}"] = {"행": row, "log-log 기울기(이상 -1)": round(float(slope), 3)}
res["fig4_soap_대_adamw_단계비"] = [round(b["steps_to_2.842"] / a["steps_to_2.842"], 3) for a, b in zip(f4["adamw"], f4["soap"])]

(ROOT / "analysis" / "efficiency_refit_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
