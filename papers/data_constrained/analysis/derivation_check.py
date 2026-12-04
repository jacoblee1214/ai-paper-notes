"""논문 부록 A의 식 유도와 본문의 수치 주장을 검산한다(sympy와 numpy). 출력: analysis/derivation_check_results.json
의존: numpy, sympy. 실행(저장소 루트): python3 -I data_constrained/analysis/derivation_check.py (venv 필요: .venv/bin/python -I)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import dc_law as dc  # noqa: E402

out = {}

# 1) 식 10(등비급수)과 식 13(근사)의 관계
U, R, d, Rs = sp.symbols("U R delta Rstar", positive=True)
eq10 = U + (1 - d) * U * (1 - (1 - d) ** R) / d
# R* = (1-d)/d 대입, (1-d)^R -> exp(-R/R*) 치환(근사)이 식 13이 되는지: 구조 확인
eq13 = U + U * Rs * (1 - sp.exp(-R / Rs))
lim10 = U + (1 - d) * U / d       # R->inf에서 (1-d)^R -> 0
out["limit_R_to_inf"] = dict(eq10=str(sp.simplify(lim10)), eq13=str(sp.simplify(sp.limit(eq13, R, sp.oo))),
                             equal_when_Rstar_eq_1md_over_d=bool(sp.simplify(lim10 - sp.limit(eq13, R, sp.oo).subs(Rs, (1 - d) / d)) == 0))
# 작은 R 전개: D' = U(1 + R - R^2/(2 R*) + ...)
ser = sp.series(eq13.subs(U, 1), R, 0, 3).removeO()
out["eq13_taylor_R"] = str(sp.simplify(ser))

# 2) 논문 예시 (delta=0.25, U=1, R=4): 식 10은 3.05, 식 13은 3.21, 손실항 비 1.8%
def eq10_num(Rv, dv): return dc.geometric_exact(1.0, Rv, dv)
ex10 = float(eq10_num(4, 0.25)); ex13 = float(dc.effective(1.0, 4, 3.0)); beta = 0.353
out["paper_example"] = dict(eq10=ex10, eq13=ex13, loss_term_ratio_pct=100 * ((ex13 / ex10) ** beta - 1), paper=dict(eq10=3.05, eq13=3.21, pct=1.8))

# 3) 근사 오차 범위: delta in [0.01,0.5], R in [0,100] 에서 식 13 대 식 10, 손실항(^beta)의 상대 오차 최댓값
worst = []
for dv in (0.01, 0.03, 0.06, 0.1, 0.16, 0.25, 0.4, 0.5):
    rs = (1 - dv) / dv
    Rg = np.linspace(0, 100, 2001)
    e = (dc.effective(1.0, Rg, rs) / dc.geometric_exact(1.0, Rg, dv)) ** beta - 1
    worst.append(dict(delta=dv, Rstar=rs, max_abs_err_pct=float(100 * np.abs(e).max()), at_R=float(Rg[np.abs(e).argmax()])))
out["approx_error_eq13_vs_eq10"] = worst

# 4) R*, delta 환산과 본문 서술: delta ~ 6e-2 (R*_D), 0.19 (R*_N)
for name, rs in (("RD", 15.387756), ("RN", 5.309743)):
    out[f"delta_from_{name}"] = dict(Rstar=rs, exact_1_over_1plusR=1 / (1 + rs), approx_1_over_R=1 / rs)
out["paper_text_delta"] = dict(RD="6e-2", RN="0.19")

# 5) 4에폭의 비용과 "반감기" 서술
Rd = 15.387756
for ep in (2, 4, 8, 16, 44, 100):
    Dp = float(dc.effective(1.0, ep - 1, Rd))
    out.setdefault("Dprime_over_D", {})[str(ep)] = dict(Dprime_over_D=Dp / ep, extra_loss_pct_via_beta=100 * ((ep / Dp) ** 0.3526596 - 1))
out["marginal_value_at_Rstar"] = dict(marginal=float(np.exp(-1)), average_over_repeats=float(1 - np.exp(-1)),
                                      epochs_at_which_marginal_value_halves=float(1 + Rd * np.log(2)),
                                      cap_Dprime_over_U=1 + Rd, note="논문 6절은 R*에서 반복 토큰이 가치의 1/e을 잃었다고 쓰지만, 한계 가치가 1/e로 남는 지점이고 평균은 1-1/e")

# 6) 부록 B와 식 17의 상수, Gopher 배분, 그림 1 모델의 FLOPs
A, B, E, al, be, G = dc.chinchilla_consts()
Nopt, Dopt = dc.chinchilla_opt(5.76e23)
out["appendix_B"] = dict(A=A, B=B, E=E, G=G, G_sq=G * G, UN_over_UD_paper=0.051, Gopher_N_B=Nopt / 1e9, Gopher_D_T=Dopt / 1e12,
                         paper_Gopher=dict(N_B=70.0, D_T=1.37), chinchilla_isoflop_c4=dict(N_B=73, D_T=1.3))
out["figure1_models"] = dict(flops_6p34B_242B=6 * 6.34e9 * 242e9, flops_8p67B_178B=6 * 8.67e9 * 178e9, param_ratio=6.34 / 8.67,
                             law_loss=[float(dc.loss(6.34e9, 242e9, 25e9)), float(dc.loss(8.67e9, 178e9, 25e9))],
                             measured_loss=dict(paper_fig1=[2.359, 2.376]))
# 단일 에폭이 아닌 구성에서 법칙이 예측하는 두 모델의 손실 차이 vs 실측 차이, Chinchilla(감쇠 없음)의 예측
nod = [float(dc.loss(6.34e9, 242e9, 25e9, rd_star=np.inf, rn_star=np.inf)), float(dc.loss(8.67e9, 178e9, 25e9, rd_star=np.inf, rn_star=np.inf))]
out["figure1_models"]["no_decay_loss"] = nod
out["figure1_models"]["pred_gap_law"] = out["figure1_models"]["law_loss"][1] - out["figure1_models"]["law_loss"][0]
out["figure1_models"]["measured_gap"] = 2.376 - 2.359
out["figure1_models"]["pred_gap_no_decay"] = nod[1] - nod[0]

# 7) 식 23 파라미터 수 (표 15, 열: 우리 계산(M), Chinchilla(M), d_model, ffw, kv, heads, layers)
txt = (ROOT / "paper" / "paper.txt").read_text()
i = txt.index("Table 15: Model architectures")
rows = []
for line in txt[max(0, i - 6000):i].split("\n"):
    m = re.match(r"^\s*(\d+)\s+(\d+|-)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", line)
    if m:
        rows.append([int(x) if x != "-" else None for x in m.groups()])
V, s = 50257, 2048
errs = []
for r in rows:
    h, l = r[2], r[6]
    P = 12 * l * h * h * (1 + 13 / (12 * h) + (V + s) / (12 * l * h))
    errs.append(100 * (P / 1e6 - r[0]) / r[0])
out["eq23_param_count"] = dict(n_rows=len(rows), max_abs_err_pct=float(np.abs(errs).max()) if errs else None,
                               example_8672M=float(12 * 42 * 4096 ** 2 * (1 + 13 / (12 * 4096) + (V + s) / (12 * 42 * 4096)) / 1e6))
Path(ROOT / "analysis" / "derivation_check_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
