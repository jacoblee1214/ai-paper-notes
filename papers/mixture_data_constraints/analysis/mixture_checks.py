"""Mixture Pretraining Under Data Constraints (arXiv:2605.12715) 검산.

닫힌 식과 표 산술만 쓴다(표본 추출, 학습, 모델 실행 없음). 논문은 적합 모수, 실행별 손실, 코드를 공개하지 않아
공개된 식과 표 수치로 할 수 있는 검산만 한다. 결과는 mixture_checks_results.json에 저장한다.
실행: python3 analysis/mixture_checks.py   (폴더 어디서든 가능, 결과는 이 파일 옆에 쓴다)
"""
import json, math, os
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}

# ---------------------------------------------------------------- 1. 식 5.1 대 Muennighoff R*_D 꼴
def rho(r, r1):
    return r1 * (1 - np.exp(-(r - 1) / r1))

def dc_value(R_epochs, Rstar):  # Muennighoff 외 식 5: U + U R*(1 - exp(-R/R*)), R = 반복 횟수
    return 1 + Rstar * (1 - np.exp(-R_epochs / Rstar))

rs = np.array([1, 2, 4, 8, 16, 20, 30, 40])
ident = max(abs((1 + rho(r, 15.39)) - dc_value(r - 1, 15.39)) for r in rs)
R["s1_identity_max_abs_diff"] = float(ident)
tab = {}
for r1 in (5, 10, 15.39, 30):
    tab[str(r1)] = {
        "cap_(1+r1)": 1 + r1,
        "value_per_token": {int(r): float((1 + rho(r, r1)) / r) for r in (1, 4, 10, 15, 20, 30, 40)},
        "marginal_value": {int(r): float(math.exp(-(r - 1) / r1)) for r in (4, 10, 15, 20, 30, 40)},
    }
R["s1_value_tables"] = tab

# 혼합 전체의 에폭 수: Domain-agnostic 기준선(J.2)의 R = D/C, C = (1-h)D + h D/r = (1-h)D + Dt
mix_epochs = {}
for (D, h, Dt) in [(10.1e9, 0.095, 50e6), (10.1e9, 0.20, 100e6), (10.1e9, 0.5, 100e6), (53.9e9, 0.019, 50e6), (20e9, 0.5, 1e9)]:
    r = h * D / Dt
    C = (1 - h) * D + Dt
    mix_epochs[f"D={D/1e9:g}B,h={h},Dt={Dt/1e6:g}M"] = {"r_target": r, "corpus_epochs_D/C": D / C}
R["s2_mixture_level_epochs"] = mix_epochs

# ---------------------------------------------------------------- 2. L_fix는 고정 h에서 D에 대해 단조 감소 (기호 증명)
D, Dt, h, tau, r1, A, al, g, E0 = sp.symbols("D Dt h tau r1 A alpha gamma E", positive=True)
r = h * D / Dt
Deff = (1 - h) * D + tau * Dt * (1 + r1 * (1 - sp.exp(-(r - 1) / r1)))
L = E0 + A * Deff ** (-al) + g * h
dLdD = sp.simplify(sp.diff(L, D))
dDeffdD = sp.simplify(sp.diff(Deff, D))
R["s3_dDeff_dD"] = str(dDeffdD)
R["s3_dL_dD"] = str(dLdD)
# 부호: dDeff/dD = (1-h) + tau*h*exp(-(r-1)/r1) > 0 (r>=1, 0<=h<=1, tau>0) -> dL/dD = -alpha*A*Deff^(-alpha-1)*dDeff/dD < 0
chk = sp.simplify(dDeffdD - ((1 - h) + tau * h * sp.exp(-(r - 1) / r1)))
R["s3_dDeff_dD_closed_form_residual"] = str(chk)

def Lfix(Dv, hv, Dtv, E, Av, alv, r1v, tauv, gv):
    rv = hv * Dv / Dtv
    de = (1 - hv) * Dv + tauv * Dtv * (1 + rho(rv, r1v))
    return E + Av * de ** (-alv) + gv * hv

# 수치 확인: 모수 격자(결정적)에서 고정 h의 D 방향 손실이 항상 감소하는지
viol = 0; n = 0; flat = 0
Ds = np.geomspace(1e9, 1e11, 60)
for alv in (0.1, 0.3, 0.6):
    for r1v in (3, 15, 60):
        for tauv in (0.5, 2, 20):
            for gv in (0.0, 0.5, 5.0):
                for Dtv in (5e7, 1e9):
                    for hv in (0.02, 0.1, 0.3, 0.7, 1.0):
                        if hv * Ds[0] / Dtv < 1:   # r>=1 영역만
                            dsub = Ds[hv * Ds / Dtv >= 1]
                        else:
                            dsub = Ds
                        if len(dsub) < 2: continue
                        ls = Lfix(dsub, hv, Dtv, 2.0, 100.0, alv, r1v, tauv, gv)
                        n += 1
                        dl = np.diff(ls)
                        viol += int(np.any(dl > 1e-12))          # 증가
                        flat += int(np.all(dl <= 1e-12) and np.any(np.abs(dl) <= 1e-12))  # 부동소수 포화로 정확히 평평
R["s3_numeric_monotone_check"] = {"curves": n, "increases": viol, "flat_by_float_saturation": flat}

# ---------------------------------------------------------------- 3. 최적 반복 r*의 상한: 1차 조건
# dL/dh = -alpha A Deff^(-alpha-1) D (tau e^{-(r-1)/r1} - 1) + gamma = 0
# -> tau e^{-(r*-1)/r1} = 1 + gamma Deff^(alpha+1)/(alpha A D) > 1  ->  r* < 1 + r1 ln(tau)
cap_viol = 0; ncap = 0
cap_tab = {}
for tauv in (1.5, 3, 10, 30):
    cap_tab[str(tauv)] = {str(r1v): 1 + r1v * math.log(tauv) for r1v in (5, 10, 15.39, 30, 60)}
for alv in (0.2, 0.4):
    for r1v in (5, 15, 40):
        for tauv in (2, 5, 20):
            for gv in (0.05, 0.3, 2.0):
                for Av in (50.0, 400.0):
                    for Dv in (2e9, 5e9, 1e10, 2e10, 1e11):
                        Dtv = 1e9
                        rg = np.linspace(1, min(200, Dv / Dtv), 4000)
                        hv = rg * Dtv / Dv
                        ls = Lfix(Dv, hv, Dtv, 2.0, Av, alv, r1v, tauv, gv)
                        rstar = rg[np.argmin(ls)]
                        ncap += 1
                        cap_viol += int(rstar > 1 + r1v * math.log(tauv) + 1e-3)
R["s4_cap_table_1+r1*ln(tau)"] = cap_tab
R["s4_cap_numeric_check"] = {"cases": ncap, "violations": cap_viol}

# 그림 9(1B 토큰 목표, 192M 파선)에서 눈으로 읽은 L_fix 예측 r*: (D[B], r*) ±0.5
reads = [(2, 1.8), (5, 5.2), (10, 9.3), (20, 11.8)]
Dtv = 1e9
best = []
for alv in (0.2, 0.3, 0.4, 0.5):
    for a0 in (0.3, 0.6, 1.0, 1.5):
        Av = a0 * (1e9) ** alv
        for r1v in (5, 10, 15, 20, 30, 50, 80):
            for tauv in (1.5, 2, 3, 5, 10, 20, 50):
                for gv in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2):
                    sse = 0.0; preds = []
                    for Db, ro in reads:
                        Dv = Db * 1e9
                        rg = np.linspace(1, Dv / Dtv, 1500)
                        ls = Lfix(Dv, rg * Dtv / Dv, Dtv, 0.0, Av, alv, r1v, tauv, gv)
                        rp = rg[np.argmin(ls)]
                        preds.append(float(rp)); sse += (rp - ro) ** 2
                    best.append((sse, alv, a0, r1v, tauv, gv, preds))
best.sort(key=lambda x: x[0])
ill = []
for sse, alv, a0, r1v, tauv, gv, preds in best[:6]:
    Av = a0 * (1e9) ** alv
    traj = {}
    for Db in (20, 50, 100, 200, 500):
        Dv = Db * 1e9
        rg = np.linspace(1, min(Dv / Dtv, 300), 6000)
        ls = Lfix(Dv, rg * Dtv / Dv, Dtv, 0.0, Av, alv, r1v, tauv, gv)
        traj[Db] = float(rg[np.argmin(ls)])
    ill.append({"sse": float(sse), "alpha": alv, "a0": a0, "r1": r1v, "tau": tauv, "gamma": gv,
                "cap": 1 + r1v * math.log(tauv), "pred_at_2_5_10_20B": preds, "r*_at_20_50_100_200_500B": traj})
R["s4_illustrative_fits_to_fig9_reads"] = {"reads": reads, "note": "그림에서 읽은 4점에 맞춘 예시일 뿐 논문의 모수가 아님(모수 미공개). 4점에 모수 5개라 식별 불가", "top6": ill}

# ---------------------------------------------------------------- 4. 논문 안의 산술
arith = {}
# 식 3.1: 9.5%(101M) -> 1.9%(539M), 50M 풀
arith["r_from_h_D=100N"] = {"101M,h=9.5%": 0.095 * 100 * 101e6 / 50e6, "539M,h=1.9%": 0.019 * 100 * 539e6 / 50e6}
arith["r_from_h_D=10B"] = {"101M,h=9.5%": 0.095 * 10e9 / 50e6, "539M,h=1.9%": 0.019 * 10e9 / 50e6}
# 비임베딩 파라미터 12 L d^2 (어텐션 4d^2 + FFN 8d^2), 표 3
rows = [(8, 1024, "101M"), (9, 1152, "143M"), (10, 1280, "192M"), (12, 1536, "340M"), (14, 1792, "539M"), (16, 2048, "805M")]
arith["non_embedding_params_12Ld2"] = {lab: 12 * L * d * d / 1e6 for L, d, lab in rows}
# GPU 시간 -> 처리량 (6 N D / 시간), D=100N
gh = {"101M": 40, "143M": 64, "192M": 100, "340M": 264, "539M": 600, "805M": 1200}
nn = {lab: 12 * L * d * d for L, d, lab in rows}
arith["tflops_per_gpu_6ND_at_D=100N"] = {k: 6 * nn[k] * 100 * nn[k] / (gh[k] * 3600) / 1e12 for k in gh}
# 표 4 실행 수
t4 = {"German": [72, 75, 75, 77, 82], "French": [63, 64, 63, 55, 57], "Swahili": [63, 64, 63, 55, 57],
      "Math": [60, 60, 60, 60, 90], "Wiki+peS2o": [153], "Quality": [10]}
arith["table4_run_counts"] = {k: sum(v) for k, v in t4.items()}
arith["table4_total"] = sum(sum(v) for v in t4.values())
# 독일어·프랑스어·스와힐리어 GPU 시간 하한 (D=100N 가정)
sizes5 = ["101M", "143M", "192M", "340M", "539M"]
gpu = 0
for lang in ("German", "French", "Swahili"):
    gpu += sum(c * gh[s] for c, s in zip(t4[lang], sizes5))
gpu3 = 153 * 40 * 3     # 3영역: 101M, 300N 토큰 = 40 GPU시간의 3배
arith["gpu_hours_lower_bound"] = {"language_runs": gpu, "three_domain_runs": gpu3, "sum": gpu + gpu3}
# 낭비 토큰 비율 -> 같은 손실에 필요한 토큰 배수 1/(1-w)
arith["waste_to_token_multiplier"] = {str(w): 1 / (1 - w / 100) for w in (24, 26, 34, 58, 76, 88, 97, 100 - 1)}
arith["log10_error_to_multiplier"] = {str(e): 10 ** e for e in (0.07, 0.1, 0.13, 0.19, 0.47, 0.15, 0.18, 0.6, 1.01)}
# 품질 실험: Q99-100 풀 26M에서 h=0.1이 10B 토큰까지 과적합 없음(§4) -> 목표 반복 횟수
arith["quality_Q99_pool26M_h0.1_r"] = {f"D={d}B": 0.1 * d * 1e9 / 26e6 for d in (1, 10, 30)}
arith["fig4_539M_50M_pool_r8_at_10B_implied_h"] = 8 * 50e6 / 10e9
R["s5_arithmetic"] = arith

# ---------------------------------------------------------------- 5. wR2 표 대조 (표 1, 5, 10)
R["s6_wR2_cross_table"] = {
    "German test Lfix": {"T1": 0.95, "T5": 0.95, "T10_default(r*h)": 0.96},
    "German test Rep-agn": {"T1": 0.78, "T5": 0.78, "T10_default(r*h)": 0.81},
    "German test Util": {"T1": 0.72, "T5": 0.72, "T10_default(r*h)": 0.78},
    "German test Dom-agn": {"T1": -40.7, "T5": -40.7, "T10_default(r*h)": "<-1"},
    "note": "표 10은 같은 가중(max(r*h,eps))을 기본으로 쓴다고 했는데 표 1·5와 0.01~0.06 다름. 표 5에서 German Lfix는 train 0.85 < test 0.95",
}

# ---------------------------------------------------------------- 6. 하류 과제 표 11, 12 재계산
tasks = ["ARC-C", "ARC-E", "HSwag", "Lambada", "PIQA", "SciQ", "Wino"]
T11 = {  # 독일어(번역)
    ("101M", "50M"): [24.0, 31.0, 28.0, 13.7, 52.1, 60.4, 50.8, 37.2], ("101M", "100M"): [24.5, 31.2, 28.4, 15.2, 53.0, 63.2, 50.2, 37.9],
    ("101M", "500M"): [23.4, 32.6, 29.8, 17.6, 55.3, 60.1, 50.3, 38.5], ("101M", "1B"): [25.7, 30.9, 29.8, 19.1, 57.0, 59.1, 48.9, 38.6],
    ("143M", "50M"): [23.2, 29.9, 28.6, 15.3, 52.4, 61.7, 50.1, 37.3], ("143M", "100M"): [23.7, 31.9, 28.7, 16.3, 54.4, 62.3, 51.5, 38.4],
    ("143M", "500M"): [23.7, 33.5, 29.8, 19.3, 56.5, 63.2, 50.8, 39.6], ("143M", "1B"): [24.3, 33.1, 30.5, 20.7, 56.0, 62.8, 50.7, 39.7],
    ("192M", "50M"): [24.1, 31.0, 28.9, 15.4, 53.7, 62.1, 49.7, 37.8], ("192M", "100M"): [24.2, 32.7, 29.6, 16.9, 53.9, 63.2, 50.5, 38.7],
    ("192M", "500M"): [24.1, 32.3, 31.2, 20.0, 57.6, 62.7, 51.3, 39.9], ("192M", "1B"): [24.2, 35.3, 31.2, 20.8, 57.5, 62.2, 52.9, 40.6],
    ("340M", "50M"): [24.2, 31.2, 29.2, 15.7, 52.8, 62.6, 51.4, 38.2], ("340M", "100M"): [25.0, 33.0, 30.4, 18.4, 53.7, 64.2, 49.7, 39.2],
    ("340M", "500M"): [24.8, 33.8, 32.2, 24.1, 57.6, 65.3, 53.0, 41.5], ("340M", "1B"): [25.3, 36.1, 32.9, 24.6, 57.2, 64.3, 52.5, 41.8],
    ("539M", "50M"): [24.2, 31.0, 29.8, 19.0, 52.9, 64.6, 50.0, 38.8], ("539M", "100M"): [26.1, 31.8, 31.6, 19.7, 54.7, 65.3, 51.5, 40.1],
    ("539M", "500M"): [25.1, 35.3, 34.3, 23.6, 57.4, 64.5, 52.5, 41.8], ("539M", "1B"): [25.2, 37.3, 35.1, 24.3, 59.3, 65.2, 51.4, 42.6],
}
T12 = {  # 영어
    ("101M", "50M"): [23.1, 40.2, 32.9, 31.4, 64.7, 62.7, 50.7, 43.7], ("101M", "100M"): [23.1, 40.2, 32.6, 30.8, 64.9, 65.3, 49.8, 43.8],
    ("101M", "500M"): [21.3, 35.3, 28.8, 24.6, 61.6, 57.8, 51.5, 40.1], ("101M", "1B"): [21.8, 35.5, 28.0, 22.5, 60.7, 57.8, 51.5, 39.7],
    ("143M", "50M"): [23.2, 40.4, 34.6, 36.6, 65.2, 64.0, 50.5, 44.9], ("143M", "100M"): [24.6, 41.2, 34.9, 32.5, 66.5, 67.7, 51.0, 45.5],
    ("143M", "500M"): [23.3, 38.8, 32.2, 29.9, 64.6, 66.0, 48.9, 43.4], ("143M", "1B"): [22.4, 38.9, 30.3, 28.8, 63.0, 62.8, 51.9, 42.6],
    ("192M", "50M"): [24.7, 41.3, 37.9, 35.5, 67.3, 66.6, 51.9, 46.4], ("192M", "100M"): [23.9, 41.3, 36.8, 35.8, 67.7, 67.4, 51.2, 46.3],
    ("192M", "500M"): [23.4, 41.0, 35.0, 32.0, 65.8, 66.1, 50.7, 44.9], ("192M", "1B"): [22.1, 38.6, 31.3, 29.4, 63.0, 62.7, 51.8, 42.7],
    ("340M", "50M"): [24.2, 45.2, 41.9, 39.8, 68.9, 69.7, 52.9, 48.9], ("340M", "100M"): [24.3, 44.6, 42.3, 40.6, 69.2, 69.9, 51.2, 48.9],
    ("340M", "500M"): [25.4, 44.2, 40.1, 40.0, 68.5, 70.1, 51.7, 48.6], ("340M", "1B"): [24.3, 42.3, 38.5, 38.5, 66.2, 67.6, 51.3, 47.0],
    ("539M", "50M"): [26.4, 46.6, 46.5, 45.4, 70.3, 71.4, 52.8, 51.3], ("539M", "100M"): [24.7, 47.5, 46.5, 45.4, 69.5, 72.4, 53.7, 51.4],
    ("539M", "500M"): [24.6, 46.6, 45.2, 43.1, 69.2, 70.1, 52.4, 50.2], ("539M", "1B"): [24.3, 45.4, 42.3, 42.1, 67.5, 69.0, 49.7, 48.6],
}
def avg_check(T):
    out = {}
    for k, v in T.items():
        a = sum(v[:7]) / 7
        out[f"{k[0]}/{k[1]}"] = {"recomputed": round(a, 2), "reported": v[7], "diff": round(a - v[7], 2)}
    return out
c11, c12 = avg_check(T11), avg_check(T12)
R["s7_avg_recompute"] = {"T11_max_abs_diff": max(abs(x["diff"]) for x in c11.values()),
                         "T12_max_abs_diff": max(abs(x["diff"]) for x in c12.values()),
                         "T11_gt_0.06": {k: x for k, x in c11.items() if abs(x["diff"]) > 0.06},
                         "T12_gt_0.06": {k: x for k, x in c12.items() if abs(x["diff"]) > 0.06}}
# 이 평균의 무작위 수준: ARC-C 25, ARC-E 25, HSwag 25, Lambada ~0, PIQA 50, SciQ 25(4지선다), Wino 50 (추정)
chance = [25, 25, 25, 0, 50, 25, 50]
R["s7_chance_avg"] = sum(chance) / 7
# 영어 평가셋 문항 수(공개 표준 평가셋 크기; 독일어 번역판의 크기는 논문에 없음 -> 같은 문항 수라고 가정한 것)
nq = {"ARC-C": 1172, "ARC-E": 2376, "HSwag": 10042, "Lambada": 5153, "PIQA": 1838, "SciQ": 1000, "Wino": 1267}
def avg_se(p_list):
    var = sum((p / 100) * (1 - p / 100) / nq[t] for p, t in zip(p_list, tasks))
    return 100 * math.sqrt(var) / 7
se = {f"{k[0]}/{k[1]}": avg_se(v[:7]) for k, v in T11.items()}
R["s7_German_avg_se_pp_unpaired"] = {k: round(x, 2) for k, x in se.items()}
# 풀 크기 50M -> 1B 사이 평균 차이 대 SE (비짝지음 가정)
d = {}
for m in ("101M", "143M", "192M", "340M", "539M"):
    a, b = T11[(m, "50M")][7], T11[(m, "1B")][7]
    s = math.sqrt(se[f"{m}/50M"] ** 2 + se[f"{m}/1B"] ** 2)
    d[m] = {"diff_pp": round(b - a, 2), "se_pp": round(s, 2), "z": round((b - a) / s, 2)}
R["s7_German_pool_50M_vs_1B"] = d
# 모델 크기 101M -> 539M 간 (풀 1B)
a, b = T11[("101M", "1B")][7], T11[("539M", "1B")][7]
s = math.sqrt(se["101M/1B"] ** 2 + se["539M/1B"] ** 2)
R["s7_German_101M_vs_539M_pool1B"] = {"diff_pp": round(b - a, 2), "se_pp": round(s, 2), "z": round((b - a) / s, 2)}
# 단조성: 20개 평균이 풀 방향, 모델 방향 모두 단조 증가인지
mon_pool = all(T11[(m, "50M")][7] <= T11[(m, "100M")][7] <= T11[(m, "500M")][7] <= T11[(m, "1B")][7] for m in ("101M", "143M", "192M", "340M", "539M"))
ms = ["101M", "143M", "192M", "340M", "539M"]
mon_model = all(all(T11[(ms[i], p)][7] <= T11[(ms[i + 1], p)][7] for i in range(4)) for p in ("50M", "100M", "500M", "1B"))
R["s7_German_avg_monotone"] = {"in_pool": mon_pool, "in_model": mon_model}
# 영어: 539M 1B 48.6, 101M 1B 39.7 (본문 서술)
R["s7_English_text_check"] = {"539M/1B": T12[("539M", "1B")][7], "101M/1B": T12[("101M", "1B")][7]}
# 영어 50M 풀 평균(가장 적은 독일어 할당)과 1B 풀 평균 차이
R["s7_English_drop_50M_to_1B"] = {m: round(T12[(m, "1B")][7] - T12[(m, "50M")][7], 1) for m in ms}

with open(os.path.join(HERE, "mixture_checks_results.json"), "w") as f:
    json.dump(R, f, indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: R[k] for k in ("s1_identity_max_abs_diff", "s2_mixture_level_epochs", "s3_numeric_monotone_check", "s4_cap_numeric_check", "s5_arithmetic", "s7_avg_recompute", "s7_German_pool_50M_vs_1B", "s7_German_101M_vs_539M_pool1B", "s7_German_avg_monotone", "s7_English_drop_50M_to_1B", "s7_chance_avg")}, indent=1, ensure_ascii=False, default=float))
print(json.dumps(R["s4_illustrative_fits_to_fig9_reads"]["top6"][:3], indent=1))
print(R["s3_dDeff_dD"], R["s3_dDeff_dD_closed_form_residual"])
print(R["s1_value_tables"]["15.39"])
