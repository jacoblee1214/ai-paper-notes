"""논문 2407.07972의 숫자·식·그림 주장 검산. 학습 없음, 모델 없음. 순수 산술(기울기 수열을 갱신 식에 넣기), 그림에서 읽은 점의 재계산.
입력: analysis/fig1_points.json, fig23_points.json, fig4_sgd_points.json, vector_figs.json (digitize_*.py, extract_vector_figs.py가 만듦),
      repo/optimizers-llm/configs (정적 읽기).
출력: analysis/checks_results.json 과 표준 출력.
실행: python analysis/checks.py   (의존: numpy)
"""
import json
import math
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
R = {}


def load(n):
    return json.loads((A / n).read_text())


fig1, fig23, fig4, vec = load("fig1_points.json"), load("fig23_points.json"), load("fig4_sgd_points.json"), load("vector_figs.json")

# ---------------------------------------------------------------- S0 설정 산술
sizes = {  # repo configs/models: d, 층, 헤드, 단계
    "150m": dict(d=1024, L=12, steps=25000), "300m": dict(d=1024, L=24, steps=50000),
    "600m": dict(d=1408, L=24, steps=100000), "1.2b": dict(d=2048, L=24, steps=200000),
}
V, TOK_PER_STEP = 32128, 256 * 512  # embedding_size, 배치 x 길이
s0 = {}
for k, c in sizes.items():
    nonemb = 12 * c["L"] * c["d"] ** 2  # 편향 없음: 어텐션 4d^2 + MLP 8d^2
    emb = 2 * V * c["d"]  # 가중치 묶기 없음(weight_tying: false): 입력 임베딩 + 출력층
    tokens = c["steps"] * TOK_PER_STEP
    s0[k] = dict(nonemb_M=round(nonemb / 1e6, 1), total_M=round((nonemb + emb) / 1e6, 1), tokens_B=round(tokens / 1e9, 2),
                 tok_per_nonemb=round(tokens / nonemb, 1), tok_per_total=round(tokens / (nonemb + emb), 1),
                 flops_6ND_e18=round(6 * nonemb * tokens / 1e18, 2), vocab_params_share=round(emb / (nonemb + emb), 3))
R["S0_setup"] = s0
# 옵티마이저 상태 메모리(1.2b, 비임베딩+임베딩 전체 P개, fp32 상태)
P = 12 * 24 * 2048 ** 2 + 2 * V * 2048
mem = {"Adam(m,v)": 2 * P, "SGD·Signum·Lion(m)": P}
# Adafactor+모멘텀: m 전체 + 행렬마다 (행+열) 개 v. 어텐션 qkv(d x 3d), out(d x d), mlp(d x 4d), (4d x d), 층 24, 임베딩 2개(V x d)
d, L = 2048, 24
fact = L * ((d + 3 * d) + (d + d) + (d + 4 * d) + (4 * d + d)) + 2 * (V + d)
mem["Adafactor+m(행·열 v)"] = P + fact
n_blocks = L * 3 + L * 3 + 2 * L + 1 + V + 1 + 1  # qkv를 3블록, out, mlp 2개, LN(층당 2개 + 최종), 출력 행 V개(마지막 층 보정)
mem["Adalayer*(m + 블록당 스칼라)"] = P + n_blocks
R["S0_memory_1.2b_floats"] = {k: dict(floats_M=round(v / 1e6, 1), vs_adam=round(v / (2 * P), 4)) for k, v in mem.items()}

# ---------------------------------------------------------------- S1 갱신식 산술
rng = np.random.default_rng(0)
T = 400
g = rng.standard_normal(T) * np.exp(rng.standard_normal(T) * 0.5)


def adam_updates(g, b1, b2, eps=0.0):
    m = v = 0.0
    out = []
    for t, x in enumerate(g, 1):
        m = b1 * m + (1 - b1) * x
        v = b2 * v + (1 - b2) * x * x
        out.append(((m / (1 - b1 ** t)) / (math.sqrt(v / (1 - b2 ** t)) + eps), m / (1 - b1 ** t), v / (1 - b2 ** t)))
    return out


def lion_updates(g, b1, b2):
    m = 0.0
    out = []
    for x in g:
        c = b1 * m + (1 - b1) * x
        out.append(np.sign(c))
        m = b2 * m + (1 - b2) * x
    return np.array(out)


def signum_updates(g, b):  # 지수 이동 평균 모멘텀의 부호
    m = 0.0
    out = []
    for x in g:
        m = b * m + (1 - b) * x
        out.append(np.sign(m))
    return np.array(out)


s1 = {}
# (a) Signum = Lion(beta1=beta2): 코드는 betas=(beta_0, beta_0)로 LionW를 호출한다
s1["signum_equals_lion_tied"] = bool(np.array_equal(lion_updates(g, 0.9, 0.9), signum_updates(g, 0.9)))
s1["signum_vs_lion_0.9_0.95_differ_frac"] = round(float(np.mean(lion_updates(g, 0.9, 0.95) != signum_updates(g, 0.9))), 3)
# (b) 보조정리 1: beta1=beta2이면 Adam = Signum x |m|/sqrt(v) (편향 보정 포함, eps=0), 비율 <= 1
b = 0.9
ad = adam_updates(g, b, b)
sg = signum_updates(g, b)
ratio = np.array([abs(a[1]) / math.sqrt(a[2]) for a in ad])
s1["lemma1_identity_max_err"] = float(np.max(np.abs(np.array([a[0] for a in ad]) - sg * ratio)))
s1["lemma1_ratio_max_tied_b0.9"] = round(float(ratio.max()), 6)
# (c) beta1 > beta2이면 비율이 1을 넘을 수 있다(뾰족한 기울기 뒤): 최악 수열 탐색 대신 스파이크 수열 하나
spike = np.concatenate([np.full(200, 1e-3), np.full(5, 1.0), np.full(50, 1e-3)])
for (b1, b2) in [(0.9, 0.9), (0.9, 0.95), (0.98, 0.95), (0.9, 0.99)]:
    r_ = max(abs(a[0]) for a in adam_updates(spike, b1, b2))
    s1[f"spike_max_update_b1={b1}_b2={b2}"] = round(float(r_), 3)
# (c2) 모든 기울기 수열에 대한 정확한 상한(코시-슈바르츠): sup |m|/sqrt(v) = (1-b1)/sqrt(1-b2)/sqrt(1-b1^2/b2) (b1^2 < b2일 때, 편향 보정 없는 극한).
for (b1, b2) in [(0.9, 0.9), (0.9, 0.95), (0.9, 0.99), (0.95, 0.95)]:
    s1[f"sup_update_b1={b1}_b2={b2}"] = round((1 - b1) / math.sqrt(1 - b2) / math.sqrt(1 - b1 ** 2 / b2), 4)
# (d) 잡음만 있는 기울기에서 Adam 갱신 크기 / Signum 갱신 크기(=1)의 제곱평균 제곱근: sqrt((1-b1)/(1+b1)) (닫힌 식). 모의 확인.
noise = rng.standard_normal(20000)
for b1 in (0.9, 0.95):
    m = 0.0
    ms = []
    for x in noise:
        m = b1 * m + (1 - b1) * x
        ms.append(m)
    s1[f"noise_only_rms_ratio_b1={b1}"] = dict(closed_form=round(math.sqrt((1 - b1) / (1 + b1)), 4),
                                               simulated=round(float(np.sqrt(np.mean(np.square(ms[200:])))), 4))
# 표 1 최적 학습률 비 Signum/Adam, Lion/Adam
tab1 = {"Adam": [3.16e-3, 1e-3, 1e-3, 1e-3], "Adafactor": [3.16e-3, 1e-3, 1e-3, 1e-3],
        "Lion": [3.16e-4, 3.16e-4, 3.16e-4, 1e-4], "Signum": [3.16e-4, 3.16e-4, 3.16e-4, 3.16e-4]}
rs = np.array(tab1["Signum"]) / np.array(tab1["Adam"])
rl = np.array(tab1["Lion"]) / np.array(tab1["Adam"])
s1["table1_lr_ratio_signum_over_adam"] = [round(float(x), 3) for x in rs]
s1["table1_lr_ratio_signum_geomean"] = round(float(np.exp(np.mean(np.log(rs)))), 3)
s1["table1_lr_ratio_lion_geomean"] = round(float(np.exp(np.mean(np.log(rl)))), 3)
s1["grid_half_step_factor"] = round(10 ** 0.25, 3)
# (e) Adafactor(모멘텀 포함)의 행렬 분해: repo rank1_approximation = R_i C_j / mean(R) (평균 기준)
def factored(v):
    r = v.mean(axis=1)
    c = v.mean(axis=0)
    return np.outer(r, c) / r.mean()
rank1 = np.outer(rng.uniform(0.1, 3, 8), rng.uniform(0.1, 3, 6))
s1["adafactor_exact_on_rank1"] = float(np.max(np.abs(factored(rank1) - rank1)))
# 지수 이동 평균은 선형이라 분해 전후로 바뀌지 않는다(factor(EMA(g^2)) vs EMA(factor가 아니라 행·열 평균의 EMA))
gs = [rng.standard_normal((8, 6)) ** 2 * np.outer(np.linspace(1, 5, 8), np.linspace(1, 3, 6)) for _ in range(30)]
b2 = 0.95
v_full = np.zeros((8, 6)); r_ema = np.zeros(8); c_ema = np.zeros(6)
for x in gs:
    v_full = b2 * v_full + (1 - b2) * x
    r_ema = b2 * r_ema + (1 - b2) * x.mean(axis=1)
    c_ema = b2 * c_ema + (1 - b2) * x.mean(axis=0)
s1["adafactor_ema_commutes_max_err"] = float(np.max(np.abs(np.outer(r_ema, c_ema) / r_ema.mean() - factored(v_full))))
# 랭크 1이 아닌 실제 구조(행 x 열 x 잡음, 로그정규 변동)에서 분해 오차: 로그 비의 표준편차
for sig in (0.3, 1.0):
    gg = np.outer(np.exp(rng.standard_normal(256)), np.exp(rng.standard_normal(512))) * np.exp(sig * rng.standard_normal((256, 512)))
    s1[f"adafactor_log_ratio_sd_noise_sigma={sig}"] = round(float(np.std(np.log(factored(gg) / gg.mean()) - np.log(gg / gg.mean()))), 3)
# (f) Adalayer 알고리즘 1(출판된 식 p^{-1/2}||g||^2) 대 코드(grad.square().mean() = p^{-1}||g||^2): 층 크기별 갱신 크기 비
layer_p = {"LN(1024)": 1024, "out_proj(1024x1024)": 1024 * 1024, "qkv 한 블록(1024x1024)": 1024 * 1024, "MLP(1024x4096)": 1024 * 4096}
s1["adalayer_alg1_vs_code_step_scale"] = {}
for nm, p in layer_p.items():
    gl = rng.standard_normal(p)
    gn2 = float(np.sum(gl ** 2))
    step_code = np.sqrt(np.mean((gl / math.sqrt(gn2 / p)) ** 2))  # 코드: g/sqrt(mean g^2)의 RMS = 1
    step_alg1 = np.sqrt(np.mean((gl / math.sqrt(p ** -0.5 * gn2)) ** 2))
    s1["adalayer_alg1_vs_code_step_scale"][nm] = dict(p=p, code_rms=round(float(step_code), 3), alg1_rms=round(float(step_alg1), 5), p_pow_minus_quarter=round(p ** -0.25, 5))
# (g) 동결 Adalayer: tmp_beta2 = 1 - 1/(step+1)의 재귀 평균은 합/(t+1)이다(t로 나누지 않음)
v = 0.0
gsq = rng.standard_normal(1000) ** 2 + 1
for st in range(1, 1001):
    tb = 1 - 1 / (st + 1)
    v = tb * v + (1 - tb) * gsq[st - 1]
s1["freeze_running_mean_is_sum_over_t_plus_1"] = dict(recursion=float(v), sum_over_t_plus_1=float(gsq.sum() / 1001), true_mean=float(gsq.mean()), bias_factor=round(1000 / 1001, 5))
# (h) SGD: heavy-ball(감쇠 없음) beta의 유효 학습률 이득 1/(1-beta) 대 지수 이동 평균(감쇠 있음)의 이득 1
s1["sgd_gain_vs_beta"] = {str(bb): round(1 / (1 - bb), 1) for bb in (0.5, 0.8, 0.9, 0.95, 0.98, 0.99)}
R["S1_update_checks"] = s1

# ---------------------------------------------------------------- S2 그림 읽기 점검 (래스터 읽기 대 벡터 값)
vec_adam150 = {-1.0: 3.1539, -0.5: 3.0811, 0.0: 3.0742, 0.5: 3.0874, 1.0: 3.1119, 1.5: 3.1378}  # 그림 10 벡터
vec_adaf150 = {-1.0: 3.1459, -0.5: 3.0707, 0.0: 3.0645, 0.5: 3.0871, 1.0: 3.1221}  # 그림 13 벡터
vec_adaf300 = {-1.0: 3.0446, -0.5: 2.9271, 0.0: 2.8903, 0.5: 2.9087, 1.0: 2.9419, 1.5: 2.9616}
errs = []
for nm, vv, pan, opt in [("Adam150", vec_adam150, "150m", "Adam"), ("Adafactor150", vec_adaf150, "150m", "Adafactor"), ("Adafactor300", vec_adaf300, "300m", "Adafactor")]:
    for p in fig1[pan]["curves"][opt]:
        if p["k"] in vv and p["loss"] is not None:
            errs.append((nm, p["k"], p["flag"], round(p["loss"] - vv[p["k"]], 4)))
R["S2_digitize_error"] = dict(rows=errs,
                              max_abs_unflagged=round(max(abs(e[3]) for e in errs if e[2] in ("", "occluded")), 4),
                              rms_unflagged=round(float(np.sqrt(np.mean([e[3] ** 2 for e in errs if e[2] in ("", "occluded")]))), 4))

# ---------------------------------------------------------------- S3 그림 1 최적 손실, 격자 해상도
NONSGD = ["Adam", "Adafactor", "Lion", "Signum"]
curve = {pan: {opt: {p["k"]: p["loss"] for p in fig1[pan]["curves"][opt]} for opt in fig1[pan]["curves"]} for pan in fig1}
s3 = {}
for pan in curve:
    row = {}
    for opt in curve[pan]:
        cv = curve[pan][opt]
        best = cv[0.0]
        # 세 점(-0.5, 0, 0.5)에 포물선: 꼭짓점 위치(10년 단위)와 그 손실
        if opt != "SGD" and cv.get(-0.5) is not None and cv.get(0.5) is not None and best is not None:
            f_m, f_0, f_p = cv[-0.5], cv[0.0], cv[0.5]
            den = f_m - 2 * f_0 + f_p
            kv = 0.5 * 0.5 * (f_m - f_p) / den if den > 0 else 0.0
            fv = f_0 - (f_m - f_p) ** 2 / (8 * den) if den > 0 else f_0
            curv = den / (2 * 0.25)  # 손실/decade^2의 계수 a
            row[opt] = dict(best=round(best, 4), vertex_k=round(kv, 3), vertex_loss=round(fv, 4), grid_regret=round(best - fv, 4), curvature_a=round(curv, 4))
        else:
            row[opt] = dict(best=best)
    s3[pan] = row
R["S3_optimum"] = s3
# 4개 옵티마이저 순위와 격차
gaps = {}
for pan in curve:
    vals = {o: curve[pan][o][0.0] for o in NONSGD}
    mn = min(vals.values())
    gaps[pan] = dict(best=min(vals, key=vals.get), spread=round(max(vals.values()) - mn, 4),
                     adam_minus_best=round(vals["Adam"] - mn, 4), sorted=sorted(vals, key=vals.get))
R["S3_gaps"] = gaps
# 토큰 환산: 그림 1(25k 단계) 대 그림 3(100k 단계) 150m 같은 옵티마이저 최적 손실로 한 배(2배 토큰)당 손실 감소
long_std = {o: fig23["150m_long_standard"][o][3]["loss"] for o in NONSGD}
base = {o: curve["150m"][o][0.0] for o in NONSGD}
per_doubling = {o: round((base[o] - long_std[o]) / 2, 4) for o in NONSGD if long_std[o] is not None}
slope = float(np.mean(list(per_doubling.values())))
R["S5_token_equivalent"] = dict(per_doubling=per_doubling, mean_per_doubling=round(slope, 4), long_best=long_std,
                                note="조정된 150m에서 토큰 4배(25k->100k 단계)에 따른 최적 손실 감소를 2로 나눈 값. 다른 크기에는 비슷한 기울기를 가정")
R["S5_gap_as_token_factor"] = {pan: dict(adam_minus_best=gaps[pan]["adam_minus_best"], spread=gaps[pan]["spread"],
                                         token_factor_adam_vs_best=round(2 ** (gaps[pan]["adam_minus_best"] / slope), 3),
                                         token_factor_spread=round(2 ** (gaps[pan]["spread"] / slope), 3)) for pan in curve}
# 잡음 대리값 대비: 짝지은 격차(Adam - 최고)가 sqrt(2)*sigma의 몇 배인가
R["S3_gap_in_sigma"] = {pan: {f"sigma={s}": round(gaps[pan]["adam_minus_best"] / (math.sqrt(2) * s), 2) for s in (0.001, 0.002, 0.003, 0.0045)} for pan in curve}
# Adam이 4개 크기 모두에서 꼴찌이거나 공동 꼴찌인가(교환 가능 귀무가설: 한 크기에서 꼴찌일 확률 1/4)
strict_last = [p for p in curve if gaps[p]["sorted"][-1] == "Adam" and curve[p]["Adam"][0.0] - sorted(curve[p][o][0.0] for o in NONSGD)[-2] > 0.001]
R["S3_adam_last"] = dict(strict_last_sizes=strict_last, margin_over_second_worst={p: round(curve[p]["Adam"][0.0] - sorted(curve[p][o][0.0] for o in NONSGD)[-2], 4) for p in curve},
                         null_prob_if_3_of_4_strict=round(0.25 ** 3, 4), note="600m은 Adam·Adafactor·Signum이 모두 2.7400으로 읽혀(가려진 점) 순위가 정해지지 않음")

# ---------------------------------------------------------------- S4 안정 구간(격자점 수)
def width_grid(cv, delta, side):
    """최적(k=0)에서 side(+1 고학습률쪽, -1 저학습률쪽)로, 손실 <= 최적+delta인 연속 격자점의 수(0 제외). 읽을 수 없는 점은 '그림 밖(발산 또는 축 밖)'으로 센다."""
    n, k = 0, 0.0
    base_ = cv[0.0]
    while True:
        k += 0.5 * side
        v = cv.get(k, "na")
        if v == "na" or v is None or v > base_ + delta:
            return n, (None if v == "na" else v)
        n += 1


s4 = {}
for dset, store in (("fig1", None),):
    pass
panels_all = {}
for pan in curve:
    panels_all[f"fig1/{pan}"] = curve[pan]
for pn, res in fig23.items():
    panels_all[pn] = {o: {p["k"]: p["loss"] for p in res[o]} for o in res}
for name, cs in panels_all.items():
    row = {}
    for opt, cv in cs.items():
        if cv.get(0.0) is None:
            continue
        row[opt] = {}
        for dl in (0.02, 0.05, 0.10):
            hi, _ = width_grid(cv, dl, +1)
            lo, _ = width_grid(cv, dl, -1)
            row[opt][f"d{dl}"] = dict(high_side_points=hi, low_side_points=lo)
    s4[name] = row
R["S4_stability_points"] = s4

# ---------------------------------------------------------------- S6 그림 4: SGD 모멘텀 민감도는 유효 학습률 변화로 설명되는가
def interp_k(cv, k):
    ks = sorted(x for x in cv if cv[x] is not None and x <= 0.0)
    for a, b_ in zip(ks, ks[1:]):
        if a <= k <= b_:
            return cv[a] + (cv[b_] - cv[a]) * (k - a) / (b_ - a)
    return None


s6 = {}
for panel_key, sgd_curve in (("150m_standard", curve["150m"]["SGD"]), ("150m_noQKz", {p["k"]: p["loss"] for p in fig23["150m_noQKz"]["SGD"]})):
    # k=-1은 그림 1 곡선에서 읽을 수 있는 가장 낮은 점. 150m 그림 3 곡선도 같다.
    obs = fig4[panel_key]
    base_loss = sgd_curve[0.0]
    out = {}
    for bt in ("0.95", "0.9", "0.8"):
        k_eff = math.log10((1 - 0.98) / (1 - float(bt)))
        pred = interp_k(sgd_curve, k_eff)
        o = obs[bt]["loss"] if obs[bt] else None
        out[bt] = dict(eff_lr_multiple=round(10 ** k_eff, 3), predicted_from_lr_curve=None if pred is None else round(pred, 4),
                       observed=o, observed_clipped_at_axis_top=bool(obs[bt] and obs[bt]["clipped_at_top"]),
                       excess_over_base_pred=None if pred is None else round(pred - base_loss, 4),
                       excess_over_base_obs=None if o is None else round(o - base_loss, 4))
    s6[panel_key] = out
R["S6_sgd_momentum_vs_effective_lr"] = s6

# ---------------------------------------------------------------- S7 Adalayer* 주장(벡터 값)
def vcurve(fig, panel, color):
    for c in vec[fig]["panels"][panel]["curves"]:
        if [round(x, 2) for x in c["color"]] == list(color):
            return {round(q["log10x"] * 2) / 2: q["loss"] for q in c["pts"] if q["in_axes"]}
    return None


def vbest(cv):
    k = min(cv, key=cv.get)
    return k, cv[k]


def npoints(cv, delta):
    b_ = min(cv.values())
    return sum(1 for v in cv.values() if v <= b_ + delta)


COL = dict(sgd=(0.4, 0.76, 0.65), adam=(0.99, 0.55, 0.38), adalayer_star=(0.55, 0.63, 0.8), hybrid_a=(0.61, 0.18, 0.27),
           hybrid_b=(0.91, 0.44, 0.21), frozen=(0.22, 0.16, 0.33), ln_off=(0.22, 0.36, 0.61), adalayer=(0.2, 0.59, 0.66),
           adafactor=(0.91, 0.54, 0.76), af_h1=(0.33, 0.64, 0.8), af_h2=(0.29, 0.33, 0.69))
slope_doubling = slope
s7 = {}
def rec(name, fig, panel, color, ref_adam=None, ref_star=None):
    cv = vcurve(fig, panel, color)
    if cv is None:
        return
    k, bl = vbest(cv)
    row = dict(best_loss=round(bl, 4), best_k_or_log10lr=k, n_within_005=npoints(cv, 0.05), n_within_002=npoints(cv, 0.02), n_points=len(cv))
    if ref_adam is not None:
        row["minus_adam_best"] = round(bl - ref_adam, 4)
        row["token_factor_vs_adam"] = round(2 ** ((bl - ref_adam) / slope_doubling), 3)
    if ref_star is not None:
        row["minus_adalayer_star_best"] = round(bl - ref_star, 4)
    s7[name] = row
    return bl

# 150m (그림 10/9): Adam, Adalayer*, Adalayer
adam150 = vbest(vcurve("fig10", 0, COL["adam"]))[1]
star150 = vbest(vcurve("fig10", 0, COL["adalayer_star"]))[1]
rec("150m Adam", "fig10", 0, COL["adam"])
rec("150m Adalayer*", "fig10", 0, COL["adalayer_star"], adam150)
rec("150m Adalayer(보정 없음)", "fig10", 0, COL["adalayer"], adam150, star150)
rec("150m SGD(beta1=0.9)", "fig10", 0, COL["sgd"], adam150, star150)
rec("150m 하이브리드 Adalayer*(LL, 3.16e-3)+SGD(LN+행렬)", "fig8", 0, COL["hybrid_a"], adam150, star150)
rec("150m 하이브리드 Adalayer*(LL+LN, 3.16e-3)+SGD(행렬)", "fig8", 1, COL["hybrid_a"], adam150, star150)
rec("150m 하이브리드 Adalayer*(행렬, 1e-3)+SGD(LL+LN)", "fig11_12", 1, COL["hybrid_b"], adam150, star150)
rec("150m 하이브리드 Adalayer*(LL, 3.16e-3)+SGD(행렬)+LN 학습 끔", "fig13_14", 0, COL["hybrid_a"], adam150, star150)
rec("150m 동결 Adalayer*(LL·LN 제외 전부 동결)", "fig9", 0, COL["frozen"], adam150, star150)
rec("150m 동결 Adalayer*(전부 동결, 그림 17)", "fig17_18", 0, COL["frozen"], adam150, star150)
rec("150m 동결 Adalayer*(LL만 갱신, 그림 18 왼쪽)", "fig17_18", 2, COL["frozen"], adam150, star150)
rec("150m 동결 Adalayer*(LN만 갱신, 그림 18 오른쪽)", "fig17_18", 3, COL["frozen"], adam150, star150)
rec("150m 동결 Adalayer*(LL만 갱신, LN 학습 끔, 그림 19)", "fig19", 0, COL["frozen"], adam150, star150)
rec("150m Adalayer*(LN 학습 끔, 그림 19)", "fig19", 0, COL["ln_off"], adam150, star150)
rec("150m Adafactor", "fig13_14", 2, COL["adafactor"], adam150)
rec("150m Adafactor(LL+LN, 3.16e-3)+SGD(행렬)", "fig13_14", 2, COL["af_h1"], adam150)
rec("150m Adafactor(LL+LN, 1e-3)+SGD(행렬)", "fig13_14", 2, COL["af_h2"], adam150)
# 300m
adam300 = vbest(vcurve("fig9", 1, COL["adam"]))[1]
star300 = vbest(vcurve("fig9", 1, COL["adalayer_star"]))[1]
rec("300m Adam", "fig9", 1, COL["adam"])
rec("300m Adalayer*", "fig9", 1, COL["adalayer_star"], adam300)
rec("300m 동결 Adalayer*(LL·LN 제외 전부 동결)", "fig9", 1, COL["frozen"], adam300, star300)
rec("300m 하이브리드 Adalayer*(LL, 3.16e-3)+SGD(행렬)+LN 학습 끔", "fig13_14", 1, COL["hybrid_a"], adam300, star300)
rec("300m 동결 Adalayer*(전부 동결, 그림 17)", "fig17_18", 1, COL["frozen"], adam300, star300)
rec("300m 동결 Adalayer*(LL만 갱신, LN 학습 끔, 그림 19)", "fig19", 1, COL["frozen"], adam300, star300)
rec("300m Adafactor", "fig13_14", 3, COL["adafactor"], adam300)
rec("300m Adafactor(LL+LN, 3.16e-3)+SGD(행렬)", "fig13_14", 3, COL["af_h1"], adam300)
rec("300m Adafactor(LL+LN, 1e-3)+SGD(행렬)", "fig13_14", 3, COL["af_h2"], adam300)
# 600m (그림 11): Adam 600m은 그림 11에서 파선 Adam이 아니라 그림 1 래스터 값을 쓴다
adam600 = min(v for v in curve["600m"]["Adam"].values() if v is not None)
star600 = vbest(vcurve("fig11_12", 0, COL["adalayer_star"]))[1]
rec("600m Adalayer*", "fig11_12", 0, COL["adalayer_star"], adam600)
rec("600m 하이브리드 Adalayer*(LL+LN, 1e-3)+SGD(행렬)", "fig11_12", 0, COL["hybrid_b"], adam600, star600)
R["S7_adalayer_table"] = s7
R["S7_adam600_from_fig1_raster"] = round(adam600, 4)
# 하이브리드 곡선의 비단조성(이웃 점보다 0.02 이상 위로 튄 점): 잡음 크기의 하한
bumps = []
for fig, panels in vec.items():
    for pn in panels["panels"]:
        for c in pn["curves"]:
            pts = [q for q in c["pts"] if q["in_axes"]]
            ys = [q["loss"] for q in pts]
            for i in range(1, len(ys) - 1):
                lo_, hi_ = ys[i - 1], ys[i + 1]
                if ys[i] > max(lo_, hi_) + 0.02 and ys[i] < 3.7 and ys[i + 1] < 3.7 and ys[i - 1] < 3.7:
                    bumps.append(dict(fig=fig, panel=pn["panel"], label=c["label"][:60], x=pts[i]["log10x"], loss=ys[i], neighbors=[round(lo_, 4), round(hi_, 4)]))
R["S7_nonmonotone_bumps_gt_0.02"] = bumps
# Fig 8 왼쪽 패널 Adam의 10^2 점과 오른쪽 패널·그림 10의 같은 기준선 비교
a_l = vcurve("fig8", 0, COL["adam"]); a_r = vcurve("fig8", 1, COL["adam"]); a_10 = vcurve("fig10", 0, COL["adam"])
R["S7_adam_baseline_reuse_diff"] = {str(k): dict(fig8_left=a_l.get(k), fig8_right=a_r.get(k), fig10=a_10.get(k)) for k in sorted(set(a_l) | set(a_r)) if a_l.get(k) != a_r.get(k) and abs((a_l.get(k, 0) or 0) - (a_r.get(k, 0) or 0)) > 0.002}
# Adalayer* 기준선이 그림마다 같은가(재사용 확인): 150m, 최대 편차
stars = []
for fig, pidx, shift in (("fig8", 1, 0.0), ("fig10", 0, 0.0), ("fig11_12", 1, 0.0), ("fig13_14", 0, 0.0), ("fig9", 0, 2.5), ("fig17_18", 0, 2.5), ("fig17_18", 2, 2.5), ("fig17_18", 3, 2.5), ("fig19", 0, 2.5)):
    cv = vcurve(fig, pidx, COL["adalayer_star"])
    if cv:
        stars.append({round(k + shift, 1): v for k, v in cv.items()})
common = sorted(set.intersection(*[set(c) for c in stars]))
R["S7_adalayer_star_150m_reuse_max_diff"] = dict(n_figs=len(stars), common_k=common, max_diff=round(max(max(c[k] for c in stars) - min(c[k] for c in stars) for k in common), 4))

# ---------------------------------------------------------------- S9 조정 예산(저장소 config 주석 기준)
jobs = {}
for f in sorted((ROOT / "repo" / "optimizers-llm" / "configs" / "sweeps").glob("*.yaml")):
    m = re.search(r"# (\d+) jobs", f.read_text())
    jobs[f.stem] = int(m.group(1)) if m else None
hours = {"150m": 3, "300m": 6, "600m": 40, "1.2b": 60, "150m-long": 12}
lr_std = jobs["lr"] * sum(hours[k] for k in ("150m", "300m", "600m", "1.2b"))
lr_nq = jobs["lr_no_qkz"] * (hours["150m"] + hours["300m"])
lr_long = jobs["lr"] * hours["150m-long"] + jobs["lr_no_qkz"] * hours["150m-long"]
other150 = sum(v for k, v in jobs.items() if k not in ("lr", "lr_no_qkz")) * hours["150m"]
R["S9_budget"] = dict(jobs=jobs, h100_hours_lr_main=lr_std, h100_hours_lr_no_qkz=lr_nq, h100_hours_150m_long=lr_long, h100_hours_other_sweeps_150m_only=other150,
                      total_h100_hours_lower_bound=lr_std + lr_nq + lr_long + other150,
                      note="시간은 repo configs/models 주석(150m 3h, 300m 6h, 600m 40h, 1.2b 60h; 150m-long은 4배로 12h 가정). 장수·GPU 종류는 논문에 없음. 일부 스윕은 150m만이라고 주석에 있어 하한")
R["S9_seed_in_repo"] = dict(base_config_seed=0, note="configs/base-c4-t5.yaml seed: 0 하나, 스윕 파일에 seed 축 없음")
(A / "checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
for k, v in R.items():
    print("==", k)
    print(json.dumps(v, ensure_ascii=False)[:1800])
