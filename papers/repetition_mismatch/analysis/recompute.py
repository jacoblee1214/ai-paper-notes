"""Repetition Mismatch (arXiv:2606.07597, Anthology 판) 표 재계산. numpy, scipy만 쓴다. 합성 자료 없음.
입력은 논문 표에서 손으로 옮긴 값(data_tables.py, 아래 상수). 실행: python3 -I analysis/recompute.py"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_tables import *

OUT = {}
HZ = [1, 2, 3, 4]

def pred_loglog(tok, fw, h, nD, tgt_tok):
    """h개 가장 작은 지평의 (토큰, 최적 반복수)를 로그-로그 직선으로 맞춰 목표 지평의 FineWeb 비율을 예측."""
    X = np.array(tok[:h], float)
    y = (1 - np.array(fw[:h])) * X / nD
    c = np.polyfit(np.log(X), np.log(y), 1)
    return 1 - np.exp(np.polyval(c, np.log(tgt_tok))) * nD / tgt_tok

# 1. 표 1 재계산 -----------------------------------------------------------
rows = []
for method, T, TOK, T1 in [("SL", T3, TOK_SL, T1_SL), ("RA", T4, TOK_RA, T1_RA)]:
    for ds in T:
        for s in SIZES:
            fw = T[ds][s]; tgt = T3[ds][s][-1]
            e1 = abs(fw[0] - tgt)  # 1-H: 가장 작은 지평의 최적을 그대로 사용
            es = [e1] + [abs(pred_loglog(TOK[ds], fw, h, ND[ds], TOK_SL[ds][-1]) - tgt) for h in (2, 3, 4)]
            for h, e in zip(HZ, es):
                rows.append(dict(method=method, ds=ds, size=s, H=h, ours=float(e), printed=T1[ds][s][h - 1]))
d = np.array([abs(r["ours"] - r["printed"]) for r in rows])
OUT["table1_repro"] = dict(
    n_cells=len(rows), n_within_0p003=int((d <= 0.003).sum()), n_within_0p05=int((d <= 0.05).sum()),
    max_abs_diff=float(d.max()), mismatches=[r for r, di in zip(rows, d) if di > 0.003],
    note="회귀는 (토큰, 최적 반복수)의 로그-로그 직선. 본문은 '선형 회귀'라고만 쓴다.")
OUT["table1_repro"]["per_H1_exact"] = bool(all(abs(r["ours"] - r["printed"]) <= 0.0005 for r in rows if r["H"] == 1))

# 2. 0.05 규칙 승/무/패 (표 1 인쇄값) --------------------------------------
def tally(sizes, hs, sl=T1_SL, ra=T1_RA, thr=0.05):
    w = t = l = 0
    for ds in sl:
        for s in sizes:
            for h in hs:
                a, b = sl[ds][s][h - 1], ra[ds][s][h - 1]
                if b <= a - thr + 1e-9: w += 1       # RA 승(오차가 0.05 이상 작음)
                elif a <= b - thr + 1e-9: l += 1
                else: t += 1
    return dict(RA_win=w, tie=t, SL_win=l)
big = ["124M", "345M", "757M", "1.17B"]
OUT["tally_0p05"] = {f"H{h}": dict(all=tally(SIZES, [h]), ge124M=tally(big, [h])) for h in HZ}
dec = OUT["tally_0p05"]["H1"]["ge124M"]
OUT["sign_test_H1_ge124M"] = dict(**dec, p_two_sided=float(stats.binomtest(dec["RA_win"], dec["RA_win"] + dec["SL_win"], 0.5).pvalue) if dec["RA_win"] + dec["SL_win"] else None)
# 같은 예산 비교: RA 1-H(6.2%) 대 SL 2-H(18.7%)
cmp_ = []
for ds in T1_SL:
    for s in SIZES:
        cmp_.append(dict(ds=ds, size=s, RA_1H=T1_RA[ds][s][0], SL_2H=T1_SL[ds][s][1], SL_2H_better_or_equal=T1_SL[ds][s][1] <= T1_RA[ds][s][0]))
OUT["budget_RA1H_vs_SL2H"] = dict(cells=cmp_, n_SL2H_le_RA1H=sum(c["SL_2H_better_or_equal"] for c in cmp_),
                                  n_SL2H_le_RA1H_ge124M=sum(c["SL_2H_better_or_equal"] for c in cmp_ if c["size"] != "30M"),
                                  n_ge124M=sum(1 for c in cmp_ if c["size"] != "30M"))
OUT["budget_RA1H_vs_SL2H"]["ge757M"] = [c for c in cmp_ if c["size"] in ("757M", "1.17B")]

# 3. 상수 예측기 바닥(표본 내) ---------------------------------------------
const_rows = {}
for ds in T3:
    tg = np.array([T3[ds][s][-1] for s in big])
    c = float(np.median(tg))
    ra1 = np.array([T1_RA[ds][s][0] for s in big])
    cerr = np.abs(tg - c)
    const_rows[ds] = dict(const=c, const_err=cerr.tolist(), RA_1H_err=ra1.tolist(), mean_const=float(cerr.mean()), mean_RA_1H=float(ra1.mean()))
OUT["constant_floor_ge124M_in_sample"] = const_rows
# 외부 상수 0.85(논문 안 쓰는 값, 사전 지식으로 가장 단순한 값)
OUT["constant_0p85"] = {ds: dict(err=[abs(0.85 - T3[ds][s][-1]) for s in big], mean=float(np.mean([abs(0.85 - T3[ds][s][-1]) for s in big])),
                                 RA_1H_mean=float(np.mean([T1_RA[ds][s][0] for s in big]))) for ds in T3}

# 4. 대리 최적 대 목표 최적 순위 상관(10개 구성: 5크기 x 2자료) ---------------
def spear(x, y):
    r = stats.spearmanr(x, y); return float(r.statistic)
rng = np.random.default_rng(0)
def boot_ci(x, y, B=2000):
    n = len(x); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(set(x[idx])) < 2 or len(set(y[idx])) < 2: continue
        vals.append(stats.spearmanr(x[idx], y[idx]).statistic)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)]
def perm_p(x, y, B=20000):
    obs = stats.spearmanr(x, y).statistic; cnt = 0
    for _ in range(B):
        if abs(stats.spearmanr(x, rng.permutation(y)).statistic) >= abs(obs) - 1e-12: cnt += 1
    return float((cnt + 1) / (B + 1))
tgt = np.array([T3[ds][s][-1] for ds in T3 for s in SIZES])
rank = {}
for lab, T in [("SL_H1_proxy_vs_target", T3), ("RA_H1_proxy_vs_target", T4)]:
    prox = np.array([T[ds][s][0] for ds in T for s in SIZES])
    rank[lab] = dict(spearman=spear(prox, tgt), ci95=boot_ci(prox, tgt), perm_p=perm_p(prox, tgt), proxy=prox.tolist(), target=tgt.tolist())
# 크기를 고정하고 지평 순위(축소된 비교): 같은 구성에서 5 지평 최적의 상관은 SL이 크기별로 단조 증가
OUT["rank_corr_across_configs"] = rank
OUT["rank_corr_note"] = "논문은 순위 상관을 보고하지 않는다. 혼합 격자(0.05 간격)별 손실은 그림 2에만 있고 표는 없다. 여기서는 구성 10개(크기 5 x 자료 2)에서 대리 지평의 최적과 목표 최적의 순위만 본다."


# 4.b 1-H 예측의 부호 있는 오차(대리 최적 - 목표 최적, FineWeb 비율)
signed = {}
for lab, T in [("SL", T3), ("RA", T4)]:
    v = [T[ds][s][0] - T3[ds][s][-1] for ds in T for s in SIZES]
    signed[lab] = dict(values=v, n_pos=int(sum(x > 0 for x in v)), n_neg=int(sum(x < 0 for x in v)), n_zero=int(sum(x == 0 for x in v)))
k = signed["RA"]["n_pos"]; n = k + signed["RA"]["n_neg"]
signed["RA"]["sign_test_p"] = float(stats.binomtest(k, n, 0.5).pvalue)
OUT["signed_error_H1"] = signed

# 5. 목표 지평의 최적 반복수 ---------------------------------------------------
reps = {}
for ds in T3:
    reps[ds] = {s: float((1 - T3[ds][s][-1]) * TOK_SL[ds][-1] / ND[ds]) for s in SIZES}
OUT["optimal_reps_at_target"] = reps
reps_h1 = {}
for ds in T3:
    reps_h1[ds] = {s: float((1 - T3[ds][s][0]) * TOK_SL[ds][0] / ND[ds]) for s in SIZES}
OUT["optimal_reps_at_smallest_SL_horizon"] = reps_h1

# 6. 표 5 비용 -----------------------------------------------------------------
per_run = [232, 468, 936, 1870]; target = 3740
cum = np.cumsum(per_run)
OUT["table5_cost"] = dict(cum_M=cum.tolist(), pct=[float(c / target * 100) for c in cum], printed_pct=[6.2, 18.7, 43.7, 93.7],
                          ratio_SL2H_over_RA1H=float(cum[1] / cum[0]), ratio_SL4H_over_RA1H=float(cum[3] / cum[0]))

# 7. 표 16 부트스트랩 표와 시드 잡음 ---------------------------------------------
W = dict(r=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90], loss=[3.6058, 3.4138, 3.1777, 3.2998, 3.1145, 3.1098, 3.1908],
         diff=[0.1920, 0.2361, -0.1221, 0.1853, 0.0046, -0.0810], lo=[0.1783, 0.2245, -0.1348, 0.1236, -0.0047, -0.0891], hi=[0.2059, 0.2474, -0.1101, 0.2470, 0.0137, -0.0731])
P = dict(r=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90], loss=[4.4201, 3.8595, 3.5539, 3.4284, 3.0449, 2.8889, 2.7339, 2.9091, 2.7141, 2.7237, 2.8684],
         diff=[0.5606, 0.3055, 0.1255, 0.3835, 0.1561, 0.1549, -0.1752, 0.1950, -0.0096, -0.1447], lo=[0.5339, 0.2891, 0.1123, 0.3701, 0.1465, 0.1464, -0.1837, 0.1879, -0.0157, -0.1976], hi=[0.5869, 0.3223, 0.1390, 0.3964, 0.1660, 0.1635, -0.1668, 0.2024, -0.0037, -0.0918])
SEED_SD_MAX, SEED_RANGE_MAX = 0.0016, 0.0031
t16 = {}
for name, D in [("WikiText", W), ("PubMed", P)]:
    L = np.array(D["loss"]); d_re = L[:-1] - L[1:]
    dd = np.array(D["diff"])
    nonmono = [(D["r"][i], D["r"][i + 1], float(L[i + 1] - L[i])) for i in range(len(L) - 1) if np.sign(L[i + 1] - L[i]) != np.sign(L[i] - L[i - 1]) and i > 0]
    # 부호 반전(지역 극값) 개수와 인접 손실차의 크기
    sign_changes = int(sum(1 for i in range(1, len(L) - 1) if (L[i] - L[i - 1]) * (L[i + 1] - L[i]) < 0))
    adj = np.abs(np.diff(L))
    argmin = int(np.argmin(L)); neigh = [float(L[argmin] - L[j]) for j in (argmin - 1, argmin + 1) if 0 <= j < len(L)]
    ci_half = (np.array(D["hi"]) - np.array(D["lo"])) / 2
    t16[name] = dict(max_abs_recompute_vs_printed_diff=float(np.max(np.abs(d_re - dd))), argmin_ratio=D["r"][argmin],
                     n_local_extrema_inner=sign_changes, adjacent_abs_diffs=adj.tolist(),
                     median_adjacent_abs_diff=float(np.median(adj)), max_adjacent_abs_diff=float(adj.max()),
                     min_adjacent_abs_diff=float(adj.min()), argmin_minus_neighbors=neigh,
                     ci_halfwidth_median=float(np.median(ci_half)),
                     ratio_median_adjacent_to_seedSD=float(np.median(adj) / SEED_SD_MAX),
                     CIs_excluding_zero=[bool(lo * hi > 0) for lo, hi in zip(D["lo"], D["hi"])],
                     argmin_gap_over_seed_range=[abs(x) / SEED_RANGE_MAX for x in neigh])
OUT["table16"] = t16
OUT["seed_noise_table6"] = dict(range_max=SEED_RANGE_MAX, sd_max=SEED_SD_MAX,
    configs=[dict(cfg="960M@0.65", losses=[2.6720, 2.6745, 2.6745]), dict(cfg="960M@0.70", losses=[2.6616, 2.6623, 2.6647]), dict(cfg="1.92B@0.70", losses=[2.6536, 2.6554, 2.6541])])
for c in OUT["seed_noise_table6"]["configs"]:
    c["sd"] = float(np.std(c["losses"], ddof=1)); c["range"] = float(max(c["losses"]) - min(c["losses"]))
# 시드 잡음이 측정된 곳은 1.17B의 표본 3개 구성(2원 PubMed), 목표 지평과 낮은 비율 구간이 아님.
# 7.b 부트스트랩 구간은 검증 서열(131,072토큰/256 = 512서열)의 표집만 반영한다. 학습 시드, 학습률, 지평 선택은 반영하지 않는다.
OUT["val_sequences"] = 131072 // 256


# 7.c 최적에서 비율이 어긋났을 때의 손실 불이익(표 16, 1.17B 목표 지평, 범위 안의 칸만)
pen = {}
for name, D in [("WikiText", W), ("PubMed", P)]:
    r = np.array(D["r"]); L = np.array(D["loss"]); k = int(np.argmin(L)); row = {}
    for off in (-0.15, -0.10, -0.05, 0.05, 0.10):
        tgt_r = round(r[k] + off, 2)
        idx = np.where(np.isclose(r, tgt_r))[0]
        row[f"{off:+.2f}"] = float(L[idx[0]] - L[k]) if len(idx) else None
    pen[name] = dict(argmin=float(r[k]), loss_penalty=row)
OUT["table16_loss_penalty"] = pen

# 8. 3원 혼합 표 11, 표 7-15 ---------------------------------------------------
t11_124 = {"Baseline1 (0.3,.35,.35)": 2.94270, "Optimal (0.45,.25,.3)": 2.91820, "4H (0.51,.245,.245)": 2.91950, "3H (0.56,.22,.22)": 2.92830,
           "2H (0.57,.215,.215)": 2.92965, "Baseline2 (0.65,.175,.175)": 2.95570, "1H (0.75,.125,.125)": 3.01300}
t11_757 = {"Optimal/2H (0.65,.175,.175)": 2.76990, "Baseline1 (0.65,.15,.2)": 2.77510, "Baseline2 (0.825,.075,.1)": 2.83365, "1H (0.85,.075,.075)": 2.85175}
def gaps(d, ref):
    return {k: float(v - d[ref]) for k, v in d.items()}
OUT["three_source"] = dict(
    s124_gap_vs_opt=gaps(t11_124, "Optimal (0.45,.25,.3)"), s757_gap_vs_opt=gaps(t11_757, "Optimal/2H (0.65,.175,.175)"),
    seed_range_ref=SEED_RANGE_MAX,
    note="3원 혼합에는 시드 반복이 없다. 2원 PubMed 1.17B의 시드 범위 0.0031을 참고선으로 썼다. 124M에서 3H 대 4H 차 0.0088, 2H 대 3H 차 0.0013, 4H 대 최적 0.0013.",
    s124_neighbors_of_opt={"(0.4,.3,.3)": 2.92300, "(0.45,.3,.25)": 2.91915, "(0.45,.275,.275)": 2.91935, "(0.5,.25,.25)": 2.92115},
    note2="3원 예측 회귀식은 공식 노트북(results_viz.ipynb, 셀 41)의 방식, 즉 FineWeb 비율 자체의 로그를 로그 토큰에 직선 적합이다. 본문에는 쓰여 있지 않다.")
def _f(tok, fw, h, tgt):
    c = np.polyfit(np.log(tok[:h]), np.log(fw[:h]), 1); return float(np.exp(np.polyval(c, np.log(tgt))))
_tok = np.array([7238, 14480, 28908, 57842], float) * 128 * 256
OUT["three_source"]["pred_loglogFW"] = {
    "124M": dict(opt_FW_by_subsample=[0.75, 0.70, 0.65, 0.55], pred_2H_3H_4H=[_f(_tok, [.75, .70, .65, .55], h, 3.84e9) for h in (2, 3, 4)], printed=[0.57, 0.56, 0.51], target_opt_FW=0.45),
    "757M": dict(opt_FW_by_subsample=[0.85, 0.80, 0.80, 0.75], pred_2H_3H_4H=[_f(_tok, [.85, .80, .80, .75], h, 3.84e9) for h in (2, 3, 4)], printed_2H=0.65, target_opt_FW=0.65)}
sub_opt = {"124M": {"1/16": ((0.75, .125, .125), 3.50460), "1/8": ((0.70, .15, .15), 3.32235), "1/4": ((0.65, .175, .175), 3.16845), "1/2": ((0.55, .225, .225), 3.03345)},
           "757M": {"1/16": ((0.85, .075, .075), 3.38515), "1/8": ((0.80, .1, .1), 3.20075), "1/4": ((0.80, .1, .1), 3.03955), "1/2": ((0.75, .125, .125), 2.89195)}}
OUT["three_source_subsample_optima"] = {k: {s: dict(mix=v[0], loss=v[1]) for s, v in d.items()} for k, d in sub_opt.items()}
OUT["three_source_target_optimum"] = {"124M": (0.45, 0.25, 0.30), "757M": (0.65, 0.175, 0.175)}

# 9. 인쇄값 내부 점검 ------------------------------------------------------------
sizes_params = {"30M": 29915520, "124M": 123532032, "345M": 344550528, "757M": 756672000, "1.17B": 1169045248}
def nparams(L, d, V=50257, T=1024):  # 12 L d^2 + V d. V=50257은 공식 train_gpt.py의 vocab_size(가중치 묶음, RoPE라 위치 임베딩 없음)
    return 12 * L * d * d + V * d
cfg = {"30M": (6, 384), "124M": (12, 768), "345M": (18, 1152), "757M": (24, 1536), "1.17B": (28, 1792)}
OUT["param_check"] = {s: dict(printed=sizes_params[s], approx_12Ld2_plus_Vd=int(nparams(*cfg[s])), ratio=float(nparams(*cfg[s]) / sizes_params[s])) for s in cfg}
OUT["tokens_check"] = dict(wikitext_train=116881107, pubmed_train=120000060,
    batch_x_seq=128 * 256, steps_for_3p74B=3.74e9 / (128 * 256), tgt_wikitext_M=3740, tgt_pubmed_M=3840)
OUT["val_tokens"] = dict(val_tokens=131072, seq_len=256, n_seq=131072 // 256)
# 공식 train_gpt.py의 배치 구성: 1차 자료(FineWeb) 서열 수 = int(비율 * 128), 나머지는 고품질. 실제 FineWeb 비율은 명목보다 최대 0.0063 낮다.
OUT["realized_fineweb_share"] = {f"{round(0.05 * k, 2):.2f}": dict(realized=int(round(0.05 * k, 2) * 128) / 128, gap=round(0.05 * k, 2) - int(round(0.05 * k, 2) * 128) / 128) for k in range(0, 21)}
OUT["realized_gap_max"] = max(v["gap"] for v in OUT["realized_fineweb_share"].values())

json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ["table1_repro", "tally_0p05", "sign_test_H1_ge124M", "rank_corr_across_configs", "table5_cost", "constant_0p85", "constant_floor_ge124M_in_sample", "optimal_reps_at_target", "param_check"]}, ensure_ascii=False, indent=1)[:9000])
print(json.dumps(OUT["budget_RA1H_vs_SL2H"]["n_SL2H_le_RA1H"]), OUT["budget_RA1H_vs_SL2H"]["n_SL2H_le_RA1H_ge124M"], OUT["budget_RA1H_vs_SL2H"]["n_ge124M"])
print(json.dumps(OUT["table16"], ensure_ascii=False, indent=1)[:3000])

