"""From Finding to Fixing(arXiv:2610.25826 v1)의 인쇄된 표·그림 수치를 다시 계산한다.

공식 코드·궤적·문항별 결과 파일이 공개되어 있지 않아(논문에 자료 공개 절이 없음) 그림 1(이득/손실 수),
그림 2(국소화 품질 구간별 짝 변화), 표 3(오도 사례), 표 4(토큰), 표 5(금 안내), 표 6(패치 다양성)에
인쇄된 값만 입력으로 쓴다. 입력은 아래 상수(논문에서 옮긴 값)뿐이고 파일을 읽지 않는다.
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy. 수 초, 메모리 수십 MB)
모델 호출, 에이전트 실행은 없다.
"""
import json
from math import sqrt, comb
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, spearmanr

HERE = Path(__file__).resolve().parent
OUT = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5).pvalue)


# ------------------------------------------------------------------ 그림 1 (이득/손실)
# (벤치마크, 모델, 방법, N, No-FL pass@1 %, With-FL pass@1 %, gain, loss, 인쇄된 Δ pp)
F1 = [
    ("SWE", "Luna", "LocAgent", 500, 73.4, 72.0, 16, 23, -1.4),
    ("SWE", "Luna", "CoSIL", 500, 73.4, 72.0, 17, 24, -1.4),
    ("SWE", "Luna", "OrcaLoca", 500, 73.4, 71.2, 21, 32, -2.2),
    ("SWE", "DeepSeek", "LocAgent", 500, 79.0, 76.0, 15, 30, -3.0),
    ("SWE", "DeepSeek", "CoSIL", 500, 79.0, 76.8, 19, 30, -2.2),
    ("SWE", "DeepSeek", "OrcaLoca", 500, 79.0, 77.2, 21, 30, -1.8),
    ("SWE", "Gemini", "LocAgent", 500, 57.8, 57.2, 41, 44, -0.6),
    ("SWE", "Gemini", "CoSIL", 500, 57.8, 58.2, 42, 40, 0.4),
    ("SWE", "Gemini", "OrcaLoca", 500, 57.8, 57.0, 34, 38, -0.8),
    ("D4J", "Luna", "AutoFL", 854, 73.8, 73.1, 61, 67, -0.7),
    ("D4J", "Luna", "SoapFL", 854, 73.8, 72.6, 63, 73, -1.2),
    ("D4J", "Luna", "FlexFL", 854, 73.8, 73.0, 66, 73, -0.8),
    ("D4J", "DeepSeek", "AutoFL", 854, 87.9, 87.4, 53, 58, -0.6),
    ("D4J", "DeepSeek", "SoapFL", 854, 87.9, 86.2, 55, 70, -1.8),
    ("D4J", "DeepSeek", "FlexFL", 854, 87.9, 85.6, 51, 71, -2.3),
    ("D4J", "Gemini", "AutoFL", 854, 41.7, 39.3, 80, 100, -2.3),
    ("D4J", "Gemini", "SoapFL", 854, 41.7, 37.2, 72, 110, -4.4),
    ("D4J", "Gemini", "FlexFL", 854, 41.7, 39.8, 89, 105, -1.9),
]
# 논문 본문이 적은 값
PAPER_P_UNADJ = {("DeepSeek", "LocAgent", "SWE"): 0.036, ("Gemini", "SoapFL", "D4J"): 0.006}
PAPER_P_HOLM = {("DeepSeek", "LocAgent", "SWE"): 0.607, ("Gemini", "SoapFL", "D4J"): 0.107}

t1 = []
for bm, md, me, N, p0, p1, g, l, dp in F1:
    net = g - l
    ps = [mcnemar_exact(g, l)]
    d = g + l
    se = sqrt(max(d - net * net / N, 0)) / N * 100  # 짝 차이의 표준오차(pp)
    row = dict(bm=bm, model=md, method=me, N=N, noFL=p0, FL=p1, gain=g, loss=l, net=net,
               delta_printed=dp, delta_from_counts=round(100 * net / N, 2),
               delta_consistent=abs(round(100 * net / N, 1) - dp) <= 0.1 + 1e-9,
               discordant=d, discordant_pct=round(100 * d / N, 1),
               p_exact=ps[0], se_pp=round(se, 2),
               ci95_pp=[round(100 * net / N - 1.96 * se, 2), round(100 * net / N + 1.96 * se, 2)])
    # 정수 일치: No-FL 성공 수와 FL 성공 수
    s0 = round(p0 * N / 100)
    s1 = round(p1 * N / 100)
    row["succ_noFL"] = s0
    row["succ_FL_from_counts"] = s0 + net
    row["succ_FL_from_pct"] = s1
    row["succ_consistent"] = abs(s0 + net - s1) <= 1
    t1.append(row)
adj = holm([r["p_exact"] for r in t1])
for r, a in zip(t1, adj):
    r["p_holm18"] = round(a, 4)
    r["p_exact"] = round(r["p_exact"], 4)
OUT["T1_fig1"] = t1
OUT["T1_summary"] = dict(
    n_negative=sum(1 for r in t1 if r["net"] < 0),
    delta_min=min(r["delta_from_counts"] for r in t1),
    delta_max=max(r["delta_from_counts"] for r in t1),
    n_p_lt_005_unadj=[(r["model"], r["method"], r["bm"], r["p_exact"]) for r in t1 if r["p_exact"] < 0.05],
    holm_for_those=[(r["model"], r["method"], r["bm"], r["p_holm18"]) for r in t1 if r["p_exact"] < 0.05],
    all_delta_consistent=all(r["delta_consistent"] for r in t1),
    all_succ_consistent=all(r["succ_consistent"] for r in t1),
    discordant_pct_range=[min(r["discordant_pct"] for r in t1), max(r["discordant_pct"] for r in t1)],
)
# 군집(모델 x 벤치마크): 같은 No-FL 기준선을 세 방법이 공유한다
clusters = {}
for r in t1:
    clusters.setdefault((r["bm"], r["model"]), []).append(r)
t1c = []
for (bm, md), rows in clusters.items():
    t1c.append(dict(bm=bm, model=md, mean_net=round(float(np.mean([x["net"] for x in rows])), 1),
                    mean_delta_pp=round(float(np.mean([x["delta_from_counts"] for x in rows])), 2),
                    n_negative=sum(1 for x in rows if x["net"] < 0)))
OUT["T1_clusters"] = t1c
k = sum(1 for c in t1c if c["mean_delta_pp"] < 0)
OUT["T1_sign_tests"] = dict(
    settings_17_of_18_two_sided=float(binomtest(17, 18, 0.5).pvalue),
    clusters_6_of_6_two_sided=float(binomtest(k, 6, 0.5).pvalue),
    note="18개 설정은 독립이 아니다: 같은 버그, 같은 No-FL 기준선(군집당 한 번 실행)을 공유한다. 독립 기준선은 6개.",
)
# 기준선 한 번이 운 좋게 높을 때: 군집 평균 차이를 군집 내 세 비교가 공유하는 기준선 잡음으로 어림
# 짝 차이의 표준오차는 sqrt(불일치)/N. 한 No-FL 실행의 재실행 불일치율을 모르므로 가정값으로 민감도만 본다.
sens = []
for flip in (0.04, 0.06, 0.08):  # No-FL 두 번 실행 사이 불일치율 가정(비율)
    for N in (500, 854):
        se = sqrt(flip / N) * 100  # 불일치 flip*N건이 대칭 확률 1/2로 갈릴 때 net의 SD = sqrt(flip*N), pp로
        sens.append(dict(flip_rate=flip, N=N, sd_of_baseline_noise_pp=round(se, 2)))
OUT["T1_baseline_noise_sensitivity"] = dict(
    description="가정: No-FL을 다시 돌렸을 때 버그의 flip(성공이 뒤집힘) 비율. 대칭 이항 잡음이면 net의 SD = sqrt(flip*N)건. "
                "논문은 이 값을 재지 않았다(각 설정을 한 번만 실행, §6). 인쇄된 불일치율(이득+손실)/N은 7.8~22.7%.",
    rows=sens)

# 기준선 하나를 한 번씩 공유하는 군집 안의 세 비교는 같은 기준선 잡음을 공유한다.
# 군집별 평균 Δ를 군집 내 세 방법의 평균으로 쓰고, 6군집 평균과 부호를 본다.
OUT["T1_pooled_all18"] = dict(
    total_gain=sum(r["gain"] for r in t1), total_loss=sum(r["loss"] for r in t1),
    note="합산은 독립 가정이 아니므로 검정에 쓰지 않는다(같은 버그와 같은 기준선이 18행에 반복).")

# ------------------------------------------------------------------ 그림 2 (RR 구간별)
# (벤치마크, 모델, 방법) -> [(noFL%, FL%, n)] 순서: RR=0(miss), 0<RR<1(later hit), RR=1(top-1 hit)
F2 = {
    ("SWE", "Luna", "LocAgent"): [(71.0, 65.3, 124), (66.7, 66.7, 93), (76.7, 76.7, 283)],
    ("SWE", "Luna", "CoSIL"): [(60.5, 55.6, 81), (65.4, 59.3, 81), (78.4, 79.0, 338)],
    ("SWE", "Luna", "OrcaLoca"): [(60.4, 48.1, 106), (58.1, 55.8, 43), (79.2, 80.1, 351)],
    ("SWE", "DeepSeek", "LocAgent"): [(73.3, 66.3, 86), (75.0, 75.0, 52), (80.9, 78.5, 362)],
    ("SWE", "DeepSeek", "CoSIL"): [(71.3, 64.8, 122), (74.4, 77.9, 86), (83.6, 81.5, 292)],
    ("SWE", "DeepSeek", "OrcaLoca"): [(71.4, 70.6, 126), (65.2, 69.6, 23), (82.6, 80.1, 351)],
    ("SWE", "Gemini", "LocAgent"): [(46.9, 41.4, 162), (43.5, 45.7, 46), (66.1, 67.8, 292)],
    ("SWE", "Gemini", "CoSIL"): [(43.0, 38.0, 79), (46.7, 47.8, 92), (64.4, 66.0, 329)],
    ("SWE", "Gemini", "OrcaLoca"): [(42.2, 39.5, 147), (40.0, 33.3, 15), (65.4, 65.7, 338)],
    ("D4J", "Luna", "AutoFL"): [(63.0, 62.5, 216), (68.4, 63.3, 98), (79.2, 79.2, 538)],
    ("D4J", "Luna", "SoapFL"): [(70.3, 66.9, 269), (66.7, 59.1, 66), (76.5, 77.3, 519)],
    ("D4J", "Luna", "FlexFL"): [(61.3, 62.8, 137), (67.0, 53.8, 91), (77.5, 78.0, 626)],
    ("D4J", "DeepSeek", "AutoFL"): [(86.3, 80.3, 233), (84.4, 93.8, 32), (88.8, 89.9, 587)],
    ("D4J", "DeepSeek", "SoapFL"): [(86.0, 82.6, 321), (76.5, 76.5, 51), (90.5, 89.6, 482)],
    ("D4J", "DeepSeek", "FlexFL"): [(85.6, 78.4, 153), (84.3, 78.4, 102), (89.1, 88.6, 599)],
    ("D4J", "Gemini", "AutoFL"): [(32.0, 26.3, 384), (47.8, 47.8, 23), (49.9, 50.1, 445)],
    ("D4J", "Gemini", "SoapFL"): [(29.8, 24.1, 315), (35.9, 28.1, 128), (52.6, 50.1, 411)],
    ("D4J", "Gemini", "FlexFL"): [(25.9, 25.9, 205), (30.3, 27.7, 119), (50.4, 47.9, 530)],
}
F2_DELTA_PRINTED = {  # 인쇄된 Δ (miss, later, top1)
    ("SWE", "Luna", "LocAgent"): (-5.6, 0.0, 0.0), ("SWE", "Luna", "CoSIL"): (-4.9, -6.2, 0.6),
    ("SWE", "Luna", "OrcaLoca"): (-12.3, -2.3, 0.9), ("SWE", "DeepSeek", "LocAgent"): (-7.0, 0.0, -2.5),
    ("SWE", "DeepSeek", "CoSIL"): (-6.6, 3.5, -2.1), ("SWE", "DeepSeek", "OrcaLoca"): (-0.8, 4.3, -2.6),
    ("SWE", "Gemini", "LocAgent"): (-5.6, 2.2, 1.7), ("SWE", "Gemini", "CoSIL"): (-5.1, 1.1, 1.5),
    ("SWE", "Gemini", "OrcaLoca"): (-2.7, -6.7, 0.3), ("D4J", "Luna", "AutoFL"): (-0.5, -5.1, 0.0),
    ("D4J", "Luna", "SoapFL"): (-3.3, -7.6, 0.8), ("D4J", "Luna", "FlexFL"): (1.5, -13.2, 0.5),
    ("D4J", "DeepSeek", "AutoFL"): (-6.0, 9.4, 1.2), ("D4J", "DeepSeek", "SoapFL"): (-3.4, 0.0, -0.8),
    ("D4J", "DeepSeek", "FlexFL"): (-7.2, -5.9, -0.5), ("D4J", "Gemini", "AutoFL"): (-5.7, 0.0, 0.2),
    ("D4J", "Gemini", "SoapFL"): (-5.7, -7.8, -2.4), ("D4J", "Gemini", "FlexFL"): (0.0, -2.5, -2.5),
}
f1_index = {(r["bm"], r["model"], r["method"]): r for r in t1}


def pmax_mcnemar(net, n, s0):
    """net = gain - loss 가 주어졌을 때 가능한 최대 p (불일치를 최대로 둘 때). gain<=n-s0, loss<=s0."""
    best = 0.0
    best_d = None
    for loss in range(0, s0 + 1):
        gain = loss + net
        if gain < 0 or gain > n - s0:
            continue
        p = mcnemar_exact(gain, loss)
        if p >= best:
            best = p
            best_d = (gain, loss)
    return best, best_d


def pmin_mcnemar(net):
    return mcnemar_exact(max(net, 0), max(-net, 0))


t2 = []
grp_names = ["miss(RR=0)", "later_hit(0<RR<1)", "top1(RR=1)"]
for key, groups in F2.items():
    bm, md, me = key
    N = f1_index[key]["N"]
    nsum = sum(g[2] for g in groups)
    cells = []
    for gi, (p0, p1, n) in enumerate(groups):
        s0 = round(p0 * n / 100)
        s1 = round(p1 * n / 100)
        net = s1 - s0
        d_print = F2_DELTA_PRINTED[key][gi]
        row = dict(group=grp_names[gi], n=n, succ_noFL=s0, succ_FL=s1, net=net,
                   rate_check_noFL=abs(100 * s0 / n - p0) < 0.06, rate_check_FL=abs(100 * s1 / n - p1) < 0.06,
                   delta_from_counts=round(100 * net / n, 2), delta_printed=d_print,
                   delta_consistent=abs(round(100 * net / n, 1) - d_print) <= 0.11)
        lo = pmin_mcnemar(net)
        hi, hd = pmax_mcnemar(net, n, s0)
        row["p_mcnemar_best_case"] = round(lo, 4)
        row["p_mcnemar_worst_case"] = round(hi, 4)
        cells.append(row)
    tot_net = sum(c["net"] for c in cells)
    tot_s0 = sum(c["succ_noFL"] for c in cells)
    t2.append(dict(bm=bm, model=md, method=me, N=N, n_sum=nsum, n_missing=N - nsum,
                   net_sum=tot_net, net_fig1=f1_index[key]["net"],
                   noFL_succ_sum=tot_s0, noFL_succ_fig1=f1_index[key]["succ_noFL"],
                   cells=cells))
OUT["T2_fig2_rr"] = t2


def agg(gi):
    n = sum(r["cells"][gi]["n"] for r in t2)
    net = sum(r["cells"][gi]["net"] for r in t2)
    s0 = sum(r["cells"][gi]["succ_noFL"] for r in t2)
    nneg = sum(1 for r in t2 if r["cells"][gi]["net"] < 0)
    npos = sum(1 for r in t2 if r["cells"][gi]["net"] > 0)
    return dict(group=grp_names[gi], n_pooled=n, net_pooled=net, delta_pooled_pp=round(100 * net / n, 2),
                noFL_rate_pooled=round(100 * s0 / n, 1), n_cells_negative=nneg, n_cells_positive=npos,
                n_cells_zero=18 - nneg - npos)


OUT["T2_pooled"] = [agg(0), agg(1), agg(2)]
tot_net_all = sum(r["net_sum"] for r in t2)
OUT["T2_decomposition"] = dict(
    total_net_over_18=tot_net_all,
    share_from_miss_group=round(sum(r["cells"][0]["net"] for r in t2) / tot_net_all, 3),
    share_from_later_hit=round(sum(r["cells"][1]["net"] for r in t2) / tot_net_all, 3),
    share_from_top1=round(sum(r["cells"][2]["net"] for r in t2) / tot_net_all, 3),
    share_of_bugs_in_miss=round(sum(r["cells"][0]["n"] for r in t2) / sum(r["n_sum"] for r in t2), 3),
    note="합산은 같은 버그가 여러 방법·모델에 반복되므로 점추정만 의미가 있다(검정 아님).")
# 군집(모델x벤치마크)별 miss 순변화의 평균 -> 6군집 부호
cl = {}
for r in t2:
    cl.setdefault((r["bm"], r["model"]), []).append(r)
cl_rows = []
for (bm, md), rows in cl.items():
    n = sum(x["cells"][0]["n"] for x in rows)
    net = sum(x["cells"][0]["net"] for x in rows)
    n1 = sum(x["cells"][2]["n"] for x in rows)
    net1 = sum(x["cells"][2]["net"] for x in rows)
    cl_rows.append(dict(bm=bm, model=md, miss_delta_pp=round(100 * net / n, 2), top1_delta_pp=round(100 * net1 / n1, 2)))
OUT["T2_cluster_miss_vs_top1"] = cl_rows
OUT["T2_sign_tests"] = dict(
    miss_cells_negative_of_18=OUT["T2_pooled"][0]["n_cells_negative"],
    miss_cells_binom_p_two_sided=float(binomtest(OUT["T2_pooled"][0]["n_cells_negative"], 18, 0.5).pvalue),
    top1_cells_negative_of_18=OUT["T2_pooled"][2]["n_cells_negative"],
    top1_cells_positive_of_18=OUT["T2_pooled"][2]["n_cells_positive"],
    clusters_miss_negative_of_6=sum(1 for c in cl_rows if c["miss_delta_pp"] < 0),
    note="18셀은 독립이 아니다(같은 버그·기준선 공유). 군집 6에서 부호만 본다.")
# 쉬운 버그 교란: No-FL 성공률이 Top-1 구간에서 miss 구간보다 높은가
diff = [round(r["cells"][2]["succ_noFL"] / r["cells"][2]["n"] * 100 - r["cells"][0]["succ_noFL"] / r["cells"][0]["n"] * 100, 1) for r in t2]
OUT["T2_difficulty_confound"] = dict(
    noFL_rate_top1_minus_miss_pp=diff, n_positive=sum(1 for d in diff if d > 0),
    mean_diff_pp=round(float(np.mean(diff)), 1),
    note="논문 §4.1.2 주장(18개 모두 Top-1의 No-FL 성공률이 miss보다 높음)을 정수 복원으로 확인")
# FL 정확도(Top-1 비율)와 전체 Δ의 순위 상관(18셀, 모델 고정 효과 없음)
top1_share = [r["cells"][2]["n"] / r["n_sum"] for r in t2]
dels = [r["net_sum"] / r["n_sum"] * 100 for r in t2]
rho, pv = spearmanr(top1_share, dels)
OUT["T2_accuracy_vs_gain"] = dict(spearman_rho=round(float(rho), 3), p=round(float(pv), 3), n=18,
                                  note="셀 수 18, 같은 버그·기준선 공유, 모델·벤치마크 효과 통제 없음. 탐색용.")
# 같은 벤치마크·모델 안(군집 내)의 순위 상관
w = []
for key2, rows in cl.items():
    xs = [x["cells"][2]["n"] / x["n_sum"] for x in rows]
    ys = [x["net_sum"] / x["n_sum"] * 100 for x in rows]
    w.append(dict(cluster=list(key2), top1_shares=[round(v, 3) for v in xs], delta_pp=[round(v, 2) for v in ys]))
OUT["T2_within_cluster_order"] = w

# ------------------------------------------------------------------ 표 3 (오도 FL)
T3 = [  # (bm, model, method, N, anchored, recovered)
    ("SWE", "Luna", "LocAgent", 21, 21, 14), ("SWE", "Luna", "CoSIL", 27, 26, 23), ("SWE", "Luna", "OrcaLoca", 40, 39, 29),
    ("SWE", "DeepSeek", "LocAgent", 7, 7, 4), ("SWE", "DeepSeek", "CoSIL", 54, 40, 38), ("SWE", "DeepSeek", "OrcaLoca", 52, 49, 47),
    ("SWE", "Gemini", "LocAgent", 40, 33, 14), ("SWE", "Gemini", "CoSIL", 23, 18, 9), ("SWE", "Gemini", "OrcaLoca", 70, 57, 38),
    ("D4J", "Luna", "AutoFL", 139, 92, 84), ("D4J", "Luna", "SoapFL", 193, 191, 170), ("D4J", "Luna", "FlexFL", 87, 63, 52),
    ("D4J", "DeepSeek", "AutoFL", 168, 58, 51), ("D4J", "DeepSeek", "SoapFL", 175, 171, 162), ("D4J", "DeepSeek", "FlexFL", 87, 65, 61),
    ("D4J", "Gemini", "AutoFL", 172, 158, 55), ("D4J", "Gemini", "SoapFL", 206, 203, 99), ("D4J", "Gemini", "FlexFL", 104, 95, 38),
]
t3 = []
for bm, md, me, N, a, r in T3:
    t3.append(dict(bm=bm, model=md, method=me, N_misleading=N, anchored=a, recovered=r,
                   anchor_pct=round(100 * a / N, 1), anchor_ci=wilson(a, N),
                   recover_pct=round(100 * r / a, 1), recover_ci=wilson(r, a)))
OUT["T3_misleading"] = t3
for bm in ("SWE", "D4J"):
    for md in ("Luna", "DeepSeek", "Gemini"):
        rows = [x for x in t3 if x["bm"] == bm and x["model"] == md]
        a = sum(x["anchored"] for x in rows)
        r = sum(x["recovered"] for x in rows)
        N = sum(x["N_misleading"] for x in rows)
        OUT.setdefault("T3_pooled_by_cluster", []).append(dict(
            bm=bm, model=md, N=N, anchored=a, recovered=r,
            recover_pct=round(100 * r / a, 1), recover_ci=wilson(r, a)))
OUT["T3_note"] = ("복구(recovery)의 정의는 '이후 단계에서 금 파일을 열어 보거나 수정'이다. 수리 성공이 아니다. "
                  "No-FL의 같은 표적에 대한 금 파일 도달률은 보고되지 않아 복구율과 비교할 기준선이 없다. "
                  "Gemini D4J 복구율은 34.8~48.8%로, 같은 설정 전체 No-FL 도달률 88.6%보다 낮다(표적 집합이 달라 직접 비교는 아님).")

# 수동 분석: Wrong FL 40건, 추천 구현에 머문 23건(통과 9) vs 다른 곳으로 옮긴 17건(통과 13)
tab = [[9, 23 - 9], [13, 17 - 13]]
orr, pf = fisher_exact(tab)
OUT["T3_manual_wrongFL"] = dict(stay=dict(n=23, passed=9, ci=wilson(9, 23)), moved=dict(n=17, passed=13, ci=wilson(13, 17)),
                                fisher_p_two_sided=round(float(pf), 4), odds_ratio=round(float(orr), 3),
                                note="사후 구분(옮겼는가)은 처치가 아니라 결과 쪽 변수라 인과가 아니다. 쉬운 버그가 옮기기 쉬웠을 수 있다.")

# ------------------------------------------------------------------ 표 4 (토큰)
T4 = {  # (bm, model, method): (repair K, repair steps, total K, 인쇄된 repair %, 인쇄된 total %)
    ("SWE", "Luna", "NoFL"): (138.7, 12.2, 138.7), ("SWE", "Luna", "LocAgent"): (123.3, 11.5, 183.1, -11.1, 32.0),
    ("SWE", "Luna", "CoSIL"): (138.1, 12.0, 279.0, -0.4, 101.2), ("SWE", "Luna", "OrcaLoca"): (129.6, 12.0, 318.7, -6.5, 129.8),
    ("SWE", "DeepSeek", "NoFL"): (1500.0, 43.6, 1500.0), ("SWE", "DeepSeek", "LocAgent"): (1030.0, 33.3, 1260.0, -31.3, -16.4),
    ("SWE", "DeepSeek", "CoSIL"): (1290.0, 39.1, 1750.0, -13.9, 16.6), ("SWE", "DeepSeek", "OrcaLoca"): (1190.0, 37.7, 1310.0, -21.0, -12.9),
    ("SWE", "Gemini", "NoFL"): (573.9, 47.3, 573.9), ("SWE", "Gemini", "LocAgent"): (402.1, 39.7, 819.4, -29.9, 42.8),
    ("SWE", "Gemini", "CoSIL"): (500.6, 45.3, 692.7, -12.8, 20.7), ("SWE", "Gemini", "OrcaLoca"): (484.7, 43.3, 595.6, -15.5, 3.8),
    ("D4J", "Luna", "NoFL"): (129.4, 9.5, 129.4), ("D4J", "Luna", "AutoFL"): (110.7, 9.1, 130.2, -14.5, 0.6),
    ("D4J", "Luna", "SoapFL"): (111.9, 9.1, 139.0, -13.6, 7.4), ("D4J", "Luna", "FlexFL"): (108.7, 8.9, 145.3, -16.0, 12.2),
    ("D4J", "DeepSeek", "NoFL"): (802.0, 25.3, 802.0), ("D4J", "DeepSeek", "AutoFL"): (880.6, 25.0, 936.2, 9.8, 16.7),
    ("D4J", "DeepSeek", "SoapFL"): (839.5, 25.3, 899.3, 4.7, 12.1), ("D4J", "DeepSeek", "FlexFL"): (775.0, 24.0, 795.2, -3.4, -0.8),
    ("D4J", "Gemini", "NoFL"): (292.4, 26.8, 292.4), ("D4J", "Gemini", "AutoFL"): (252.3, 23.9, 287.6, -13.7, -1.7),
    ("D4J", "Gemini", "SoapFL"): (261.7, 24.0, 286.0, -10.5, -2.2), ("D4J", "Gemini", "FlexFL"): (274.6, 24.3, 294.9, -6.1, 0.9),
}
t4 = []
n_total_up = 0
n_repair_down = 0
for (bm, md, me), v in T4.items():
    if me == "NoFL":
        continue
    base = T4[(bm, md, "NoFL")]
    rep, steps, tot, rp, tp = v
    rep_pct = 100 * (rep / base[0] - 1)
    tot_pct = 100 * (tot / base[2] - 1)
    fl_tokens = tot - rep  # K 토큰: 국소화 비용(총량-수리)
    # 국소화가 수리 절감보다 크면 순증가
    saved = base[0] - rep
    t4.append(dict(bm=bm, model=md, method=me, repair_pct_calc=round(rep_pct, 1), repair_pct_printed=rp,
                   total_pct_calc=round(tot_pct, 1), total_pct_printed=tp,
                   fl_tokens_K=round(fl_tokens, 1), repair_saved_K=round(saved, 1),
                   fl_over_saved=round(fl_tokens / saved, 2) if saved > 0 else None,
                   consistent=abs(rep_pct - rp) < 0.6 and abs(tot_pct - tp) < 0.6))
    n_total_up += tot_pct > 0
    n_repair_down += rep_pct < 0
OUT["T4_tokens"] = t4
OUT["T4_summary"] = dict(n_total_increase=int(n_total_up), n_repair_decrease=int(n_repair_down),
                         all_consistent=all(r["consistent"] for r in t4),
                         note="토큰 수이고 가격이 아니다. FL 방법이 다른 모델·캐시를 쓰면 비용 순서가 바뀔 수 있다. "
                              "DeepSeek는 인쇄 단위가 M이라 3자리로 반올림된 값을 쓴다.")

# ------------------------------------------------------------------ 표 5 (금 안내)
T5 = {
    "Verified": (500, {"NoFL": 73.4, "file": 74.2, "symbol": 76.2, "cause": 77.8, "symbol+cause": 80.0}),
    "LR-issue": (500, {"NoFL": 68.4, "file": 72.4, "symbol": 73.0, "cause": 75.4, "symbol+cause": 81.4}),
    "Multimodal": (480, {"NoFL": 33.3, "file": 34.6, "symbol": 35.2, "cause": 40.0, "symbol+cause": 42.1}),
    "Pro-bug": (221, {"NoFL": 50.2, "file": 52.0, "symbol": 53.8, "cause": 52.9, "symbol+cause": 52.9}),
}
t5 = []
for ctx, (N, arms) in T5.items():
    s0 = round(arms["NoFL"] * N / 100)
    for arm, p in arms.items():
        s = round(p * N / 100)
        row = dict(context=ctx, N=N, arm=arm, pass_pct=p, succ=s, rate_check=abs(100 * s / N - p) < 0.06,
                   wilson=wilson(s, N))
        if arm != "NoFL":
            d = 100 * (s - s0) / N
            # 독립 가정(보수적: 짝 상관이 양이면 실제 SE는 더 작다)
            p1, p0 = s / N, s0 / N
            se_ind = sqrt(p1 * (1 - p1) / N + p0 * (1 - p0) / N) * 100
            row.update(delta_pp=round(d, 1), se_indep_pp=round(se_ind, 1),
                       ci95_indep_pp=[round(d - 1.96 * se_ind, 1), round(d + 1.96 * se_ind, 1)],
                       excludes_zero_even_if_independent=bool(d - 1.96 * se_ind > 0 or d + 1.96 * se_ind < 0),
                       # 짝 상관이 아주 높은 극단(불일치율 = |d|의 2배)에서의 SE: 하한
                       se_min_pp=round(sqrt(2 * abs(s - s0)) / N * 100, 2) if s != s0 else 0.0)
        t5.append(row)
OUT["T5_gold_guidance"] = t5
# 차이의 차이: 금 안내의 이득이 LR-issue에서 더 큰가
did = []
for arm in ("file", "symbol", "cause", "symbol+cause"):
    N = 500
    g_orig = (round(T5["Verified"][1][arm] * N / 100) - round(T5["Verified"][1]["NoFL"] * N / 100)) / N
    g_lr = (round(T5["LR-issue"][1][arm] * N / 100) - round(T5["LR-issue"][1]["NoFL"] * N / 100)) / N
    ps = [round(T5[c][1][a] * N / 100) / N for c in ("Verified", "LR-issue") for a in (arm, "NoFL")]
    se = sqrt(sum(p * (1 - p) / N for p in ps))
    d = 100 * (g_lr - g_orig)
    did.append(dict(arm=arm, gain_orig_pp=round(100 * g_orig, 1), gain_lr_pp=round(100 * g_lr, 1),
                    diff_in_diff_pp=round(d, 1), se_indep_pp=round(100 * se, 1),
                    z_indep=round(d / (100 * se), 2), ci95_indep=[round(d - 196 * se, 1), round(d + 196 * se, 1)]))
OUT["T5_diff_in_diff"] = did
# 원인 설명 대 금 심볼
cmp_ = []
for ctx in ("Verified", "LR-issue", "Multimodal", "Pro-bug"):
    N, arms = T5[ctx]
    a = round(arms["cause"] * N / 100)
    b = round(arms["symbol"] * N / 100)
    p1, p0 = a / N, b / N
    se = sqrt(p1 * (1 - p1) / N + p0 * (1 - p0) / N) * 100
    d = 100 * (a - b) / N
    cmp_.append(dict(context=ctx, cause_minus_symbol_pp=round(d, 1), se_indep_pp=round(se, 1),
                     ci95_indep=[round(d - 1.96 * se, 1), round(d + 1.96 * se, 1)]))
OUT["T5_cause_vs_symbol"] = cmp_

# ------------------------------------------------------------------ 표 6, 궤적 구성
t6 = [
    dict(k="SWE zero-method", num=41, den=500, pct_printed=8.2, parts=[19, 18, 4]),
    dict(k="D4J zero-method", num=27, den=854, pct_printed=3.2, parts=[16, 9, 2]),
    dict(k="SWE only insertion", num=100, den=500, pct_printed=20.0),
    dict(k="D4J only insertion", num=246, den=854, pct_printed=28.8),
    dict(k="SWE >=1 insertion-only", num=262, den=500, pct_printed=52.4),
    dict(k="D4J >=1 insertion-only", num=543, den=854, pct_printed=63.6),
    dict(k="SWE files differ", num=127, den=1095, pct_printed=11.6),
    dict(k="SWE lines differ", num=430, den=1095, pct_printed=39.3),
    dict(k="D4J files differ", num=184, den=1851, pct_printed=9.9),
    dict(k="D4J lines differ", num=827, den=1851, pct_printed=44.7),
]
for r in t6:
    r["pct_calc"] = round(100 * r["num"] / r["den"], 1)
    r["ok"] = abs(r["pct_calc"] - r["pct_printed"]) < 0.06
    if "parts" in r:
        r["parts_sum_ok"] = sum(r["parts"]) == r["num"]
    r["wilson"] = wilson(r["num"], r["den"])
OUT["T6_scope_diversity"] = t6
OUT["T6_note"] = ("'수정 줄이 다르다' 비율(SWE 39.3%, D4J 44.7%)은 서로 다른 팔의 성공 패치를 비교한 값이라 "
                  "같은 설정을 다시 돌렸을 때의 패치 차이(표집 잡음) 기준선이 없다. 유효한 대체 위치와 구별되지 않는다. "
                  "상한: 모델당 최대 500(또는 854)개 표적 중 2팔 이상 성공한 쌍 수 1,095, 1,851은 3모델 x 표적 수 "
                  "(1,500, 2,562) 안이다.")
OUT["T6_pairs_upper"] = dict(SWE=3 * 500, D4J=3 * 854, SWE_used=1095, D4J_used=1851)

# ------------------------------------------------------------------ 궤적 구성
OUT["T7_trajectories"] = dict(
    swe=3 * 4 * 500, d4j=3 * 4 * 854, total=3 * 4 * 500 + 3 * 4 * 854,
    printed_total=16248, printed_swe=6000, printed_d4j=10248,
    match=(3 * 4 * 500 == 6000 and 3 * 4 * 854 == 10248 and 6000 + 10248 == 16248),
    repeats_per_cell=1,
    note="16,248 = (3 모델 x 4 팔(No-FL + 3 FL) x 500) + (3 x 4 x 854). 반복 1회. RQ3(20개 설정, 표 5)의 궤적은 이 16,248에 들어 있지 않다(추정 8,505, Verified No-FL이 RQ1 Luna와 같으면 8,005).")
rq3 = 500 * 5 + 500 * 5 + 480 * 5 + 221 * 5
OUT["T7_rq3_trajectories"] = rq3

# 하위 정수 검산: 인쇄된 교란 (총 설정 수)
OUT["T7_settings"] = dict(rq12=3 * 2 * 4, rq3=4 * 5, total_printed=44, total_calc=3 * 2 * 4 + 4 * 5,
                          note="RQ1-2 24 + RQ3 20 = 44(표 2). 18은 FL 팔 수.")

# ------------------------------------------------------------------ 검정력: 짝 McNemar 최소 검출 효과
power = []
for N, d in ((500, 0.078), (500, 0.15), (854, 0.10), (854, 0.15)):
    nd = d * N
    # net의 SD = sqrt(nd) (대칭), 80% 검정력 5%: |net| >= (1.96+0.84)*sqrt(nd)
    mde = 2.8 * sqrt(nd) / N * 100
    power.append(dict(N=N, discordant_rate=d, mde_pp_80pct_power=round(mde, 2)))
OUT["T8_mde"] = dict(rows=power, note="불일치율은 인쇄된 이득+손실에서 7.8~22.7%. 한 설정의 80% 검정력 최소 검출 효과는 약 3~5pp(위 가정 불일치율 기준). "
                                      "인쇄된 Δ(-0.6~-4.4)는 대부분 이 아래다.")

(HERE / "recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print("written", HERE / "recompute_results.json")
