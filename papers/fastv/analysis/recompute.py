"""FastV(arXiv:2403.06764 v3) 인쇄 수치 재계산. 모델 추론·학습·몬테카를로 없음, 표와 식 산술만.

실행(저장소 루트): OMP_NUM_THREADS=1 python3 fastv/analysis/recompute.py  (numpy, scipy 필요, 1초 미만)
결과: recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

OUT = Path(__file__).with_name("recompute_results.json")
res = {}

# ---------------------------------------------------------------- 모델 상수
# LLaMA-7B(Vicuna-7B): d=4096, m=11008, T=32 / 13B: d=5120, m=13824, T=40 (공개 config 값)
MODELS = {
    "llava7b": dict(d=4096, m=11008, T=32, n_img=576),
    "llava13b": dict(d=5120, m=13824, T=40, n_img=576),
    "qwenvl7b": dict(d=4096, m=11008, T=32, n_img=256),
}


def layer_flops(n, d, m):
    """논문 4.2절: 층 하나 4nd^2 + 2n^2 d + 2ndm (단위는 곱셈-덧셈 쌍 근사)."""
    return 4 * n * d * d + 2 * n * n * d + 2 * n * d * m


def eq5_ratio(n, n_hat, d, m, T, K):
    """식 (5)의 FLOPs 비율(= 1 - 감소율)."""
    num = K * layer_flops(n, d, m) + (T - K) * layer_flops(n_hat, d, m)
    return num / (T * layer_flops(n, d, m))


def avg_layer_flops(n, n_hat, d, m, T, K):
    return (K * layer_flops(n, d, m) + (T - K) * layer_flops(n_hat, d, m)) / T


def n_hat_image_only(n, n_img, R):
    return n - R * n_img


# ---------------------------------------------------------------- 표 1 (K, R, Flops(B), ratio%, Nocaps, Flickr, A-OKVQA, MMMU, Avg)
BASE = (None, None)
T1 = {
    "llava7b": [
        ("base", None, 99.3, 100, 99.8, 67.9, 76.7, 34.8, 69.8),
        (2, .90, 19.9, 20, 72.1, 43.7, 70.1, 35.0, 55.2),
        (2, .75, 32.8, 33, 94.6, 63.6, 75.5, 34.8, 67.1),
        (2, .50, 54.6, 55, 99.7, 67.5, 77.0, 34.4, 69.7),
        (3, .90, 22.8, 23, 87.2, 55.8, 71.9, 34.8, 62.4),
        (3, .75, 34.8, 35, 98.0, 65.0, 74.7, 34.1, 68.0),
        (3, .50, 56.6, 57, 99.7, 68.3, 76.7, 34.3, 69.8),
        (5, .90, 27.8, 28, 88.6, 59.3, 70.6, 33.9, 63.1),
        (5, .75, 39.7, 40, 98.5, 66.3, 74.8, 34.3, 68.5),
        (5, .50, 59.6, 60, 99.2, 67.9, 76.8, 34.3, 69.6),
        (0, .90, 18.9, 19, 7.0, 53.2, 66.8, 34.7, 40.4),
        (0, .75, 28.8, 29, 27.2, 61.4, 72.8, 35.1, 49.1),
        (0, .50, 51.6, 52, 100.9, 65.5, 75.3, 34.3, 69.0),
    ],
    "llava13b": [
        ("base", None, 154.6, 100, 102.8, 73.0, 82.0, 36.4, 73.6),
        (2, .90, 29.7, 19, 87.9, 62.0, 75.0, 36.3, 65.3),
        (2, .75, 50.2, 32, 100.5, 72.5, 80.9, 38.1, 73.0),
        (2, .50, 84.6, 55, 103.1, 73.4, 81.0, 36.7, 73.6),
        (3, .90, 33.0, 21, 90.2, 63.6, 75.2, 34.9, 66.0),
        (3, .75, 52.9, 34, 100.9, 72.1, 79.5, 36.4, 72.2),
        (3, .50, 86.4, 56, 102.7, 73.4, 81.3, 36.4, 73.5),
        (5, .90, 39.6, 26, 93.5, 67.4, 75.8, 35.4, 68.0),
        (5, .75, 58.4, 38, 101.4, 72.5, 80.0, 36.2, 72.5),
        (5, .50, 90.1, 58, 102.5, 73.5, 81.2, 36.6, 73.5),
    ],
    "qwenvl7b": [
        ("base", None, 71.9, 100, 94.9, 72.5, 75.6, 35.8, 69.7),
        (2, .90, 15.8, 22, 81.9, 61.5, 68.5, 35.3, 61.7),
        (2, .75, 24.4, 34, 90.5, 67.0, 75.1, 35.3, 67.0),
        (2, .50, 39.5, 55, 94.4, 71.4, 75.3, 35.6, 69.2),
    ],
}

# 1) 표 1 안의 내부 정합: 비율 = Flops/기준선, Avg = 네 지표 평균
t1 = {}
for model, rows in T1.items():
    base_f = rows[0][2]
    bad_ratio, bad_avg = [], []
    for r in rows:
        K, R, f, ratio, a, b, c, d_, avg = r
        if round(100 * f / base_f) != ratio:
            bad_ratio.append((K, R, round(100 * f / base_f, 2), ratio))
        mean4 = (a + b + c + d_) / 4
        if abs(round(mean4, 1) - avg) > 0.051:
            bad_avg.append((K, R, round(mean4, 2), avg))
    t1[model] = dict(rows=len(rows), ratio_mismatch=bad_ratio, avg_mismatch=bad_avg)
res["table1_internal"] = t1

# 2) 식 (5)로 FLOPs 열 재현. LLaVA: 총 n = 576 + 35 = 611, 이미지 토큰만 R만큼 버림
fit = {}
for model in ("llava7b", "llava13b"):
    p = MODELS[model]
    d, m, T, ni = p["d"], p["m"], p["T"], p["n_img"]
    rows = T1[model]
    n = 611
    out = []
    for r in rows:
        K, R, f, ratio = r[0], r[1], r[2], r[3]
        if K == "base":
            pred = layer_flops(n, d, m) / 1e9
            pr = 1.0
            pr_all = 1.0
        else:
            nh = n_hat_image_only(n, ni, R)
            pred = avg_layer_flops(n, nh, d, m, T, K) / 1e9
            pr = eq5_ratio(n, nh, d, m, T, K)
            pr_all = eq5_ratio(n, (1 - R) * n, d, m, T, K)
        out.append(dict(K=K, R=R, printed_B=f, eq5_image_only_B=round(pred, 2),
                        printed_ratio=ratio, eq5_ratio_image_only=round(100 * pr, 1),
                        eq5_ratio_all_tokens=round(100 * pr_all, 1)))
    max_dev_B = max(abs(o["printed_B"] - o["eq5_image_only_B"]) / o["printed_B"] for o in out)
    max_dev_ratio = max(abs(o["printed_ratio"] - o["eq5_ratio_image_only"]) for o in out)
    fit[model] = dict(n=n, rows=out, max_rel_dev_B=round(max_dev_B, 4), max_abs_dev_ratio_pp=round(max_dev_ratio, 2))
res["flops_column_eq5_n611"] = fit

# 총 FLOPs 대 인쇄 열: 표 1의 "Flops(B)"가 층 평균인지
p = MODELS["llava7b"]
tot_macs = p["T"] * layer_flops(611, p["d"], p["m"])
res["flops_unit_check"] = dict(
    per_layer_B=round(layer_flops(611, p["d"], p["m"]) / 1e9, 2),
    total_T_layers_B=round(tot_macs / 1e9, 1),
    ratio_total_over_printed=round(tot_macs / 1e9 / 99.3, 2),
    note="인쇄값 99.3은 층 하나(T로 나눈 평균) 값에 해당. 총 prefill 곱셈-덧셈은 약 3.2e12")

# n을 자유 변수로 놓은 최소제곱: 어떤 n이 LLaVA 비율 열을 가장 잘 재현하나(이미지만 vs 전체 토큰)
def fit_n(model, mode):
    p = MODELS[model]
    d, m, T, ni = p["d"], p["m"], p["T"], p["n_img"]
    rows = [r for r in T1[model] if r[0] != "base"]

    def resid(x):
        n = x[0]
        out = []
        for r in rows:
            K, R, ratio = r[0], r[1], r[3]
            nh = n - R * ni if mode == "image_only" else (1 - R) * n
            out.append(100 * eq5_ratio(n, nh, d, m, T, K) - ratio)
        return out

    s = least_squares(resid, [ni + 30.0], bounds=(ni + 1, 5000))
    r = np.array(resid(s.x))
    return dict(n=round(float(s.x[0]), 1), rms_pp=round(float(np.sqrt((r ** 2).mean())), 3),
                max_abs_pp=round(float(np.abs(r).max()), 3))


nfit = {}
for model in ("llava7b", "llava13b", "qwenvl7b"):
    nfit[model] = dict(image_only=fit_n(model, "image_only"), all_tokens=fit_n(model, "all_tokens"))
res["fit_total_tokens_n"] = nfit

# Qwen-VL 절대값 71.9B: 층 FLOPs 식에서 n을 역산(m = 11008 또는 22016)
qw = {}
for m_ in (11008, 22016):
    lo, hi = 10.0, 3000.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if layer_flops(mid, 4096, m_) / 1e9 < 71.9:
            lo = mid
        else:
            hi = mid
    qw[m_] = round(lo, 1)
res["qwen_baseline_n_from_abs"] = dict(n_by_m=qw, n_from_ratio_fit=nfit["qwenvl7b"]["image_only"]["n"])

# 표 1 7B/13B에서 1 %p 넘게 어긋나는 행(이미지만 버림 가정, n=611)
res["rows_over_1pp"] = [
    dict(model=mname, K=o["K"], R=o["R"], printed=o["printed_ratio"], eq5=o["eq5_ratio_image_only"])
    for mname in ("llava7b", "llava13b") for o in fit[mname]["rows"]
    if o["K"] != "base" and abs(o["printed_ratio"] - o["eq5_ratio_image_only"]) > 1.0]

# 3) 인용 수치 "약 45% 감소" 와 FLOPs 감소율의 세 가지 가정 (K=2, R=50%)
p = MODELS["llava7b"]
def red(n, nh):
    return 100 * (1 - eq5_ratio(n, nh, p["d"], p["m"], p["T"], 2))
res["claim_45pct"] = dict(
    image_only_n611=round(red(611, 611 - 288), 1),
    all_tokens_R_on_n=round(red(611, 305.5), 1),
    linear_only_limit=round(100 * (1 - (2 + 30 * 0.5) / 32), 1),
    note="논문 식 (5)는 n_hat=(1-R%)n(모든 토큰), 표의 비율은 이미지 토큰만 버린 값에 해당")

# 3b) 표의 n=611은 시스템 35 + 이미지 576만 센 값(그림 3의 평균 지시문 135토큰은 빠짐). 지시문을 넣으면
inst = {}
for extra in (0, 135, 135 + 150):
    nn_ = 611 + extra
    inst[extra] = round(red(nn_, nn_ - 288), 1)
res["claim_45pct"]["reduction_pct_by_extra_text_tokens_k2_r50"] = inst

# 4) LLaMA SwiGLU FFN(3 행렬)로 고친 비율. FFN 항을 3ndm으로 바꾸고 상대 변화를 본다
def layer_flops_swiglu(n, d, m):
    return 4 * n * d * d + 2 * n * n * d + 3 * n * d * m

def ratio_swiglu(n, nh, d, m, T, K):
    return (K * layer_flops_swiglu(n, d, m) + (T - K) * layer_flops_swiglu(nh, d, m)) / (T * layer_flops_swiglu(n, d, m))

sw = []
for K, R in [(2, .5), (2, .75), (2, .9), (5, .5), (0, .5)]:
    nh = 611 - R * 576
    sw.append(dict(K=K, R=R, eq5=round(100 * eq5_ratio(611, nh, p["d"], p["m"], p["T"], K), 2),
                   swiglu=round(100 * ratio_swiglu(611, nh, p["d"], p["m"], p["T"], K), 2)))
res["swiglu_correction_llava7b"] = sw

# 5) 비디오 표 6: 52.3%(K=2), 57.1%(K=5), R=50%. 총 토큰 n과 이미지 토큰 2048을 가정해 n을 역산
p = MODELS["llava7b"]
def vid_resid(x, ni=2048):
    n = x[0]
    return [100 * eq5_ratio(n, n - 0.5 * ni, p["d"], p["m"], p["T"], 2) - 52.3,
            100 * eq5_ratio(n, n - 0.5 * ni, p["d"], p["m"], p["T"], 5) - 57.1]
s = least_squares(vid_resid, [2100.0], bounds=(2049, 9000))
res["table6_video_n"] = dict(n_fit=round(float(s.x[0]), 1), resid_pp=[round(v, 2) for v in vid_resid(s.x)],
                             image_only_n_img=2048,
                             note="K=2와 K=5의 두 값을 한 n으로 설명할 수 있는지(7B 구조 가정)")

# 6) 표 3 MME 총점: 14개 하위 점수의 합
mme_base = [185.00, 155.00, 133.33, 170.00, 125.00, 160.72, 152.54, 161.25, 170.50, 118.50, 128.41, 42.50, 77.50, 47.50]
mme_fv = [185.00, 155.00, 133.33, 175.00, 132.50, 159.77, 153.15, 161.75, 168.25, 117.00, 126.43, 42.50, 82.50, 57.50]
res["table3_mme"] = dict(sum_base=round(sum(mme_base), 2), printed_base=1827.75,
                         sum_fastv=round(sum(mme_fv), 2), printed_fastv=1849.68,
                         diff_fastv_minus_base=round(sum(mme_fv) - sum(mme_base), 2),
                         n_subtasks_up=sum(a > b for a, b in zip(mme_fv, mme_base)),
                         n_subtasks_down=sum(a < b for a, b in zip(mme_fv, mme_base)),
                         n_subtasks_equal=sum(a == b for a, b in zip(mme_fv, mme_base)))

# 7) 표 6 평균 열
t6 = {"base": ([0.18, 0.70, 0.56], [2.5, 3.9, 3.5], 0.48, 3.3),
      "K2": ([0.21, 0.71, 0.55], [2.6, 3.9, 3.5], 0.49, 3.3),
      "K5": ([0.20, 0.71, 0.57], [2.6, 4.0, 3.5], 0.49, 3.4)}
res["table6_avg"] = {k: dict(acc=round(sum(v[0]) / 3, 3), printed_acc=v[2], score=round(sum(v[1]) / 3, 2), printed_score=v[3])
                     for k, v in t6.items()}

# 8) 표 7(절제): 기준선(재학습)과 각 변형의 차이, 평균
T7 = {
    "retrained": (100.3, 70.2, 78.5, 34.5),
    "a_train50pct_tokens": (98.5, 68.5, 76.8, 33.5),
    "b_fastv_k2_r50": (100.1, 70.0, 78.4, 34.6),
    "c_fastv_random": (99.5, 68.3, 78.2, 34.2),
    "d_system_prompt": (89.2, 64.3, 69.2, 33.8),
    "f_instruction": (77.3, 50.1, 56.5, 29.5),
}
res["table7"] = {k: dict(vals=v, avg=round(sum(v) / 4, 2),
                         diff_vs_b=[round(x - y, 2) for x, y in zip(v, T7["b_fastv_k2_r50"])])
                 for k, v in T7.items()}
res["table7"]["b_minus_c_avg"] = round(sum(T7["b_fastv_k2_r50"]) / 4 - sum(T7["c_fastv_random"]) / 4, 3)
res["table7"]["b_vs_table1_baseline"] = dict(
    table1_base_7b=T1["llava7b"][0][4:8], table7_retrained=T7["retrained"],
    note="표 1 기준선은 공개 LLaVA-1.5-7B, 표 7 기준선은 저자가 재학습한 모델이라 같은 모델이 아니다")

# 9) 지연(표 4)과 FLOPs의 비교
lat = {
    "paper_A40": {"7B": 0.344, "7B_fastv": 0.230, "13B": 0.539, "13B_fastv": 0.341,
                  "tot7": 394, "tot7f": 263, "tot13": 617, "tot13f": 390},
    "repo_README_A100_13B": {"van": 0.203, "R25": 0.181, "R50": 0.155, "R75": 0.124, "van7": 0.138},
}
a = lat["paper_A40"]
res["table4_latency"] = dict(
    ratio_7b=round(a["7B_fastv"] / a["7B"], 3), ratio_13b=round(a["13B_fastv"] / a["13B"], 3),
    total_time_ratio_7b=round(a["tot7f"] / a["tot7"], 3), total_time_ratio_13b=round(a["tot13f"] / a["tot13"], 3),
    flops_ratio_k0_r50_7b=52, mem_ratio_7b=round(16 / 19, 3), mem_ratio_13b=round(30 / 38, 3),
    fastv13_vs_7b_paper=round(a["13B_fastv"] / a["7B"], 3),
)
b = lat["repo_README_A100_13B"]
nh = {R: 611 - R * 576 for R in (.25, .5, .75)}
res["repo_latency_A100_13B"] = dict(
    latency_ratio={R: round(v / b["van"], 3) for R, v in (("R25", b["R25"]), ("R50", b["R50"]), ("R75", b["R75"]))},
    eq5_ratio_k2={R: round(eq5_ratio(611, nh[R], 5120, 13824, 40, 2), 3) for R in (.25, .5, .75)},
    fastv13_R50_vs_7b_vanilla=round(b["R50"] / b["van7"], 3),
    fastv13_R75_vs_7b_vanilla=round(b["R75"] / b["van7"], 3),
)

# 10) 표본 크기 점검 (벤치마크 크기는 공개 값에 대한 가정이며 논문에 적혀 있지 않음)
def se_acc(p, n):
    return math.sqrt(p * (1 - p) / n)

N_AOK, N_MMMU = 1145, 900
mm_reach = {}
for N in (900, 150):
    vals = sorted({round(100 * k / N, 1) for k in range(N + 1)})
    ok = {v: (round(v, 1) in vals) for v in
          [34.8, 34.4, 35.0, 34.1, 34.3, 33.9, 34.7, 35.1, 34.5, 33.5, 34.6, 34.2, 33.8, 29.5, 36.4, 36.3, 38.1, 36.7, 34.9, 35.4, 36.2, 36.6, 35.8, 35.3, 35.6]}
    mm_reach[N] = dict(unreachable=[v for v, o in ok.items() if not o], n_checked=len(ok))
res["mmmu_granularity"] = mm_reach
allv = [34.8, 34.4, 35.0, 34.1, 34.3, 33.9, 34.7, 35.1, 34.5, 33.5, 34.6, 34.2, 33.8, 29.5, 36.4, 36.3, 38.1, 36.7, 34.9, 35.4, 36.2, 36.6, 35.8, 35.3, 35.6]
t1_only = [v for v in allv if v not in (34.5, 33.5, 29.5)]
def reach_all(vs, N):
    s_ = {round(100 * k / N, 1) for k in range(N + 1)}
    return all(v in s_ for v in vs)
res["mmmu_granularity"]["N_reaching_all_25_values_up_to_2000"] = [N for N in range(50, 2001) if reach_all(allv, N)][:15]
res["mmmu_granularity"]["table1_values_reachable_N900"] = reach_all(t1_only, 900)

se = {
    "aokvqa_base_7b": round(100 * se_acc(.767, N_AOK), 2),
    "aokvqa_diff_unpaired_95ci_halfwidth_pp": round(100 * 1.96 * math.sqrt(2) * se_acc(.767, N_AOK), 2),
    "mmmu_base_7b": round(100 * se_acc(.348, N_MMMU), 2),
    "mmmu_diff_unpaired_95ci_halfwidth_pp": round(100 * 1.96 * math.sqrt(2) * se_acc(.348, N_MMMU), 2),
    "mmmu_13b_k2_r75_minus_base_pp": round(38.1 - 36.4, 2),
    "assumed_n": dict(aokvqa_val=N_AOK, mmmu_val=N_MMMU),
}
res["sampling_error"] = se

# 11) 13B(K=2, R=75%) A-OKVQA 80.9 대 82.0, K=2 R=50% 평균이 기준선과 같은지 등 요약 차이
summ = {}
for model, rows in T1.items():
    b0 = rows[0]
    for r in rows[1:]:
        if r[0] == 2 and r[1] == .5:
            summ[model] = dict(avg_diff=round(r[8] - b0[8], 2), flops_ratio=r[3],
                               per_metric_diff=[round(x - y, 1) for x, y in zip(r[4:8], b0[4:8])])
res["k2_r50_vs_base"] = summ

# 12) 그림 3 내부 정합: 토큰 수(35, 576, 135, 150)와 어텐션 효율 비(sys:img:ins:out)에서 배분 λ를 역산해 인쇄값과 비교
sizes = {"sys": 35, "img": 576, "ins": 135, "out": 150}
def lam_from_eff(eff):
    w = {k: eff[k] * sizes[k] for k in sizes}
    tot = sum(w.values())
    return {k: round(v / tot, 3) for k, v in w.items()}
res["fig3_consistency"] = dict(
    deep=lam_from_eff({"sys": 472, "img": 1, "ins": 3, "out": 12.8}), deep_printed={"sys": 0.85, "img": 0.03, "ins": 0.02, "out": 0.10},
    shallow=lam_from_eff({"sys": 2, "img": 1, "ins": 3, "out": 9}), shallow_printed={"sys": 0.03, "img": 0.24, "ins": 0.16, "out": 0.57},
    intro_0p21pct=round(100 / 472, 3))

# 13) "13B + FastV가 7B보다 싸다" : 표 1 열은 층 평균이라 층 수(32 대 40)를 곱해 총량으로 비교
tot7 = 32 * 99.3
tot13 = {f"K2_R{int(R*100)}": round(40 * v, 1) for R, v in ((.5, 84.6), (.75, 50.2), (.9, 29.7))}
res["abstract_13b_vs_7b_total"] = dict(total_7b_baseline_B=round(tot7, 1), total_13b_fastv_B=tot13,
                                      ratio_to_7b={k: round(v / tot7, 3) for k, v in tot13.items()},
                                      naive_col_compare=dict(K2_R50=round(84.6 / 99.3, 3)))

# 14) 비디오 표 6: 데이터셋당 첫 1,000문항(부록), 정확도 차의 독립 z
vid = {"TGIF": (0.18, 0.21, 0.20), "MSVD": (0.70, 0.71, 0.71), "MSRVTT": (0.56, 0.55, 0.57)}
res["table6_z"] = {}
for k, (b, k2, k5) in vid.items():
    se1 = math.sqrt(b * (1 - b) / 1000 + k2 * (1 - k2) / 1000)
    res["table6_z"][k] = dict(diff_k2=round(k2 - b, 3), z_k2=round((k2 - b) / se1, 2),
                              diff_k5=round(k5 - b, 3), z_k5=round((k5 - b) / math.sqrt(b * (1 - b) / 1000 + k5 * (1 - k5) / 1000), 2))

# 15) 표 4: 총 시간 / 예제당 지연 = 예제 수 (A-OKVQA 개발 집합 1,145문항과 일치하나)
secs = {"7B": 6 * 60 + 34, "7B_fastv": 4 * 60 + 23, "13B": 10 * 60 + 17, "13B_fastv": 6 * 60 + 30}
per = {"7B": .344, "7B_fastv": .230, "13B": .539, "13B_fastv": .341}
res["table4_n_examples"] = {k: round(secs[k] / per[k], 1) for k in secs}
# 고정 비용 비율 추정: 지연비 = f + (1-f) * FLOPs비 (비례하지 않는 몫 f)
def fixed_frac(lat_ratio, flops_ratio):
    return round((lat_ratio - flops_ratio) / (1 - flops_ratio), 3)
res["latency_fixed_fraction_est"] = dict(
    paper_A40_7b=fixed_frac(0.230 / 0.344, 0.521), paper_A40_13b=fixed_frac(0.341 / 0.539, 0.521),
    repo_A100_13b_k2={R: fixed_frac(v / 0.203, eq5_ratio(611, 611 - r * 576, 5120, 13824, 40, 2))
                      for R, r, v in (("R25", .25, .181), ("R50", .5, .155), ("R75", .75, .124))})
# 메모리 절감 3 GB(7B), 8 GB(13B)를 시퀀스 하나의 KV로 설명할 수 있나 (fp16, K=0, R=50%: 288토큰)
def kv_mib(tokens, T_, d_):
    return tokens * 2 * T_ * d_ * 2 / 2 ** 20
res["table4_memory_vs_kv"] = dict(
    kv_saved_mib_7b=round(kv_mib(288, 32, 4096), 1), reported_saved_gb_7b=3,
    kv_saved_mib_13b=round(kv_mib(288, 40, 5120), 1), reported_saved_gb_13b=8)

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("table1_internal", "flops_unit_check", "fit_total_tokens_n", "claim_45pct", "table3_mme", "table4_latency", "repo_latency_A100_13B", "table7", "mmmu_granularity", "sampling_error", "table6_video_n", "swiglu_correction_llava7b")}, ensure_ascii=False, indent=1, default=str))
