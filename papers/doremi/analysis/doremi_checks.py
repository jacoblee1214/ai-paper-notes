"""DoReMi (arXiv:2305.10429v4) 검산. 표 재계산, 식 검산, 비용 산술, 그림에서 읽은 값의 속도 배수. 학습·표본 추출 없음.

  V1  알고리즘 1: 한 스텝 값, 일정 초과 손실에서의 닫힌 식, 평활 하한, 포화에 걸리는 스텝, 표 1의 평균 정규화
  V2  표 1·2·8 산술(합, 차이 열, 배율, TV, KL, 유효 도메인 수), 저자 저장소 가중치 파일과 대조
  V3  표 3·4·6·7 재계산(평균, 최악, 이긴 도메인 수), 도메인 가중치 변화 대 로그 퍼플렉시티 변화의 상관
  V4  표 5 재계산(평균, 과제별 차이), 평가 표본 오차(표준 평가셋 크기 가정)
  V5  비용: 표 9로 매개변수 수, FLOPs 비율, 8%와 2.6배의 보정, 반복 DoReMi 비용
  V6  부록 D: 보조정리 1 기호 검산, 식 15-18, 도메인 3 오차가 줄어드는 n3 구간, 이항분포 정확 기댓값
  V7  그림 3(a), 5에서 읽은 값(analysis/fig_reads.json)의 속도 배수

실행: OMP_NUM_THREADS=1 python3 -I analysis/doremi_checks.py   (numpy, scipy, sympy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
OUT = {}

# ------------------------------------------------------------------ 논문 표 (v4)
DOM = ["Pile-CC", "PubMed Central", "Books3", "OpenWebText2", "ArXiv", "Github", "FreeLaw", "StackExchange",
       "USPTO Backgrounds", "PubMed Abstracts", "Gutenberg (PG-19)", "OpenSubtitles", "Wikipedia (en)",
       "DM Mathematics", "Ubuntu IRC", "BookCorpus2", "EuroParl", "HackerNews", "YoutubeSubtitles", "PhilPapers",
       "NIH ExPorter", "Enron Emails"]
# 표 8 (기준선, 280M, 1B) 순서는 DOM
T8 = {"base": [0.1121, 0.1071, 0.0676, 0.1247, 0.1052, 0.0427, 0.0386, 0.0929, 0.0420, 0.0845, 0.0199, 0.0124, 0.0919,
               0.0198, 0.0074, 0.0044, 0.0043, 0.0075, 0.0042, 0.0027, 0.0052, 0.0030],
      "d280": [0.6057, 0.0046, 0.0224, 0.1019, 0.0036, 0.0179, 0.0043, 0.0153, 0.0036, 0.0113, 0.0072, 0.0047, 0.0699,
               0.0018, 0.0093, 0.0061, 0.0062, 0.0134, 0.0502, 0.0274, 0.0063, 0.0070],
      "d1b": [0.1199, 0.0149, 0.0739, 0.3289, 0.0384, 0.0129, 0.0148, 0.0452, 0.0260, 0.1461, 0.0250, 0.0017, 0.0962,
              0.0004, 0.0044, 0.0029, 0.0078, 0.0058, 0.0159, 0.0063, 0.0094, 0.0033]}
# 표 1의 "차이" 열 (표 1 순서는 차이 오름차순 정렬이라 이름으로 연결)
T1_DIFF = {"Pile-CC": 0.4936, "YoutubeSubtitles": 0.0460, "PhilPapers": 0.0247, "HackerNews": 0.0059, "Enron Emails": 0.0040,
           "EuroParl": 0.0019, "Ubuntu IRC": 0.0019, "BookCorpus2": 0.0017, "NIH ExPorter": 0.0011, "OpenSubtitles": -0.0077,
           "Gutenberg (PG-19)": -0.0127, "DM Mathematics": -0.0180, "Wikipedia (en)": -0.0220, "OpenWebText2": -0.0228,
           "Github": -0.0248, "FreeLaw": -0.0343, "USPTO Backgrounds": -0.0384, "Books3": -0.0452, "PubMed Abstracts": -0.0732,
           "StackExchange": -0.0776, "ArXiv": -0.1016, "PubMed Central": -0.1025}
# 표 4 (기준선, 70M, 150M, 280M, 1B) -> 8B
T4 = {"Pile-CC": [1.64, 1.51, 1.48, 1.41, 1.55], "PubMed Central": [1.60, 1.58, 1.54, 1.46, 1.56],
      "Books3": [1.65, 1.52, 1.50, 1.42, 1.57], "OpenWebText2": [1.66, 1.48, 1.54, 1.36, 1.58],
      "ArXiv": [1.64, 1.56, 1.53, 1.38, 1.51], "Github": [1.65, 1.55, 1.54, 1.42, 1.53],
      "FreeLaw": [1.64, 1.55, 1.54, 1.45, 1.55], "StackExchange": [1.61, 1.52, 1.54, 1.39, 1.55],
      "USPTO Backgrounds": [1.70, 1.53, 1.50, 1.41, 1.56], "PubMed Abstracts": [1.61, 1.56, 1.51, 1.44, 1.55],
      "Gutenberg (PG-19)": [1.70, 1.56, 1.54, 1.35, 1.52], "OpenSubtitles": [1.58, 1.56, 1.52, 1.40, 1.55],
      "Wikipedia (en)": [1.66, 1.49, 1.53, 1.35, 1.56], "DM Mathematics": [1.63, 1.50, 1.56, 1.38, 1.48],
      "Ubuntu IRC": [1.71, 1.53, 1.49, 1.42, 1.48], "BookCorpus2": [1.64, 1.57, 1.54, 1.43, 1.57],
      "EuroParl": [1.59, 1.52, 1.51, 1.37, 1.53], "HackerNews": [1.66, 1.50, 1.55, 1.45, 1.55],
      "YoutubeSubtitles": [1.67, 1.63, 1.55, 1.42, 1.53], "PhilPapers": [1.67, 1.55, 1.49, 1.39, 1.53],
      "NIH ExPorter": [1.63, 1.51, 1.48, 1.36, 1.52], "Enron Emails": [1.62, 1.48, 1.52, 1.44, 1.56]}
T3A = {"Baseline (8B)": (1.71, 1.64, 0), "DoReMi (70M->8B)": (1.63, 1.53, 22), "DoReMi (150M->8B)": (1.56, 1.52, 22),
       "DoReMi (280M->8B)": (1.46, 1.40, 22), "DoReMi (1B->8B)": (1.58, 1.54, 22)}
T5 = {"LAMBADA": [20.10, 22.55, 29.19, 20.59, 26.20], "NaturalQuestions": [4.35, 6.01, 7.73, 6.26, 5.10],
      "SQuADv2": [44.43, 42.22, 51.89, 46.53, 40.99], "TriviaQA": [24.55, 32.25, 34.86, 30.01, 26.30],
      "WebQuestions": [6.74, 8.71, 9.15, 9.15, 6.99]}
T5_AVG = [20.03, 22.35, 26.56, 22.51, 21.11]
T5_COLS = ["Baseline", "1B->8B", "280M->8B", "150M->8B", "70M->8B"]
EVAL_N = {"LAMBADA": 5153, "NaturalQuestions": 3610, "SQuADv2": 11873, "TriviaQA": 11313, "WebQuestions": 2032}  # 표준 평가셋(논문 미기재, 가정)
T2 = {"Round 1": [0.09, 0.44, 0.10, 0.16, 0.11, 0.10], "Round 2": [0.05, 0.51, 0.22, 0.04, 0.17, 0.02],
      "Round 3": [0.05, 0.51, 0.22, 0.04, 0.17, 0.02], "Downstream-tuned": [0.06, 0.42, 0.27, 0.02, 0.20, 0.02]}
T2_DOM = ["Wikipedia", "Filtered webpages", "Conversations", "Forums", "Books", "News"]
T6 = {"280": [(2.39, 2.32, 0), (2.19, 2.13, 22), (2.33, 2.27, 19)], "510": [(2.14, 2.08, 0), (2.14, 2.06, 15), (2.23, 2.18, 0)],
      "760": [(2.05, 1.97, 0), (2.00, 1.94, 17), (2.15, 2.10, 0)], "1B": [(1.94, 1.87, 0), (1.92, 1.83, 19), (2.11, 2.02, 0)]}
T9 = {"70M": (3, 4, 64, 256, 1024), "150M": (6, 8, 64, 512, 2048), "280M": (12, 12, 64, 768, 3072), "510M": (12, 16, 64, 1024, 8192),
      "760M": (12, 20, 64, 1280, 8192), "1B": (16, 32, 64, 2048, 8192), "8B": (32, 32, 128, 4096, 24576)}


def r(x, n=4):
    return round(float(x), n)


# ==================================================================== V1 알고리즘 1
def step(alpha, lam, eta=1.0, c=1e-3):
    k = len(alpha)
    a = alpha * np.exp(eta * lam)
    a = a / a.sum()
    return (1 - c) * a + c / k


v1 = {}
k = 3
a0 = np.ones(k) / k
lam = np.array([0.30, 0.10, 0.0])
a1 = step(a0, lam)
v1["one_step_k3"] = {"alpha0": a0.tolist(), "lam": lam.tolist(), "alpha1": [r(x, 6) for x in a1],
                     "hand": [r((1 - 1e-3) * math.exp(l) / sum(math.exp(m) for m in lam) + 1e-3 / 3, 6) for l in lam],
                     "sum": r(a1.sum(), 12)}
# 일정 초과 손실 lam, 평활 없음: alpha_t = softmax(eta*t*lam). 평활 있음은 반복.
ts = [1, 10, 100, 1000]
cl = {}
for c in (0.0, 1e-3):
    a = a0.copy()
    rows = {}
    for t in range(1, 1001):
        a = step(a, lam, 1.0, c)
        if t in ts:
            closed = np.exp(t * lam) / np.exp(t * lam).sum() if c == 0 else None
            rows[t] = {"alpha": [float(f"{x:.6g}") for x in a],
                       "closed_form_err": (float(np.abs(a - closed).max()) if closed is not None else None)}
    cl[f"c={c}"] = rows
v1["const_lambda_traj"] = cl
# 평활 하한과 상한
kk = 22
c = 1e-3
v1["smoothing"] = {"k": kk, "c": c, "floor_each": c / kk, "cap_one_domain": (1 - c) + c / kk,
                   "note": "평활 때문에 어떤 도메인도 c/k 아래로 내려가지 않고 한 도메인은 최대 1-c+c/k"}
# 비율이 e^x 배 벌어지는 데 필요한 스텝: eta*dlam*t = x
v1["steps_to_ratio_e10"] = {f"dlam={d}": r(10 / d, 1) for d in (0.5, 0.1, 0.05, 0.01, 0.001)}
v1["steps_total_note"] = "T=200000. dlam(도메인 간 초과 손실 차이)가 0.001 이어도 1만 스텝이면 e^10 배: 가중치는 피드백(초과 손실이 줄어듦)이 없으면 곧 포화"
# 도메인이 미니배치에 없을 확률 (균등 표집, b=512, k=22) -> 저장소는 이전 값을 유지
v1["absent_domain_prob"] = {"(21/22)^512": float((21 / 22) ** 512), "note": "저장소 trainer.py: 도메인이 배치에 없으면 직전 초과 손실 유지(논문 알고리즘 1에는 없음). 확률은 무시할 만함"}
# 평균 반환: 단순 평균은 합 1
rng_traj = np.array([step(a0, lam, 1.0, 1e-3)] * 5)
v1["average_sums_to_1"] = r(rng_traj.mean(0).sum(), 12)
# 식 1 대 알고리즘의 불일치: 식 1은 클리핑 없음. 클리핑이 평균 초과 손실을 바꾸는 예
ex = np.array([-0.4, -0.1, 0.0, 0.2, 0.5])
v1["clip_effect_example"] = {"token_excess": ex.tolist(), "mean_unclipped": r(ex.mean()), "mean_clipped": r(np.clip(ex, 0, None).mean()),
                             "note": "음수 초과 손실(제안 모델이 참조보다 좋은 토큰)은 알고리즘 1에서 0으로 잘리므로 도메인 점수는 식 1(클리핑 없음)과 다르고 항상 0 이상"}
OUT["V1_algorithm1"] = v1

# ==================================================================== V2 표 1·2·8
v2 = {}
b, d, d1 = (np.array(T8[x]) for x in ("base", "d280", "d1b"))
v2["sums"] = {"baseline": r(b.sum()), "doremi280": r(d.sum()), "doremi1B": r(d1.sum())}
diff = d - b
v2["table1_diff_col_maxabs_err"] = r(max(abs(diff[i] - T1_DIFF[DOM[i]]) for i in range(22)), 6)
v2["table1_diff_sum"] = r(diff.sum(), 6)
v2["table1_diff_mismatch"] = {DOM[i]: [r(diff[i], 4), T1_DIFF[DOM[i]]] for i in range(22) if abs(diff[i] - T1_DIFF[DOM[i]]) > 6e-5}
ratio = d / b
order = np.argsort(-ratio)
v2["ratio_280_over_base"] = {DOM[i]: r(ratio[i], 3) for i in order}
v2["n_up_280"] = int((diff > 0).sum()); v2["n_down_280"] = int((diff < 0).sum())
v2["top1_share_280"] = [DOM[int(np.argmax(d))], r(d.max())]
v2["top1_share_1B"] = [DOM[int(np.argmax(d1))], r(d1.max())]
tv = lambda p, q: 0.5 * np.abs(p - q).sum()
kl = lambda p, q: float((p * np.log(p / q)).sum())
v2["TV"] = {"base_vs_280": r(tv(b, d)), "base_vs_1B": r(tv(b, d1)), "280_vs_1B": r(tv(d, d1))}
v2["KL_nats"] = {"280_vs_base": r(kl(d, b)), "1B_vs_base": r(kl(d1, b)), "280_vs_1B": r(kl(d, d1))}
neff = lambda p: float(1 / (p ** 2).sum())
v2["effective_domains_1_over_sum_sq"] = {"base": r(neff(b / b.sum()), 2), "280": r(neff(d / d.sum()), 2), "1B": r(neff(d1 / d1.sum()), 2)}
v2["corr_280_vs_1B"] = {"pearson_log": r(np.corrcoef(np.log(d), np.log(d1))[0, 1], 3), "spearman": r(stats.spearmanr(d, d1)[0], 3),
                        "pearson_raw": r(np.corrcoef(d, d1)[0, 1], 3)}
# 소수 도메인 비교: 1B는 280M과 어디서 가장 크게 다른가
big = np.argsort(-np.abs(d1 - d))[:4]
v2["largest_280_vs_1B_gaps"] = {DOM[i]: [d[i], d1[i]] for i in big}
# 토큰 수: 200k 스텝 x 512 x 1024
T_TOK = 200_000 * 512 * 1024
v2["train_tokens_per_8B_run"] = T_TOK
v2["tokens_per_domain_280_billions"] = {DOM[i]: r(d[i] * T_TOK / 1e9, 2) for i in np.argsort(-d)[:4]}
v2["tokens_per_domain_base_billions"] = {DOM[i]: r(b[i] * T_TOK / 1e9, 2) for i in np.argsort(-d)[:4]}
# 저장소 파일 대조
repo = ROOT / "repo/configs"
if repo.exists():
    rp = json.load(open(repo / "pile_doremi_280M_256kvocab_paper.json"))["train_domain_weights"]
    rb = json.load(open(repo / "pile_baseline_256kvocab.json"))["train_domain_weights"]
    v2["repo_paper_weights_vs_table1"] = {"max_abs_diff": max(abs(rp[x] - d[i]) for i, x in enumerate(DOM)), "n_domains": len(rp), "sum": r(sum(rp.values()))}
    v2["repo_baseline_vs_table1"] = {"max_abs_diff": max(abs(rb[x] - b[i]) for i, x in enumerate(DOM)), "sum": r(sum(rb.values()))}
# 표 2 (GLaM)
v2["table2"] = {k_: {"sum": r(sum(v), 4)} for k_, v in T2.items()}
v2["table2_n_domains_in_table"] = len(T2_DOM)
v2["table2_text_says_domains"] = 8
v2["table2_round2_vs_round3_maxdiff"] = r(max(abs(x - y) for x, y in zip(T2["Round 2"], T2["Round 3"])), 4)
v2["table2_round2_vs_tuned_L1"] = r(sum(abs(x - y) for x, y in zip(T2["Round 2"], T2["Downstream-tuned"])), 3)
v2["table2_round1_vs_tuned_L1"] = r(sum(abs(x - y) for x, y in zip(T2["Round 1"], T2["Downstream-tuned"])), 3)
v2["table2_convergence_criterion"] = "논문: max|a_bar - a_ref| < 1e-3. 표 2는 소수 둘째 자리라 확인 불가(가능한 최대 차이 < 0.005만 말할 수 있음)"
OUT["V2_domain_weights"] = v2

# ==================================================================== V3 표 3·4·6·7
v3 = {}
M = np.array([T4[x] for x in DOM])  # 22 x 5
names = ["Baseline", "70M->8B", "150M->8B", "280M->8B", "1B->8B"]
rec = {}
for j, nm in enumerate(names):
    col = M[:, j]
    rec[nm] = {"avg": r(col.mean(), 3), "worst": float(col.max()), "beat_base": int((col < M[:, 0]).sum()) if j else 0}
v3["table4_recomputed"] = rec
v3["table3a_paper"] = {k_: list(v) for k_, v in T3A.items()}
mism = {}
for (k_, v), nm in zip(T3A.items(), names):
    if abs(rec[nm]["avg"] - v[1]) > 0.0051 or rec[nm]["worst"] != v[0] or rec[nm]["beat_base"] != v[2]:
        mism[k_] = {"paper": v, "recomputed": rec[nm]}
v3["table3a_vs_table4_mismatch"] = mism
v3["baseline_cross_domain_sd"] = r(M[:, 0].std(ddof=1), 4)
v3["baseline_min_max"] = [float(M[:, 0].min()), float(M[:, 0].max())]
v3["doremi280_cross_domain_sd"] = r(M[:, 3].std(ddof=1), 4)
# 가중치 변화 대 로그 ppl 변화 (280M->8B)
lw = np.log(d / b)
dl = M[:, 3] - M[:, 0]
v3["delta_logppl_280_8B"] = {DOM[i]: r(dl[i], 2) for i in range(22)}
v3["corr_logweightratio_vs_deltalogppl"] = {"pearson": r(np.corrcoef(lw, dl)[0, 1], 3), "spearman": r(stats.spearmanr(lw, dl)[0], 3),
                                            "p_spearman": r(stats.spearmanr(lw, dl)[1], 3)}
v3["delta_logppl_stats"] = {"mean": r(dl.mean(), 3), "sd": r(dl.std(ddof=1), 3), "min": r(dl.min(), 2), "max": r(dl.max(), 2)}
# 가장 크게 줄어든 도메인의 가중치 배율
dn = np.argsort(ratio)[:6]
v3["biggest_downweights"] = {DOM[i]: {"weight_ratio": r(ratio[i], 3), "delta_logppl": r(dl[i], 2)} for i in dn}
# 평균 선형 회귀(로그 가중치 배율 -> 변화): 기울기와 닫힌 식 구간
sl, ic, rr, pv, se = stats.linregress(lw, dl)
v3["linreg"] = {"slope": r(sl, 4), "se": r(se, 4), "intercept": r(ic, 3), "p": r(pv, 3), "r2": r(rr ** 2, 3)}
# 표 6, 7
v3["table6"] = {}
tot = 0
for sc, rows in T6.items():
    v3["table6"][sc] = {"baseline": rows[0], "doremi": rows[1], "proxy": rows[2],
                        "avg_gain": r(rows[0][1] - rows[1][1], 3), "worst_gain": r(rows[0][0] - rows[1][0], 3)}
    tot += rows[1][2]
v3["table6_mean_domains_beating"] = tot / 4
v3["table7"] = {"baseline": (2.39, 2.32), "doremi": (2.19, 2.13), "hardest": (2.66, 2.62), "easiest": (4.27, 4.18)}
OUT["V3_perplexity_tables"] = v3

# ==================================================================== V4 표 5
v4 = {}
P = np.array([T5[t] for t in T5])  # 5 x 5
v4["avg_recomputed"] = [r(P[:, j].mean(), 3) for j in range(5)]
v4["avg_paper"] = T5_AVG
v4["avg_max_abs_err"] = r(max(abs(P[:, j].mean() - T5_AVG[j]) for j in range(5)), 4)
v4["gain_vs_baseline_pp"] = {T5_COLS[j]: r(T5_AVG[j] - T5_AVG[0], 2) for j in range(1, 5)}
v4["relative_gain_280"] = r((26.56 - 20.03) / 20.03, 3)
tasks = list(T5)
per = {}
for ti, t in enumerate(tasks):
    n = EVAL_N[t]
    row = {}
    for j in range(1, 5):
        p0, p1 = P[ti, 0] / 100, P[ti, j] / 100
        se = math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
        row[T5_COLS[j]] = {"diff_pp": r(100 * (p1 - p0), 2), "z_unpaired": r((p1 - p0) / se, 2), "se_pp": r(100 * se, 2)}
    per[t] = {"n_assumed": n, **row}
v4["per_task"] = per
v4["tasks_worse_than_baseline"] = {T5_COLS[j]: [t for ti, t in enumerate(tasks) if P[ti, j] < P[ti, 0]] for j in range(1, 5)}
avg_se = lambda j: math.sqrt(sum((P[ti, j] / 100) * (1 - P[ti, j] / 100) / EVAL_N[t] for ti, t in enumerate(tasks))) / 5
av = {}
for j in range(1, 5):
    se = math.sqrt(avg_se(0) ** 2 + avg_se(j) ** 2)
    av[T5_COLS[j]] = {"diff_pp": r(T5_AVG[j] - T5_AVG[0], 2), "se_pp_eval_only": r(100 * se, 2), "z_eval_only": r((T5_AVG[j] - T5_AVG[0]) / (100 * se), 2)}
v4["avg_diff_eval_sampling_only"] = av
# 과제별 기여: 평균 향상 6.53 중 TriviaQA, LAMBADA, SQuADv2 몫
contrib = {t: r((P[ti, 2] - P[ti, 0]) / 5, 2) for ti, t in enumerate(tasks)}
v4["contribution_to_avg_gain_280"] = contrib
v4["share_gain_from_top3"] = r(sum(sorted(contrib.values(), reverse=True)[:3]) / sum(contrib.values()), 3)
OUT["V4_downstream_table5"] = v4

# ==================================================================== V5 비용
v5 = {}
V = 256_000
cnt = {}
for nm, (L, H, hd, dm, hid) in T9.items():
    attn = 4 * dm * (H * hd) if False else (dm * H * hd * 3 + H * hd * dm)  # qkv + out
    mlp = 2 * dm * hid  # 비게이트 MLP 2행렬 (게이트면 3행렬)
    nonemb = L * (attn + mlp)
    emb = V * dm
    cnt[nm] = {"nonemb_M": r(nonemb / 1e6, 1), "emb_M": r(emb / 1e6, 1), "total_tied_M": r((nonemb + emb) / 1e6, 1),
               "total_untied_M": r((nonemb + 2 * emb) / 1e6, 1), "gated_total_tied_M": r((L * (attn + 3 * dm * hid) + emb) / 1e6, 1)}
v5["params_from_table9"] = cnt
v5["note_params"] = "비게이트 MLP, 임베딩 공유, 편향·정규화 제외로 센 값. 70M-510M은 이름과 맞고 760M(658M 추정)과 1B(1.33B 추정)는 안 맞음. 8B는 비임베딩만 8.6B"
# FLOPs/토큰: 학습 6*(비임베딩) + 6*V*d(로짓) + 주의(점수·가중합 12*L*d_attn*s/2, 인과)
s = 1024


def flops_tok(nm, conv):
    L, H, hd, dm, hid = T9[nm]
    attn_p = dm * H * hd * 4
    mlp_p = 2 * dm * hid
    nonemb = L * (attn_p + mlp_p)
    if conv == "6N_total":
        return 6 * (nonemb + V * dm)
    if conv == "6N_nonemb":
        return 6 * nonemb
    # full: + logits + attention (causal, 평균 s/2)
    return 6 * nonemb + 6 * V * dm + 12 * L * (H * hd) * (s / 2)


fr = {}
for conv in ("6N_total", "6N_nonemb", "full"):
    f280 = flops_tok("280M", conv)
    f8 = flops_tok("8B", conv)
    fr[conv] = {"two_280M_over_8B": r(2 * f280 / f8, 4), "f280": f280, "f8B": f8}
v5["flops_ratio"] = fr
# 저장소는 프록시 학습의 매 스텝마다 참조 모델 순전파를 한 번 더 한다(models.py L161-181, no_grad). 순전파 = 학습 FLOPs의 1/3
v5["flops_ratio_with_reference_forward_in_proxy_run"] = {k_: r(v["two_280M_over_8B"] * (2 + 1 / 3) / 2, 4) for k_, v in fr.items()}
v5["claim_8pct"] = "논문: 두 280M 실행 = 8B 학습 FLOPs의 8%. 표 9의 구조로 센 값은 위 세 가지 규약에서 5%-7% 구간, 8%는 규약이 적혀 있지 않아 재현 불가(큰 어긋남은 아님)"
# 2.6배 보정: 메인 75k 스텝 + 오버헤드 8% (기준선 200k 스텝 비용 대비)
for ov in (0.05, 0.07, 0.08):
    v5[f"speedup_with_overhead_{int(ov*100)}pct"] = r(200 / (75 + ov * 200), 3)
v5["speedup_raw"] = r(200 / 75, 3)
v5["speedup_raw_grid_70k_80k"] = [r(200 / 70, 2), r(200 / 80, 2)]
# 반복 DoReMi(GLaM 3라운드): 280M 실행 수 = 라운드마다 참조 1 + 프록시 1 = 6 (참조는 매 라운드 재학습)
v5["iterated_glam"] = {"runs_of_280M": 6, "overhead_vs_8B_300k_pct_at_4pct_per_run": r(6 * 4.0, 1),
                       "note": "한 번(참조+프록시) 8%이면 한 실행 4%. 3라운드 6실행은 24%이고 GLaM 8B 학습 300k 스텝 기준. 논문은 이 비용을 따로 적지 않음. 마지막 라운드 가중치는 2라운드와 같으므로 실제로 필요한 것은 2라운드(4실행, 16%)일 수 있으나 수렴은 3라운드를 돌려야 확인됨"}
v5["iterated_speedup_if_unchanged"] = "GLaM에는 속도 배수 주장이 없고 '기준선 및 하류 조정 가중치와 비슷'만 주장함"
OUT["V5_cost"] = v5

# ==================================================================== V6 부록 D
import sympy as sp

v6 = {}
n_, s_, lam_, p_, H_, D_ = sp.symbols("n s lambda p H D", positive=True)
# 한 토큰 x에 대한 오차: E[(th_hat - p)^2], th_hat = (lam + C)/(n+s), C ~ Bin(n, p)
EC, EC2 = n_ * p_, n_ * p_ * (1 - p_) + (n_ * p_) ** 2
err = (lam_ ** 2 + 2 * lam_ * EC + EC2) / (n_ + s_) ** 2 - 2 * p_ * (lam_ + EC) / (n_ + s_) + p_ ** 2
target = (n_ * p_ * (1 - p_) + (lam_ - s_ * p_) ** 2) / (n_ + s_) ** 2
v6["lemma1_per_token_identity"] = sp.simplify(err - target) == 0
# 합하면 (n H + s^2 Delta)/(n+s)^2, H = sum p(1-p), Delta = sum (p - lam/s)^2
v6["lemma1_sum_form"] = "sum_x [n p(1-p) + (lam_x - s p_x)^2]/(n+s)^2 = (nH + s^2 Delta)/(n+s)^2 (손으로 전개, 위 항등식으로 확인)"
# 식 17 도함수 및 18
f = (n_ * H_ + s_ ** 2 * D_) / (n_ + s_) ** 2
dfd = sp.simplify(sp.diff(f, n_))
paper17 = (H_ * (s_ - n_) - 2 * s_ ** 2 * D_) / (n_ + s_) ** 3
v6["eq17_matches_sympy"] = sp.simplify(dfd - paper17) == 0
# 수치 예
P3 = np.array([[1, 0, 0], [0.7, 0.2, 0.1], [1 / 3, 1 / 3, 1 / 3]])
lamv = np.ones(3) / 3
sv = 1.0
H3 = (P3 * (1 - P3)).sum(1)
D3 = ((P3 - lamv / sv) ** 2).sum(1)
v6["H"] = [r(x, 4) for x in H3]
v6["Delta"] = [r(x, 4) for x in D3]
v6["eq18_threshold_n2"] = r(sv - 2 * sv ** 2 * D3[1] / H3[1], 4)
v6["eq18_2Delta_over_H"] = r(2 * D3[1] / H3[1], 4)
err_fn = lambda n, z: (n * H3[z] + sv ** 2 * D3[z]) / (n + sv) ** 2
# 기준선(균등, n=500/3)과 비교: 도메인 3 오차가 n3 에서 어떻게 변하나
n_base = 500 / 3
v6["base_errors_at_n=500/3"] = [r(err_fn(n_base, z), 6) for z in range(3)]
# 도메인 3 의 오차가 기준선 값보다 작으려면 n3 구간
e3b = err_fn(n_base, 2)
nn = np.linspace(0, 500, 500001)
e3 = err_fn(nn, 2)
better = e3 < e3b
# 연속 구간 경계(작은 n3 쪽, 큰 n3 쪽)
idx = np.where(better)[0]
splits = np.where(np.diff(idx) > 1)[0]
segs = []
st_i = idx[0]
for sp_i in splits:
    segs.append((float(nn[st_i]), float(nn[idx[sp_i]])))
    st_i = idx[sp_i + 1]
segs.append((float(nn[st_i]), float(nn[idx[-1]])))
v6["domain3_n3_regions_with_error_below_base"] = [[r(a, 4), r(b_, 2)] for a, b_ in segs]
v6["domain3_small_n3_limit_approx"] = r(e3b / H3[2], 5)
# 극값: n3 = s 에서 최대
v6["domain3_peak_n3_and_err"] = [1.0, r(err_fn(1.0, 2), 6)]
# 정확 기댓값: n_z ~ Bin(500, w_z)  (오차 식은 n_z 에 대해 조건부 식이므로 기댓값은 n_z 분포로 평균)
def exp_err(w, z, N=500):
    ks = np.arange(0, N + 1)
    logp = gammaln(N + 1) - gammaln(ks + 1) - gammaln(N - ks + 1)
    with np.errstate(divide="ignore"):
        lw_ = np.log(w) if w > 0 else -np.inf
        l1 = np.log1p(-w) if w < 1 else -np.inf
        lp = np.where(ks == 0, 0.0 if w == 0 else 0, 0)  # placeholder
    pm = np.zeros(N + 1)
    if w == 0:
        pm[0] = 1.0
    else:
        pm = np.exp(logp + ks * np.log(w) + (N - ks) * np.log1p(-w))
    return float((pm * err_fn(ks.astype(float), z)).sum())


E = {"uniform": [exp_err(1 / 3, z) for z in range(3)]}
for w3 in (0.0, 1e-4, 1e-3 / 3, 1e-3, 1e-2, 5e-2):
    w1 = 0.39 / (0.39 + 0.61) * (1 - w3)
    w2 = 0.61 / (0.39 + 0.61) * (1 - w3)
    E[f"w=[{w1:.4f},{w2:.4f},{w3}]"] = [exp_err(w1, 0), exp_err(w2, 1), exp_err(w3, 2)]
v6["expected_param_error_exact_binomial"] = {k_: [float(f"{x:.4g}") for x in v] for k_, v in E.items()}
v6["note_binomial"] = "n_z 는 다항분포의 주변(이항)으로 평균. 표본 추출 없이 합으로 계산. 도메인 3 가중치가 0 이 아니면 기댓값 오차가 기준선보다 커질 수 있음"

# ---- 같은 부록 D 예에서 "로그 퍼플렉시티"(교차 엔트로피, 논문이 평가에 쓰는 양)의 정확한 기댓값
# 도메인 z 에서 n 개 토큰의 개수 (c1,c2,c3) ~ 다항분포(n, p_z), n ~ Bin(500, w_z). 합으로 정확히 계산한다(표본 추출 없음).
from scipy.special import xlogy


def ce_given_n(n, z):
    """E[ -sum_x p_x log theta_hat_x ] 를 n 고정, (c1,c2,c3) 다항분포 평균으로 정확히 계산."""
    p = P3[z]
    if n == 0:
        th = lamv / sv
        return float(-(p * np.log(th)).sum())
    c1 = np.arange(n + 1)[:, None]
    c2 = np.arange(n + 1)[None, :]
    c3 = n - c1 - c2
    ok = c3 >= 0
    c3 = np.where(ok, c3, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lpm = gammaln(n + 1) - gammaln(c1 + 1) - gammaln(c2 + 1) - gammaln(c3 + 1) + xlogy(c1, p[0]) + xlogy(c2, p[1]) + xlogy(c3, p[2])
    pm = np.where(ok, np.exp(lpm), 0.0)
    th = [(lamv[0] + c1) / (n + sv), (lamv[1] + c2) / (n + sv), (lamv[2] + c3) / (n + sv)]
    ce = -(p[0] * np.log(th[0]) + p[1] * np.log(th[1]) + p[2] * np.log(th[2]))
    return float((pm * ce).sum())


def exp_ce(w, z, N=500):
    ks = np.arange(0, N + 1)
    if w == 0:
        pm = np.zeros(N + 1)
        pm[0] = 1.0
    else:
        pm = np.exp(gammaln(N + 1) - gammaln(ks + 1) - gammaln(N - ks + 1) + ks * np.log(w) + (N - ks) * np.log1p(-w))
    tot = 0.0
    for n in ks[pm > 1e-14]:
        tot += pm[n] * ce_given_n(int(n), z)
    return tot


ENT = [float(-(row[row > 0] * np.log(row[row > 0])).sum()) for row in P3]
CE = {"entropy": [r(x, 5) for x in ENT]}
for nm, ws_ in (("uniform", (1 / 3, 1 / 3, 1 / 3)),
                ("w3=0", (0.39, 0.61, 0.0)),
                ("w3=1e-4", (0.39 * (1 - 1e-4), 0.61 * (1 - 1e-4), 1e-4)),
                ("w3=c/k=3.3e-4", (0.39 * (1 - 1e-3 / 3), 0.61 * (1 - 1e-3 / 3), 1e-3 / 3)),
                ("w3=1e-3", (0.39 * (1 - 1e-3), 0.61 * (1 - 1e-3), 1e-3)),
                ("w3=1e-2", (0.39 * 0.99, 0.61 * 0.99, 1e-2))):
    ce = [exp_ce(ws_[z], z) for z in range(3)]
    CE[nm] = {"cross_entropy": [r(x, 5) for x in ce], "excess_over_entropy": [r(ce[z] - ENT[z], 5) for z in range(3)]}
v6["expected_log_ppl_exact"] = CE

lo, hi = 0.0, 1e-4
tgt = exp_ce(1 / 3, 2) - ENT[2]
for _ in range(40):
    mid = (lo + hi) / 2
    if exp_ce(mid, 2) - ENT[2] < tgt:
        lo = mid
    else:
        hi = mid
v6["domain3_w3_threshold_log_ppl"] = float(f"{lo:.4g}")
v6["domain3_w3_threshold_expected_n3"] = r(500 * lo, 4)
v6["note_log_ppl"] = "교차 엔트로피 = 논문이 평가에 쓰는 로그 퍼플렉시티(진짜 분포 기준 닫힌 식). 기댓값은 이항·다항 분포 위의 정확한 합"
OUT["V6_appendixD"] = v6

# ==================================================================== V7 그림에서 읽은 값
v7 = {}
fr_ = json.load(open(ROOT / "analysis/fig_reads.json"))


def speed(base_final, curve, steps):
    first = next((s_ for s_, v in zip(steps, curve) if v >= base_final), None)
    sust = None
    for i in range(len(curve)):
        if all(v >= base_final for v in curve[i:]):
            sust = steps[i]
            break
    return first, sust


a3 = fr_["fig3a"]
st = a3["steps"]
first, sust = speed(a3["baseline"][-1], a3["doremi"], st)
# 선형 보간 교차점
dm_, st_ = a3["doremi"], np.array(st)
cross = None
for i in range(1, 20):
    if dm_[i - 1] < a3["baseline"][-1] <= dm_[i]:
        cross = st[i - 1] + (a3["baseline"][-1] - dm_[i - 1]) / (dm_[i] - dm_[i - 1]) * (st[i] - st[i - 1])
        break
v7["fig3a"] = {"baseline_final": a3["baseline"][-1], "doremi_final": a3["doremi"][-1],
               "first_step_doremi_ge_baseline_final": first, "sustained_from": sust, "linear_interp_cross": r(cross, 0),
               "speedup_first_grid": r(200000 / first, 2), "speedup_interp": r(200000 / cross, 2),
               "baseline_max_over_run": max(a3["baseline"]), "baseline_final_is_max": a3["baseline"][-1] == max(a3["baseline"]),
               "baseline_nonmonotone_drops": [(st[i], a3["baseline"][i]) for i in range(1, 20) if a3["baseline"][i] < a3["baseline"][i - 1]]}
sp5 = {}
gaps = []
speeds = []
for sc in ("280M", "510M", "760M", "1B"):
    o = fr_["fig5_" + sc]
    bf = o["baseline"][-1]
    first, sust = speed(bf, o["doremi"], o["steps"])
    gap = o["doremi"][-1] - bf
    gaps.append(gap)
    speeds.append((200000 / first, 200000 / sust))
    sp5[sc] = {"baseline_final": bf, "doremi_final": o["doremi"][-1], "gap_pp": r(gap, 2), "first_step_ge": first, "sustained_from": sust,
               "speedup_first": r(200000 / first, 2), "speedup_sustained": r(200000 / sust, 2), "baseline_points_found": o["n_points"]["baseline"]}
v7["fig5"] = sp5
v7["fig5_mean_gap_pp"] = r(np.mean(gaps), 2)
v7["fig5_mean_speedup_first"] = r(np.mean([x[0] for x in speeds]), 2)
v7["fig5_mean_speedup_sustained"] = r(np.mean([x[1] for x in speeds]), 2)
v7["fig5_text_claims"] = {"본문": "평균 약 2%p, 기준선 정확도에 4배 빠르게", "캡션": "대부분의 규모에서 200k 스텝의 정확도 차이 약 3%p(510M 제외)"}
OUT["V7_figure_reads"] = v7

(ROOT / "analysis/doremi_checks_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
print(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
