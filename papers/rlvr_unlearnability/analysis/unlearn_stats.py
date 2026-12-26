"""arXiv:2605.16787 재계산. 모델 실행 없음. 공개 파일 repo/example_data/prompt_reward_stats.csv(Qwen2.5-0.5B, MATH 1-4, 기본 GRPO 1회 실행)와
논문 표 1·그림 6 값만 쓴다. 실행: python3 -I analysis/unlearn_stats.py  -> analysis/unlearn_results.json
"""
import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "repo" / "example_data" / "prompt_reward_stats.csv"
OUT = HERE / "unlearn_results.json"
R = {}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]

# ---- 1. 표 1 재계산: 세 집합은 정의상 서로소이므로 나머지는 "실행 간 분류가 엇갈린" 예제
T1 = {"Qwen2.5-0.5B": (30.2, 25.6, 23.5), "Llama-3.2-3B-Instruct": (21.9, 31.6, 37.7), "Qwen2.5-3B": (16.7, 14.2, 47.2)}
R["table1"] = {}
for m, (u, l, n) in T1.items():
    R["table1"][m] = {"sum": round(u + l + n, 1), "mixed_residual": round(100 - u - l - n, 1),
                      "u_share_of_labeled": round(u / (u + l), 3), "u_share_of_positive_seen": round(u / (u + l), 3),
                      "u_over_all_hard": u}

# ---- 2. 학습 보상 파일
rows = list(csv.DictReader(open(CSV)))
vis = defaultdict(list)          # prompt -> [(step, k_correct)]
for r in rows:
    vis[int(r["prompt_id"])].append((int(r["step"]), round(float(r["mean_reward"]) * int(r["n"]))))
for v in vis.values(): v.sort()
R["file"] = {"rows": len(rows), "prompts": len(vis), "steps": max(int(r["step"]) for r in rows),
             "visits_per_prompt_median": int(np.median([len(v) for v in vis.values()]))}
nvis = {p: len(v) for p, v in vis.items()}
no_reward = {p for p, v in vis.items() if max(k for _, k in v) == 0}
R["no_reward_exact_def"] = {"n": len(no_reward), "frac": len(no_reward) / len(vis)}

def pooled(v, a, b):
    seg = v[a:b]; return sum(k for _, k in seg), 8 * len(seg)

E, M, L = 4, 8, 8   # 초기: 첫 4방문(32 rollout), 분류용 후반: 뒤에서 16-9번째... 측정용: 마지막 8방문(64)
res = {}
cls = {}
for p, v in vis.items():
    if p in no_reward: continue
    k0, n0 = pooled(v, 0, E)
    kc, nc = pooled(v, len(v) - 2 * L, len(v) - L)   # 분류 구간(후반 앞쪽)
    km, nm = pooled(v, len(v) - L, len(v))           # 측정 구간(마지막)
    cls[p] = (k0 / n0, kc / nc, km / nm, k0, n0)
hard = {p: c for p, c in cls.items() if c[0] <= 0.1}
R["split"] = {"early_visits": E, "classify_block_visits": L, "measure_block_visits": L, "tau": 0.1,
              "n_positive_seen": len(cls), "n_hard_early": len(hard)}
# 분류 구간 기준 군
U = [p for p, c in hard.items() if c[1] <= 0.1]
Lr = [p for p, c in hard.items() if c[1] > 0.1]
def summ(ps, name):
    e = np.array([hard[p][0] for p in ps]); c = np.array([hard[p][1] for p in ps]); m = np.array([hard[p][2] for p in ps])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ps), (2000, len(ps)))
    bm = m[idx].mean(1); be = e[idx].mean(1)
    return {"n": len(ps), "early_rate": float(e.mean()), "classify_rate": float(c.mean()), "heldout_last_rate": float(m.mean()),
            "heldout_ci95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
            "early_ci95": [float(np.quantile(be, .025)), float(np.quantile(be, .975))],
            "frac_heldout_gt_tau": float((m > 0.1).mean())}
R["groups_split"] = {"unlearned_by_classify_block": summ(U, "u"), "learned_by_classify_block": summ(Lr, "l")}
R["split"]["frac_unlearned_among_hard_positive"] = len(U) / len(hard)
R["split"]["share_of_hard_all_incl_no_reward"] = {"unlearned": len(U) / (len(hard) + len(no_reward)),
    "learned": len(Lr) / (len(hard) + len(no_reward)), "no_reward": len(no_reward) / (len(hard) + len(no_reward))}
# 초기 수준 비교: 두 군의 초기 방문 k/n
ku = sum(hard[p][3] for p in U); nu = sum(hard[p][4] for p in U)
kl = sum(hard[p][3] for p in Lr); nl = sum(hard[p][4] for p in Lr)
R["early_pooled"] = {"unlearned": [ku, nu, ku / nu, wilson(ku, nu)], "learned": [kl, nl, kl / nl, wilson(kl, nl)]}
eu = np.array([hard[p][0] for p in U]); el = np.array([hard[p][0] for p in Lr])
R["early_mannwhitney"] = {"U": float(stats.mannwhitneyu(eu, el).statistic), "p": float(stats.mannwhitneyu(eu, el).pvalue),
    "median_unlearned": float(np.median(eu)), "median_learned": float(np.median(el)), "frac_zero_early_unlearned": float((eu == 0).mean()),
    "frac_zero_early_learned": float((el == 0).mean())}
# 반대 방향 점검: 초기 구간에서 양성이 1회 이상 있었던 예제만
for name, ps in [("U", U), ("L", Lr)]:
    pass
# 초기 비율 층화: 초기 k=0 / k>=1
strat = {}
for lo, hi, nm in [(0, 0, "k0"), (1, 2, "k1-2"), (3, 3, "k3")]:
    ps = [p for p, c in hard.items() if lo <= c[3] <= hi]
    uu = [p for p in ps if p in set(U)]
    strat[nm] = {"n": len(ps), "frac_unlearned": len(uu) / len(ps) if ps else None}
R["strat_by_early_k"] = strat

# ---- 3. 학습 곡선 군 평균(분류 구간 분리): 방문 인덱스별 풀 평균
def curve(ps, T=40):
    out = []
    for t in range(0, T, 4):
        k = n = 0
        for p in ps:
            kk, nn = pooled(vis[p], t, t + 4) if t + 4 <= len(vis[p]) else (0, 0)
            k += kk; n += nn
        out.append(k / n if n else None)
    return out
R["curve_by_visit_block4"] = {"unlearned": curve(U), "learned": curve(Lr)}

# ---- 4. 영보상 제외 이전의 "양성 한 번 본 횟수" 분포
posvis = lambda ps: [sum(1 for _, k in vis[p] if k > 0) for p in ps]
R["positive_visits"] = {"unlearned_median": float(np.median(posvis(U))), "learned_median": float(np.median(posvis(Lr))),
                         "total_correct_rollouts_unlearned_median": float(np.median([sum(k for _, k in vis[p]) for p in U])),
                         "total_correct_rollouts_unlearned_p10": float(np.quantile([sum(k for _, k in vis[p]) for p in U], .1))}

# ---- 5. 그래디언트 유사도: 정답 rollout 수 n 의존 (코드 상한 20)
# 신호+직교 잡음 모델: E[cos] = c * sqrt(n/(n+n0)) * sqrt(n'/(n'+n0)); 쌍 (n,n')
def cosmodel(n, n2, n0, c=1.0): return c * math.sqrt(n / (n + n0)) * math.sqrt(n2 / (n2 + n0))
# 쉬운 예제-쉬운 예제 0.75 (n=20, 20, c=1 가정) -> n0
n0 = 20 * (1 / 0.75 - 1)
R["grad_noise"] = {"fig6": {"uu": 0.46, "ul": 0.54, "ue": 0.57, "ll": 0.67, "le": 0.70, "ee": 0.75},
                   "n0_if_c1_from_ee": n0,
                   "n_eff_for_uu_046_if_c1": n0 * 0.46 / 0.54,
                   "pred_uu_if_n20": cosmodel(20, 20, n0), "pred_uu_if_n10": cosmodel(10, 10, n0), "pred_uu_if_n5": cosmodel(5, 5, n0),
                   "pred_uu_if_n2": cosmodel(2, 2, n0), "pred_ue_n5_vs_20": cosmodel(5, 20, n0), "pred_ue_n2_vs_20": cosmodel(2, 20, n0)}
# 1000 rollout 중 정답 수 ~ Binomial(1000, p0) 에서 min(20, .) 의 기대값: p0 를 "초기 구간 비율" 분포로
pu = np.array([max(hard[p][0], 0.0) for p in U])
# 초기 비율 추정이 거칠어(32 rollout) 베이지안 축소: Beta(0.5,0.5)+k
a = np.array([hard[p][3] for p in U]) + 0.5; b = np.array([hard[p][4] - hard[p][3] for p in U]) + 0.5
pm = a / (a + b)
exp_n = [min(20, 1000 * x) for x in pm]
R["grad_noise"]["unlearned_posterior_mean_p0"] = {"median": float(np.median(pm)), "p10": float(np.quantile(pm, .1)), "p90": float(np.quantile(pm, .9))}
R["grad_noise"]["unlearned_expected_n_correct_capped20"] = {"median": float(np.median(exp_n)), "frac_below_20": float(np.mean([x < 19.99 for x in exp_n])),
                                                             "frac_below_10": float(np.mean([x < 10 for x in exp_n]))}
# ---- 6. Fig.6 효과 크기 (평균, 표준편차만 공개; 쌍 수는 100*99/2 등으로 근사)
def d(m1, s1, m2, s2): return (m2 - m1) / math.sqrt((s1 * s1 + s2 * s2) / 2)
R["fig6_effect"] = {"uu_vs_ee_d": d(.46, .2, .75, .1), "uu_vs_ue": d(.46, .2, .57, .2), "ll_vs_ee": d(.67, .1, .75, .1)}
# ---- 7. 이항 점검: 초기 학습 정체 가설 하의 기대
# p0=0.02 정책이 전혀 안 변하면 방문당 양성 한 번 이상 확률, 38방문 합산
for p0 in (0.005, 0.01, 0.02, 0.05):
    R.setdefault("static_policy_null", {})[str(p0)] = {"P_no_pos_in_8": (1 - p0) ** 8, "P_no_pos_in_300": (1 - p0) ** 300,
        "P_final_eval_lt_0.1_N32": float(stats.binom.cdf(3, 32, p0)), "P_dynamic_sampling_keeps_visit": 1 - (1 - p0) ** 8}
json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))

# ---- 8. 증강 데이터의 답 유형(원 질문의 답이 아니라 증강 문제의 답이라는 한계가 있는 대리 지표)
import re as _re
def ans_type(a):
    a = str(a).strip()
    if _re.fullmatch(r"-?\d+", a):
        v = abs(int(a)); return "int_small" if v <= 9 else ("int_mid" if v <= 999 else "int_big")
    return "other"
AUG = HERE.parent / "repo" / "example_data"
A = {}
for tag, fn in [("qwen0.5b_unlearnable", "all_augmented_data_qwen_0.5b_math_level1to4_unlearnable_filtered.json"),
                ("qwen0.5b_learnable", "all_augmented_data_qwen_0.5b_math_level1to4_learnable_filtered.json"),
                ("llama3b_unlearnable", "all_augmented_data_llama_3b_it_math_level3to5_unlearnable_filtered.json"),
                ("llama3b_learnable", "all_augmented_data_llama_3b_it_math_level3to5_learnable_filtered.json")]:
    d = json.load(open(AUG / fn))
    groups = defaultdict(list)
    for x in d: groups[str(x["id"]).rsplit("_", 1)[0]].append(ans_type(x["answer"]))
    keys = list(groups)
    # 질문(군집) 단위 비율: 질문마다 유형 비율의 평균
    def frac(t): return np.array([np.mean([a == t for a in groups[k]]) for k in keys])
    rng = np.random.default_rng(0)
    res_t = {}
    for t in ["int_small", "int_mid", "int_big", "other"]:
        f = frac(t); b = f[rng.integers(0, len(f), (2000, len(f)))].mean(1)
        res_t[t] = [float(f.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
    A[tag] = {"origin_questions": len(keys), "items": len(d), **res_t}
R["augmented_answer_types"] = A
json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(A, indent=1))
