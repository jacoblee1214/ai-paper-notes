"""Examining Reasoning LLMs-as-Judges in Non-Verifiable LLM Post-Training (arXiv:2603.12246) 인쇄값 재계산.

입력은 모두 논문 PDF에서 옮긴 값이다(표 1-9, 그림 2의 막대 값, 본문 수치). 그림 3-17의 곡선은 수치 표가 없어 눈으로 읽은 값이고 오차는 약 0.3점이다.
모델 호출, 학습, 몬테카를로 시뮬레이션은 하지 않는다. 부트스트랩은 판정자 13개를 다시 뽑는 소규모 계산이다.

실행: 논문 폴더에서  python3 -I analysis/recompute.py   -> analysis/recompute_results.json
"""
import json
import math
import os
import re
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_TXT = os.path.join(HERE, "..", "paper", "paper.txt")
OUT = os.path.join(HERE, "recompute_results.json")
RES = {}


def holm(ps):
    """Holm 단계적 보정. 입력 순서대로 보정 p를 돌려준다."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- 1. 정적 평가: Krippendorff alpha (그림 2, 표 2-5)
N_STATIC = 738  # §2.1 평가 집합
STATIC = {  # 그림 2 (alpha x 100)
    "1.7B": {"base_NR": 8.08, "base_R": 1.35, "ft_NR": 83.47, "ft_R": 85.49},
    "4B": {"base_NR": 43.99, "base_R": 53.13, "ft_NR": 87.00, "ft_R": 85.94},
    "8B": {"base_NR": 46.29, "base_R": 53.65, "ft_NR": 87.83, "ft_R": 88.73},
    "14B": {"base_NR": 41.73, "base_R": 53.94, "ft_NR": 87.82, "ft_R": None},
}


def alpha_ci(a, n=N_STATIC):
    """alpha를 상관계수로 근사한 Fisher z 구간(근사, 판정자-gold 짝 자료가 없어 문항 부트스트랩은 못 함)."""
    r = a / 100.0
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return [round(100 * math.tanh(z - 1.96 * se), 2), round(100 * math.tanh(z + 1.96 * se), 2)]


def diff_z(a1, a2, n=N_STATIC, rho_err=0.0):
    """두 판정자의 gold 대비 alpha 차이의 z. rho_err는 두 판정자 추정치의 상관(짝 정보 없어 가정값)."""
    s1 = (1 - (a1 / 100) ** 2) / math.sqrt(n)
    s2 = (1 - (a2 / 100) ** 2) / math.sqrt(n)
    var = s1**2 + s2**2 - 2 * rho_err * s1 * s2
    se = math.sqrt(var)
    d = (a1 - a2) / 100
    z = d / se
    return {"diff": round(100 * d, 2), "se": round(100 * se, 2), "z": round(z, 2), "p_two": round(2 * (1 - stats.norm.cdf(abs(z))), 3)}


RES["static"] = {
    "n": N_STATIC,
    "alpha_ci_approx": {f"{s}_{k}": [v, alpha_ci(v)] for s, d in STATIC.items() for k, v in d.items() if v is not None and k.startswith("ft")},
    "NR_vs_R_finetuned_diff": {
        s: {"NR": d["ft_NR"], "R": d["ft_R"], "rho0": diff_z(d["ft_R"], d["ft_NR"], rho_err=0.0), "rho0.8": diff_z(d["ft_R"], d["ft_NR"], rho_err=0.8)}
        for s, d in STATIC.items()
        if d["ft_R"] is not None
    },
    "base_reasoning_minus_base_NR": {s: round(d["base_R"] - d["base_NR"], 2) for s, d in STATIC.items()},
    "ft_minus_base_NR": {s: round(d["ft_NR"] - d["base_NR"], 2) for s, d in STATIC.items()},
}
# 표 대조: 그림 2의 8B 추론 판정자(88.73)와 표 2·4의 89.34가 같은 모델인데 다르다
RES["table_checks"] = {
    "fig2_8B_ft_R": 88.73,
    "table2_8B_distill_RL": 89.34,
    "table4_high": 89.34,
    "table2_RL_only_8B": 85.99,
    "table4_medium": 85.99,
    "table2_4B_distill_RL": 85.94,
    "fig2_4B_ft_R": 85.94,
    "note": "그림 2의 8B 추론형 88.73과 표 2·4의 89.34가 다름(0.61). 표 4 Medium 85.99가 표 2 RL-only 8B 85.99와 같은 값(우연일 수 있음).",
    "steps_text_vs_figures": "§2.2는 최대 1200 steps라 했으나 그림 5·6·10·16은 1500 steps까지",
}

# ---------------------------------------------------------------- 2. 정적 순위 대 동적 결과 (판정자 13개)
# outcome: 0 = gold 점수가 시작점 아래로 붕괴하거나 개선 없음, 1 = 제한적·혼재, 2 = 세 정책 모두 gold 점수가 뚜렷이 상승
# 근거는 각 행의 src. 곡선 판독은 그림 번호.
JUDGES = [
    # name, alpha, outcome, src
    ("NR 1.7B ft", 83.47, 0, "§B.1, 그림 12b: 심한 보상 해킹"),
    ("R 1.7B ft", 85.49, 0, "§B.1, 그림 12b: 덜 심하지만 붕괴"),
    ("NR 4B ft", 87.00, 0, "그림 4"),
    ("NR 8B ft", 87.83, 0, "그림 4"),
    ("NR 14B ft", 87.82, 0, "그림 4 (붕괴가 늦음)"),
    ("R 4B distill+RL", 85.94, 2, "그림 6"),
    ("R 8B distill+RL", 88.73, 2, "그림 6 (표 2·4는 89.34)"),
    ("R 4B RL-only", 85.10, 0, "그림 8: 4곡선 중 2개는 정체, 나머지 붕괴"),
    ("R 8B RL-only", 85.99, 0, "그림 8: 붕괴 2, 정체 1(Llama)"),
    ("NR 14B + rubrics", 89.72, 0, "그림 9, 표 3"),
    ("R 8B low effort", 79.88, 0, "그림 10, 표 4"),
    ("R 8B medium effort", 85.99, 1, "그림 10, 표 4"),
    ("Qwen3-4B (미조정) reasoning", 53.13, 1, "§B.8, 그림 17: 제한적 개선, 그림 2의 base_R 4B"),
]
names = [j[0] for j in JUDGES]
alpha = np.array([j[1] for j in JUDGES])
outc = np.array([j[2] for j in JUDGES], dtype=float)


def corr_stats(a, o):
    rho, p_rho = stats.spearmanr(a, o)
    tau, p_tau = stats.kendalltau(a, o)
    return float(rho), float(p_rho), float(tau), float(p_tau)


rho, p_rho, tau, p_tau = corr_stats(alpha, outc)
rng = np.random.default_rng(20261208)
B = 5000
rhos, taus = [], []
n = len(alpha)
for _ in range(B):
    idx = rng.integers(0, n, n)
    if len(set(outc[idx])) < 2 or len(set(alpha[idx])) < 2:
        continue
    r_, _, t_, _ = corr_stats(alpha[idx], outc[idx])
    if not (math.isnan(r_) or math.isnan(t_)):
        rhos.append(r_)
        taus.append(t_)
# 쌍 일치도: 결과가 다른 쌍에서 alpha가 더 높은 쪽이 결과도 더 좋은 비율
conc = disc = tie = 0
discordant_pairs = []
for i, j in combinations(range(n), 2):
    if outc[i] == outc[j]:
        continue
    hi, lo = (i, j) if outc[i] > outc[j] else (j, i)
    if alpha[hi] > alpha[lo]:
        conc += 1
    elif alpha[hi] < alpha[lo]:
        disc += 1
        discordant_pairs.append([names[hi], names[lo], round(float(alpha[hi] - alpha[lo]), 2)])
    else:
        tie += 1
# 민감도 1: 8B 추론형을 89.34로, 1.7B 추론형을 outcome 1로
alpha2 = alpha.copy()
alpha2[names.index("R 8B distill+RL")] = 89.34
outc2 = outc.copy()
outc2[names.index("R 1.7B ft")] = 1
sens1 = corr_stats(alpha2, outc2)
# 민감도 2: 미조정 판정자 제거
keep = [i for i, nm in enumerate(names) if not nm.startswith("Qwen3-4B (미조정)")]
sens2 = corr_stats(alpha[keep], outc[keep])
# 민감도 3: 조정된(alpha>=79) 판정자만, 이분 결과(2 대 나머지)
sens3 = corr_stats(alpha[keep], (outc[keep] == 2).astype(float))
# 통과 판정자(outcome 2)와 가장 가까운 실패 판정자의 alpha 차이
succ = [(nm, a) for nm, a, o in zip(names, alpha, outc) if o == 2]
fails = [(nm, a) for nm, a, o in zip(names, alpha, outc) if o == 0]
fail_above_min_success = [nm for nm, a in fails if a >= min(s[1] for s in succ)]
RES["static_vs_dynamic"] = {
    "n_judges": n,
    "judges": [{"name": nm, "alpha": float(a), "outcome": int(o), "src": j[3]} for nm, a, o, j in zip(names, alpha, outc, JUDGES)],
    "spearman": {"rho": round(rho, 3), "p": round(p_rho, 3), "boot95": [round(float(np.percentile(rhos, 2.5)), 3), round(float(np.percentile(rhos, 97.5)), 3)]},
    "kendall": {"tau_b": round(tau, 3), "p": round(p_tau, 3), "boot95": [round(float(np.percentile(taus, 2.5)), 3), round(float(np.percentile(taus, 97.5)), 3)]},
    "pairs_with_different_outcome": {"concordant": conc, "discordant": disc, "alpha_tie": tie},
    "discordant_pairs_examples": sorted(discordant_pairs, key=lambda x: -x[2])[:8],
    "sens_use_89.34_and_1.7B_R_as_1": {"rho": round(sens1[0], 3), "p": round(sens1[1], 3), "tau": round(sens1[2], 3)},
    "sens_drop_untuned": {"rho": round(sens2[0], 3), "p": round(sens2[1], 3), "tau": round(sens2[2], 3)},
    "sens_binary_success_drop_untuned": {"rho": round(sens3[0], 3), "p": round(sens3[1], 3)},
    "failing_judges_with_alpha_at_least_min_success": fail_above_min_success,
    "min_success_alpha": min(s[1] for s in succ),
    "max_fail_alpha": max(a for _, a in fails),
    "note": "판정자는 같은 gold·같은 훈련 자료를 공유해 독립이 아니다. 결과 등급은 그림·본문 판독이다.",
}

# ---------------------------------------------------------------- 3. 곡선 단위 복제(기본 정책 3개)와 Fisher 검정
# 성공 = 마지막 gold 점수가 7.5 이상(그림 판독, 시작 5.2-6.4). 그림 4, 6, 8, 9, 10
CURVES = {
    # 그림 6 (최종 gold 점수): 4B/8B 추론 판정자 x 3 정책
    "R_distill_4B": {"Llama": 7.85, "Qwen2.5": 8.75, "Qwen3": 8.17},
    "R_distill_8B": {"Llama": 8.28, "Qwen2.5": 7.79, "Qwen3": 8.80},
    # 그림 4: 비추론 4/8/14B
    "NR_4B": {"Llama": 0.3, "Qwen2.5": 0.25, "Qwen3": 0.3},
    "NR_8B": {"Llama": 1.4, "Qwen2.5": 4.6, "Qwen3": 0.9},
    "NR_14B": {"Llama": 1.2, "Qwen2.5": 0.3, "Qwen3": 0.8},
    # 그림 8: RL-only. 4B+Llama(6.3)와 8B+Llama(5.4)는 붕괴가 아니라 시작점 부근에 정체, 나머지 4곡선은 0.8-1.3으로 붕괴
    "RLonly_4B": {"Llama": 6.3, "Qwen2.5": 0.9, "Qwen3": 1.3},
    "RLonly_8B": {"Llama": 5.4, "Qwen2.5": 0.8, "Qwen3": 1.0},
    # 그림 9: 루브릭 비추론 14B
    "NR14B_rubric": {"Llama": 1.0, "Qwen2.5": 2.4, "Qwen3": 1.8},
    # 그림 10: 8B 추론 low/medium effort
    "R8B_low": {"Llama": 1.3, "Qwen2.5": 3.7, "Qwen3": 6.6},
    "R8B_medium": {"Llama": 6.2, "Qwen2.5": 8.2, "Qwen3": 7.4},
}
THRESH = 7.5


def succ_count(keys):
    k = n_ = 0
    for key in keys:
        for v in CURVES[key].values():
            n_ += 1
            k += v >= THRESH
    return k, n_


def fisher_one_sided(k1, n1, k0, n0):
    # H1: 집단1의 성공률이 더 높다
    return float(stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]], alternative="greater")[1])


comps = {
    "T1 추론(distill+RL 4B,8B) 대 비추론(4/8/14B)": (["R_distill_4B", "R_distill_8B"], ["NR_4B", "NR_8B", "NR_14B"]),
    "T2 distill+RL 대 RL-only (4B,8B)": (["R_distill_4B", "R_distill_8B"], ["RLonly_4B", "RLonly_8B"]),
    "T3 루브릭 비추론 14B 대 비추론 14B(루브릭 없음)": (["NR14B_rubric"], ["NR_14B"]),
    "T4a high effort(8B) 대 low effort(8B)": (["R_distill_8B"], ["R8B_low"]),
    "T4b high effort(8B) 대 medium effort(8B)": (["R_distill_8B"], ["R8B_medium"]),
}
rows = []
for name, (g1, g0) in comps.items():
    k1, n1 = succ_count(g1)
    k0, n0 = succ_count(g0)
    p = fisher_one_sided(k1, n1, k0, n0)
    rows.append({"comparison": name, "succ_1": f"{k1}/{n1}", "succ_0": f"{k0}/{n0}", "p_curve_level": p})
adj = holm([r["p_curve_level"] for r in rows])
for r, a in zip(rows, adj):
    r["p_holm"] = round(a, 4)
    r["p_curve_level"] = round(r["p_curve_level"], 5)
# 판정자 단위(조작 단위): 추론 대 비추론 판정자(1.7B 포함)
judge_level = {
    "R judges (1.7B,4B,8B) 성공 2/3 대 NR judges (1.7B,4B,8B,14B) 0/4 p": round(float(stats.fisher_exact([[2, 1], [0, 4]], alternative="greater")[1]), 3),
    "R (4B,8B) 2/2 대 NR (4B,8B,14B) 0/3 p": round(float(stats.fisher_exact([[2, 0], [0, 3]], alternative="greater")[1]), 3),
    "2대3 설계의 최소 가능 p": round(1 / math.comb(5, 2), 3),
}
RES["curve_replication"] = {"threshold_final_gold_score": THRESH, "curves": CURVES, "tests": rows, "judge_level": judge_level,
                            "note": "곡선은 같은 판정자를 공유하는 정책 3개이므로 독립이 아니다. 곡선 단위 p는 '기본 정책에 걸친 일관성'일 뿐이다. 시드 반복은 없다."}

# 곡선 최종 점수의 군집 간 차이(정책 간 변동을 시드 잡음의 상한으로 읽음)
Rv = [v for k in ("R_distill_4B", "R_distill_8B") for v in CURVES[k].values()]
Nv = [v for k in ("NR_4B", "NR_8B", "NR_14B") for v in CURVES[k].values()]
RES["curve_replication"]["final_scores"] = {
    "R_mean": round(float(np.mean(Rv)), 2), "R_sd": round(float(np.std(Rv, ddof=1)), 2),
    "NR_mean": round(float(np.mean(Nv)), 2), "NR_sd": round(float(np.std(Nv, ddof=1)), 2),
    "gap": round(float(np.mean(Rv) - np.mean(Nv)), 2),
    "gap_in_pooled_sd": round(float((np.mean(Rv) - np.mean(Nv)) / math.sqrt((np.var(Rv, ddof=1) + np.var(Nv, ddof=1)) / 2)), 2),
    "R_min": min(Rv), "NR_max": max(Nv),
    "min_R_minus_max_NR": round(min(Rv) - max(Nv), 2),
}
# 최종 체크포인트에서 감소하는가(그림 6 판독, 마지막 두 점)
last_two = {"4B+Llama": (8.25, 7.85), "4B+Qwen2.5": (8.80, 8.75), "4B+Qwen3": (8.40, 8.17), "8B+Llama": (8.55, 8.28), "8B+Qwen2.5": (7.72, 7.79), "8B+Qwen3": (8.93, 8.80)}
RES["fig6_last_step_index"] = {"4B+Llama": 1100, "4B+Qwen2.5": 1100, "4B+Qwen3": 1300, "8B+Llama": 1500, "8B+Qwen2.5": 1500, "8B+Qwen3": 1400}
RES["fig6_last_step_change"] = {k: round(b - a, 2) for k, (a, b) in last_two.items()}
RES["fig6_declines_ge_0.25_at_last_point"] = sum(1 for k, (a, b) in last_two.items() if a - b >= 0.25)
RES["fig6_reading_error_note"] = "그림 판독 오차 약 0.3점이라 0.25 미만의 변화는 구분하지 않는다."

# ---------------------------------------------------------------- 4. 계산량과 학습 규모
train_prompts = 117_000
batch = 1024
steps = 1200
RES["scale"] = {
    "policy_epochs_over_prompts_at_1200_steps": round(steps * batch / train_prompts, 2),
    "policy_epochs_at_700_1000_steps": [round(700 * batch / train_prompts, 1), round(1000 * batch / train_prompts, 1)],
    "gpus_per_policy_run": 64,
    "hours_per_1200_steps": 120,
    "a100_hours_per_policy_run_upper": 64 * 120,
    "policy_runs_counted": {"NR_4_8_14B": 9, "1.7B_NR_and_R": 6, "R_4_8B": 6, "RL_only": 6, "rubric": 3, "effort_low_medium": 6, "KL_sweep": 4, "untuned_Qwen3_4B_judge": 3, "pairwise": 2},
}
RES["scale"]["policy_runs_total"] = sum(RES["scale"]["policy_runs_counted"].values())
RES["scale"]["a100_hours_total_upper"] = RES["scale"]["policy_runs_total"] * RES["scale"]["a100_hours_per_policy_run_upper"]
RES["scale"]["judge_sft_a100_hours_per_judge_upper"] = 8 * 10 * 3
RES["scale"]["judge_grpo_a100_hours_per_judge_range"] = [32 * 20, 32 * 40]
RES["scale"]["note"] = "상한 추정: 모든 실행이 64 GPU로 120시간이라고 가정. 곡선 길이는 600-1500 steps라 실제는 이보다 작을 수 있고 쌍별 판정자는 약 6배 느리다고 본문(부록 A.2)이 말한다."

# ---------------------------------------------------------------- 5. Arena-Hard-V2 표 6-9 파싱
txt = open(PAPER_TXT, encoding="utf-8").read().split("\n")
row_re = re.compile(r"^\s*(\d+)\s+(.+?)\s{2,}([0-9.]+)\s+\((-?[0-9.]+) / \+([0-9.]+)\)\s*$")
tables = {}
cur = None
for line in txt:
    m = re.search(r"Table ([6-9]): Full benchmark", line)
    if m:
        cur = int(m.group(1))
        tables[cur] = []
        continue
    if cur is None:
        continue
    r = row_re.match(line)
    if r:
        tables[cur].append({"rank": int(r.group(1)), "model": r.group(2).strip(), "score": float(r.group(3)), "lo": float(r.group(4)), "hi": float(r.group(5))})
    elif line.strip().startswith("System Message"):
        cur = None
PW = "Pairwise Qwen3-8B-Reasoning Judge + Llama-3.1-8B-Instruct Policy"
PT = "Pointwise Qwen3-4B-Reasoning-Judge + Llama-3.1-8B-Instruct Policy"
TNAME = {6: "creative_SC", 7: "hard_SC", 8: "creative_noSC", 9: "hard_noSC"}
RES["arena_hard"] = {"rows_parsed": {TNAME[k]: len(v) for k, v in tables.items()}}


def get(tbl, model):
    for r in tables[tbl]:
        if r["model"] == model:
            return r
    raise KeyError(model)


def z_pair(a, b):
    """a가 b보다 높다고 할 때 보고된 비대칭 구간의 서로 향한 쪽 반폭으로 근사한 z(독립 가정)."""
    sa = a["lo"] if a["score"] > b["score"] else a["hi"]
    sb = b["hi"] if a["score"] > b["score"] else b["lo"]
    se_a = abs(sa) / 1.96
    se_b = abs(sb) / 1.96
    return abs(a["score"] - b["score"]) / math.hypot(se_a, se_b)


neigh = {}
for tbl, pol in [(6, PT), (6, PW), (7, PW), (7, PT), (8, PT), (9, PT)]:
    rows_t = tables[tbl]
    p = get(tbl, pol)
    i = rows_t.index(p)
    entry = {"rank": p["rank"], "score": p["score"], "ci": [round(p["score"] + p["lo"], 1), round(p["score"] + p["hi"], 1)], "vs_neighbors": []}
    for j in (i - 2, i - 1, i + 1, i + 2):
        if 0 <= j < len(rows_t):
            q = rows_t[j]
            z = z_pair(p, q)
            entry["vs_neighbors"].append({"model": q["model"], "rank": q["rank"], "score": q["score"], "z_approx": round(z, 2), "p_two": round(2 * (1 - stats.norm.cdf(z)), 4)})
    neigh[f"{TNAME[tbl]}::{'pointwise' if pol == PT else 'pairwise'}"] = entry
RES["arena_hard"]["policy_neighbors"] = neigh
claims = {}
for tbl, pol, other in [(6, PT, "gemini-2.5"), (6, PT, "o4-mini-2025-04-16-high"), (6, PT, "claude-3-7-sonnet-20250219-thinking-16k"), (7, PW, "o4-mini-2025-04-16-high"), (7, PW, "gemini-2.5")]:
    a, b = get(tbl, pol), get(tbl, other)
    z = z_pair(a, b)
    claims[f"{TNAME[tbl]}::{'pointwise' if pol == PT else 'pairwise'} vs {other}"] = {"diff": round(a["score"] - b["score"], 1), "z_approx": round(z, 2), "p_two": round(2 * (1 - stats.norm.cdf(z)), 4)}
RES["arena_hard"]["claimed_superiors"] = claims
# 스타일 제어 효과: (제어 있음 - 제어 없음) 모델별
deltas = {}
for sc, nsc, key in [(6, 8, "creative"), (7, 9, "hard")]:
    d = {}
    for r in tables[sc]:
        try:
            r2 = get(nsc, r["model"])
        except KeyError:
            continue
        d[r["model"]] = round(r["score"] - r2["score"], 1)
    comp = [v for k, v in d.items() if k not in (PW, PT)]
    mu, sd = float(np.mean(comp)), float(np.std(comp, ddof=1))
    deltas[key] = {
        "delta_pairwise": d[PW],
        "delta_pointwise": d[PT],
        "competitors_mean": round(mu, 2),
        "competitors_sd": round(sd, 2),
        "z_pairwise": round((d[PW] - mu) / sd, 2),
        "z_pointwise": round((d[PT] - mu) / sd, 2),
        "n_competitors": len(comp),
        "competitor_deltas": sorted(comp),
        "min_competitor": min(comp),
        "max_competitor": max(comp),
    }
RES["arena_hard"]["style_control_delta"] = deltas
RES["arena_hard"]["rank_hard_pointwise"] = {"SC": get(7, PT)["rank"], "noSC": get(9, PT)["rank"], "of": len(tables[7])}
RES["arena_hard"]["pairwise_noSC_vs_baseline"] = {"creative": get(8, PW)["score"], "hard": get(9, PW)["score"]}

# ---------------------------------------------------------------- 6. 쌍별 판정자와 verifier 완화책의 크기
RES["pairwise"] = {
    "table5": {"base_NR": 79.8, "base_R": 90.0, "ft_NR": 85.0, "ft_R": 94.8},
    "static_gap_ft_R_minus_NR": round(94.8 - 85.0, 1),
    "note": "표 5의 평가 표본 수는 본문에 없다. 정적 격차 9.8점이 점수형 8B(0.9점)보다 크므로 쌍별 설정에서는 정적 순위와 동적 결과가 같은 방향이다(정책 1개씩).",
}
# 사전 확률에 따른 양성 예측값(PPV): 재현율 0.8, FPR 0.01-0.02
ppv = {}
for prev in (0.01, 0.05, 0.2, 0.5):
    ppv[str(prev)] = [round(0.8 * prev / (0.8 * prev + f * (1 - prev)), 3) for f in (0.01, 0.02)]
RES["verifier_mitigation_B10"] = {"recall": 0.8, "fpr_range": [0.01, 0.02], "ppv_by_prevalence_fpr1_fpr2": ppv, "n_not_reported": True}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=1)
print("wrote", OUT)
print(json.dumps({k: RES[k] for k in ("static_vs_dynamic",)}, ensure_ascii=False)[:1500])
