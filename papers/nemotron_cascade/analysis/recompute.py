"""Nemotron-Cascade 표 재계산과 표본 오차 점검. numpy 결정적 산술과 고정 시드 부트스트랩(51개 수)만 쓴다.
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py  (저장소 루트의 tools/memguard.sh 1024로 감싼다)
"""
import itertools, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction
import numpy as np
from tables import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
Z = 1.96
RHO = 0.9  # 이웃 체크포인트의 문항별 정답률 상관(가정). 0.95도 같이 낸다.


def r1(x):
    return round(x + 1e-9, 1)

# ---------------------------------------------------------------- A. 표 내부 일관성
mism = []
rounding = []
n_checked = 0
for m in MODELS:
    for b in BENCH:
        v = VAL[m][b]
        for s in range(1, 6):
            n_checked += 1
            calc = r1(v[s] - v[s - 1])
            gap = abs(calc - DELTA[m][b][s - 1])
            if gap > 0.101:
                mism.append((m, b, STAGES[s], v[s - 1], v[s], calc, DELTA[m][b][s - 1]))
            elif gap > 0.051:
                rounding.append((m, b, STAGES[s], v[s - 1], v[s], calc, DELTA[m][b][s - 1]))
OUT["A_arrow_check"] = {"n_checked": n_checked, "mismatch_gt_0.1": mism, "rounding_0.1": rounding}

t1 = []
for m in ("8B-unified", "14B-Thinking"):
    for b in BENCH:
        fin = VAL[m][b][5]
        if abs(fin - T1_FINAL[m][b]) > 0.051:
            t1.append((m, b, "T1 최종값 != 표 8", fin, T1_FINAL[m][b]))
        calc = r1(fin - VAL[m][b][0])
        if abs(calc - T1_ARROW[m][b]) > 0.051:
            t1.append((m, b, "T1 화살표 != 최종-SFT", calc, T1_ARROW[m][b]))
OUT["A_table1_check"] = t1

t3 = {}
for k, v in T3.items():
    t3[k] = {"overall_printed": v[0], "mean_of_4": round(sum(v[1:]) / 4, 2)}
OUT["A_table3_overall_is_mean_of_sections"] = t3

# ---------------------------------------------------------------- B. 표본 오차 (MDD)
def mdd(p, n, k, rho=RHO):
    q = p * (1 - p)
    a = Z * math.sqrt(2 * q / (n * k)) * 100            # 문항 차이 없음(표본 잡음만)
    b = Z * math.sqrt(2 * q * (1 - rho) / n) * 100      # 문항별 정답률이 0/1에 가깝고 상관 rho
    return a, b


def se_range(p, n, k):
    q = p * (1 - p)
    return 100 * math.sqrt(q / (n * k)), 100 * math.sqrt(q / n)


bench_se = {}
for b in BENCH:
    n, k, why = BENCH_N[b]
    p = np.mean([VAL[m][b][5] for m in MODELS]) / 100
    lo, hi = se_range(p, n, k)
    a, bb = mdd(p, n, k)
    a95, b95 = mdd(p, n, k, 0.95)
    bench_se[b] = {"n": n, "k": k, "근거": why, "p_final_mean": round(p * 100, 1),
                   "SE_floor": round(lo, 2), "SE_ceil": round(hi, 2),
                   "MDD_A_floor": round(a, 2), "MDD_B_rho0.9": round(bb, 2), "MDD_B_rho0.95": round(b95, 2)}
OUT["B_bench_se"] = bench_se

cls = {"above": 0, "ambiguous": 0, "within": 0}
cls_by_stage = {s: {"above": 0, "ambiguous": 0, "within": 0} for s in STAGES[1:]}
rows = []
for m in MODELS:
    for b in BENCH:
        n, k, _ = BENCH_N[b]
        v = VAL[m][b]
        for s in range(1, 6):
            d = v[s] - v[s - 1]
            p = (v[s] + v[s - 1]) / 200
            a, bb = mdd(p, n, k)
            if abs(d) > max(a, bb):
                c = "above"
            elif abs(d) <= min(a, bb):
                c = "within"
            else:
                c = "ambiguous"
            cls[c] += 1
            cls_by_stage[STAGES[s]][c] += 1
            rows.append({"model": m, "bench": b, "stage": STAGES[s], "delta": r1(d), "MDD_A": round(a, 2),
                         "MDD_B": round(bb, 2), "class": c})
OUT["B_delta_classes"] = cls
OUT["B_delta_classes_by_stage"] = cls_by_stage
OUT["B_delta_rows"] = rows

# 단계별 증감 크기: 표적 도메인 벤치마크 vs 그 밖
TARGET = {"RLHF": ["ArenaHard"], "IF-RL": ["IFEval", "IFBench"], "Math RL": ["AIME24", "AIME25"],
          "Code RL": ["LCBv5", "LCBv6"], "SWE RL": ["SWE-V"]}
tgt_rows = []
for s in range(1, 6):
    st = STAGES[s]
    for m in MODELS:
        for b in BENCH:
            d = VAL[m][b][s] - VAL[m][b][s - 1]
            tgt_rows.append((st, m, b, r1(d), b in TARGET[st]))
nt = [abs(d) for st, m, b, d, t in tgt_rows if not t]
tg = [d for st, m, b, d, t in tgt_rows if t]
OUT["B_offtarget_delta"] = {"n_offtarget": len(nt), "mean_abs": round(float(np.mean(nt)), 2),
                            "median_abs": round(float(np.median(nt)), 2), "max_abs": max(nt),
                            "n_offtarget_ge_2": int(sum(1 for x in nt if x >= 2.0)),
                            "n_target": len(tg), "mean_target_delta": round(float(np.mean(tg)), 2)}
OUT["B_offtarget_ge2_list"] = [(st, m, b, d) for st, m, b, d, t in tgt_rows if (not t) and abs(d) >= 2.0]

cls_idx = {(r["model"], r["bench"], r["stage"]): r["class"] for r in rows}
late = [(st, m, b, d) for st, m, b, d, t in tgt_rows if (not t) and st != "RLHF"]
OUT["B_offtarget_after_rlhf"] = {
    "n": len(late),
    "n_drop_le_-2": sum(1 for x in late if x[3] <= -2.0),
    "n_drop_le_-2_above_noise": sum(1 for x in late if x[3] <= -2.0 and cls_idx[(x[1], x[2], x[0])] == "above"),
    "n_gain_ge_2": sum(1 for x in late if x[3] >= 2.0),
    "n_gain_ge_2_above_noise": sum(1 for x in late if x[3] >= 2.0 and cls_idx[(x[1], x[2], x[0])] == "above"),
    "drops_le_-2": [(x[0], x[1], x[2], x[3], cls_idx[(x[1], x[2], x[0])]) for x in late if x[3] <= -2.0]}
tg_rows = [(st, m, b, d) for st, m, b, d, t in tgt_rows if t]
OUT["B_target_stage_classes"] = {c: sum(1 for x in tg_rows if cls_idx[(x[1], x[2], x[0])] == c) for c in ("above", "ambiguous", "within")}
OUT["B_target_stage_within_list"] = [(x[0], x[1], x[2], x[3]) for x in tg_rows if cls_idx[(x[1], x[2], x[0])] != "above"]

# ---------------------------------------------------------------- C. 망각 주장: 표적 단계 직후 -> 최종
TARGET_STAGE = {"ArenaHard": 1, "IFEval": 2, "IFBench": 2, "AIME24": 3, "AIME25": 3, "LCBv5": 4, "LCBv6": 4, "SWE-V": 5,
                "MMLU": 1, "MMLU-Pro": 1, "GPQA-D": 1}
ret = []
for m in MODELS:
    for b in BENCH:
        v = VAL[m][b]
        t = TARGET_STAGE[b]
        if t == 5:
            continue
        post = v[t]
        fin = v[5]
        later_min = min(v[t + 1:])
        n, k, _ = BENCH_N[b]
        a, bb = mdd((post + fin) / 200, n, k)
        gain = post - v[t - 1]
        ret.append({"model": m, "bench": b, "target_stage": STAGES[t], "post_target": post, "final": fin,
                    "change": r1(fin - post), "worst_later": r1(later_min - post),
                    "gain_at_target": r1(gain), "retained_frac": round((fin - v[t - 1]) / gain, 3) if abs(gain) > 1e-9 else None,
                    "MDD_A": round(a, 2), "MDD_B": round(bb, 2)})
OUT["C_retention"] = ret
drops = [r for r in ret if r["change"] <= -1.0]
OUT["C_drops_ge1"] = [(r["model"], r["bench"], r["change"], r["MDD_A"], r["MDD_B"]) for r in drops]
ah = [r for r in ret if r["bench"] == "ArenaHard"]
OUT["C_arenahard"] = ah

# IFEval은 RLHF 단계에서 크게 하락: 이 하락은 '이전 도메인(SFT)의 성능'이 다음 단계에서 깎인 사례
OUT["C_ifeval_rlhf_drop"] = {m: (VAL[m]["IFEval"][0], VAL[m]["IFEval"][1], r1(VAL[m]["IFEval"][1] - VAL[m]["IFEval"][0])) for m in MODELS}
OUT["C_ifeval_net_vs_sft"] = {m: r1(VAL[m]["IFEval"][2] - VAL[m]["IFEval"][0]) for m in MODELS}

# ---------------------------------------------------------------- D. 통합 모델 vs 사고 전용 (표 8, 최종)
eq = []
for b in BENCH:
    n, k, _ = BENCH_N[b]
    u, t = VAL["8B-unified"][b][5], VAL["8B-Thinking"][b][5]
    a, bb = mdd((u + t) / 200, n, k)
    eq.append({"bench": b, "unified": u, "thinking": t, "diff": r1(u - t), "CI_half_A": round(a, 2), "CI_half_B": round(bb, 2),
               "equiv_margin_needed": round(abs(u - t) + max(a, bb), 2)})
OUT["D_unified_vs_thinking"] = eq

# ---------------------------------------------------------------- E. 개별 비교 주장
def two_prop(p1, n1, k1, p2, n2, k2, paired_rho=None):
    """독립(또는 짝 상관 rho) 두 정답률 차이의 z. 상한(문항 0/1)과 하한(문항 동일) 두 가지."""
    q1, q2 = p1 * (1 - p1), p2 * (1 - p2)
    hi = math.sqrt(q1 / n1 + q2 / n2)
    lo = math.sqrt(q1 / (n1 * k1) + q2 / (n2 * k2))
    out = {"diff": round(100 * (p1 - p2), 2), "z_unpaired_ceil": round((p1 - p2) / hi, 2), "z_unpaired_floor": round((p1 - p2) / lo, 2)}
    if paired_rho is not None:
        pr = math.sqrt(2 * math.sqrt(q1 * q2) * (1 - paired_rho) / n1)
        out["z_paired_rho%.1f" % paired_rho] = round((p1 - p2) / pr, 2)
    return out

E_claims = {}
# 표 1: LCB v5/v6, 14B-Thinking vs DeepSeek-R1-0528 (R1의 k는 모름 -> k=1,8 두 경우)
E_claims["LCBv5_14B_vs_R1-0528"] = two_prop(.775, 279, 8, .748, 279, 1, 0.9)
E_claims["LCBv6_14B_vs_R1-0528"] = two_prop(.746, 454, 8, .733, 454, 1, 0.9)
E_claims["LCBv5_8B_vs_R1-0528"] = two_prop(.743, 279, 8, .748, 279, 1, 0.9)
for name, v in SWE_COMPARE.items():
    E_claims["SWE_14B_vs_" + name] = two_prop(.431, 500, 4, v / 100, 500, 1, 0.9)
E_claims["AIME25_14B_vs_Qwen3-14B"] = two_prop(.833, 30, 64, .704, 30, 1, 0.9)
E_claims["AIME24_8B_vs_R1-0528"] = two_prop(.895, 30, 64, .914, 30, 1, 0.9)
E_claims["AIME25_8B_vs_R1-0528"] = two_prop(.801, 30, 64, .875, 30, 1, 0.9)
OUT["E_table1_comparisons"] = E_claims

# 표 12, 13: 인접 조건 비교 (SWE-V 500문항, avg@4)
def abl(table):
    res = []
    keys = sorted(table)
    for i in keys:
        for j in keys:
            if j <= i:
                continue
            for col, name in ((1, "GT_avg@4"), (3, "top4_avg@4")):
                d = table[j][col] - table[i][col]
                p = (table[j][col] + table[i][col]) / 200
                a, bb = mdd(p, 500, 4)
                res.append({"pair": f"{table[i][0]} -> {table[j][0]}", "col": name, "diff": r1(d), "MDD_A": round(a, 2), "MDD_B": round(bb, 2),
                            "class": "above" if abs(d) > max(a, bb) else ("within" if abs(d) <= min(a, bb) else "ambiguous")})
    return res
OUT["E_table12"] = abl(T12)
OUT["E_table13"] = abl(T13)
sel12 = [("의미 vs 어휘(성형): 조건4 vs 2", T12[4], T12[2]), ("의미 vs 어휘(성형 없음): 조건3 vs 1", T12[3], T12[1])]
OUT["E_table12_headline"] = [{"cmp": n, "GT_diff": r1(a[1] - b[1]), "top4_diff": r1(a[3] - b[3])} for n, a, b in sel12]
OUT["E_table13_headline"] = {"GT_avg4_by_len": [T13[i][1] for i in (1, 2, 3, 4)], "top4_avg4_by_len": [T13[i][3] for i in (1, 2, 3, 4)]}

# 표 3 RM 크기 (RewardBench 약 2,985쌍, 논문 밖 값. 크기 순서만 보는 용도)
sizes = np.log10([7, 14, 32, 72])
sc = [T3[k][0] for k in ("Qwen2.5-Instruct-7B", "Qwen2.5-Instruct-14B", "Qwen2.5-Instruct-32B", "Qwen2.5-Instruct-72B")]
slope, icpt = np.polyfit(sizes, sc, 1)
se_rb = 100 * math.sqrt(.93 * .07 / 2985)
OUT["E_rm_scaling"] = {"scores": sc, "slope_per_decade": round(float(slope), 2), "step_diffs": [r1(sc[i + 1] - sc[i]) for i in range(3)],
                       "approx_SE_if_2985_pairs": round(se_rb, 2), "note": "2,985쌍은 RewardBench 공개 구성(논문 밖 값, 확인 필요). 단일 실행."}
OUT["E_qwen3_thinking_rm_chance"] = {"Overall": T3["Qwen3-14B (thinking)"][0], "Chat": T3["Qwen3-14B (thinking)"][1],
                                      "pairwise_chance": 50.0, "note": "쌍 비교 정확도의 우연 수준은 50%. 29.05는 우연보다 낮아 신호가 아니라 설정 문제로 읽힘"}

# ---------------------------------------------------------------- F. Elo 표 21, 22 재계산
def load(name):
    return json.load(open(os.path.join(HERE, "elo_rounds_%s.json" % name)))
elo8, elo14 = load("8B"), load("14B")
# 표 21과 표 22에서 Round 1021, 1028의 Div.1/Div.2 행 순서가 서로 바뀌어 있어 이름으로 맞춘다
assert sorted(x[0] for x in elo8) == sorted(x[0] for x in elo14)
by14 = {x[0]: x for x in elo14}
elo14 = [by14[x[0]] for x in elo8]
e8 = np.array([x[5] for x in elo8], float)
e14 = np.array([x[5] for x in elo14], float)
rng = np.random.default_rng(0)
B = 20000
idx = rng.integers(0, 51, size=(B, 51))
def ci(x):
    return [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)]
d = e14 - e8
def style(name):
    return "ICPC형" if re.search(r"Div\. ?[34]|Educational", name) else "점수형"
sty = np.array([style(x[0]) for x in elo8])
OUT["F_elo"] = {
    "n_rounds": 51,
    "mean_8B": round(float(e8.mean()), 2), "mean_14B": round(float(e14.mean()), 2),
    "sd_8B": round(float(e8.std(ddof=1)), 1), "sd_14B": round(float(e14.std(ddof=1)), 1),
    "se_8B": round(float(e8.std(ddof=1) / math.sqrt(51)), 1), "se_14B": round(float(e14.std(ddof=1) / math.sqrt(51)), 1),
    "boot_CI_mean_8B": ci(e8[idx].mean(1)), "boot_CI_mean_14B": ci(e14[idx].mean(1)),
    "paired_diff_mean": round(float(d.mean()), 1), "paired_diff_sd": round(float(d.std(ddof=1)), 1),
    "paired_diff_se": round(float(d.std(ddof=1) / math.sqrt(51)), 1), "paired_diff_boot_CI": ci(d[idx].mean(1)),
    "rounds_14B_better": int((d > 0).sum()), "rounds_equal": int((d == 0).sum()), "rounds_8B_better": int((d < 0).sum()),
    "n_ICPC_style_rounds": int((sty == "ICPC형").sum()),
    "mean_8B_ICPC": round(float(e8[sty == "ICPC형"].mean()), 1), "mean_8B_score": round(float(e8[sty == "점수형"].mean()), 1),
    "mean_14B_ICPC": round(float(e14[sty == "ICPC형"].mean()), 1), "mean_14B_score": round(float(e14[sty == "점수형"].mean()), 1),
    "rank1_rounds_8B": [x[0] for x in elo8 if x[3] == 1], "rank1_rounds_14B": [x[0] for x in elo14 if x[3] == 1],
    "rounds_below_1100_8B": int((e8 < 1100).sum()), "rounds_below_1100_14B": int((e14 < 1100).sum()),
    "min_max_8B": [float(e8.min()), float(e8.max())], "min_max_14B": [float(e14.min()), float(e14.max())],
}
# 짝 차이 표준편차가 큰 라운드 (14B-8B)
order = np.argsort(d)
OUT["F_elo_extreme_rounds"] = {"14B가 가장 낮은": [(elo8[i][0], int(e8[i]), int(e14[i])) for i in order[:3]],
                               "14B가 가장 높은": [(elo8[i][0], int(e8[i]), int(e14[i])) for i in order[-3:]]}

# 기대 패널티 식 E[#penalty] = (N-k)/(k+1) 정확 열거 (N=8)
N = 8
ok = True
tab = {}
for kk in range(0, N + 1):
    tot = Fraction(0)
    cnt = 0
    for pos in itertools.combinations(range(N), kk):
        s = set(pos)
        first = next((i for i in range(N) if i in s), None)
        if first is None:
            continue
        tot += first  # 첫 정답 앞의 오답 수
        cnt += 1
    if kk >= 1:
        e = tot / cnt
        tab[kk] = str(e)
        ok &= (e == Fraction(N - kk, kk + 1))
OUT["F_penalty_formula_exact"] = {"N": N, "all_match_(N-k)/(k+1)": ok, "values": tab,
                                  "note": "k=0이면 맞힌 문제가 없어 패널티를 안 센다(논문도 풀지 못한 문제는 제외)"}

# Elo 식: 인쇄된 식은 m = sum 1/(1+10^((R-Ri)/400)). 범위 1<=m<=n+1 주장과 합의 범위를 대조
OUT["F_elo_formula_range"] = {"printed_sum_range": "(0, n)", "stated_rank_range": "[1, n+1]",
                              "note": "표준 '순위 = 1 + 이길 확률의 합' 꼴이면 m=1일 때 R이 무한대. 인쇄된 꼴은 m=1에서도 유한. 상한 처리 규칙이 본문에 없다"}

# ---------------------------------------------------------------- G. IOI 2025 (5.1절)
OUT["G_ioi"] = {"total": 343.37, "silver_threshold": 338.01, "gold_threshold": 438.30, "bronze_threshold": 252.00,
                "margin_over_silver": round(343.37 - 338.01, 2), "margin_frac_of_gap_to_gold": round((343.37 - 338.01) / (438.30 - 338.01), 3),
                "runs": 1, "max_generations_per_subtask": 1000, "note": "단일 실행, 시드 변동 없음. 공식 채점 피드백(최대 50회 제출)으로 다음 라운드 프롬프트 갱신"}

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("A_arrow_check", "A_table1_check", "B_delta_classes", "B_delta_classes_by_stage", "B_offtarget_delta", "C_drops_ge1", "F_elo", "F_penalty_formula_exact")}, ensure_ascii=False, indent=1))
