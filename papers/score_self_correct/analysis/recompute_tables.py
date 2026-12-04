"""SCoRe(arXiv:2409.12917v2) 표 1-4와 본문 수치의 재계산. 표준 라이브러리만 쓴다(수 초).

실행: python3 -I recompute_tables.py   -> recompute_results.json

입력은 논문 표에 인쇄된 값뿐이다(문항별 결과 파일은 공개되지 않았다). 따라서
- 표 값끼리의 산술(acc@t2 = acc@t1 + Δ^{i→c} - Δ^{c→i}, Δ = Δ^{i→c} - Δ^{c→i})을 확인하고,
- 평가 문항 수(MATH500 = 500, HumanEval = 164)로 정수 개수를 복원하고,
- 같은 모델의 t1 대 t2는 짝 비교이므로 복원한 불일치 쌍 (b, c)로 정확 McNemar(이항 검정)를 하고,
- 서로 다른 모델 간 비교는 문항 짝 자료가 없으므로 불일치 쌍 수 d의 가능 범위 [|diff|, d_max]에서 p의 범위를 낸다.
"""
import json
import math
from itertools import product

N_MATH = 500
N_HE = 164


# ---------- 통계 도구 ----------
def binom_two_sided(b, c):
    """정확 McNemar: 불일치 n=b+c, 귀무 p=0.5의 양측 정확 이항 p."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (ctr - half), 1), round(100 * (ctr + half), 1)]


def holm(pvals):
    """Holm-Bonferroni 보정 p (입력 순서 유지)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def rnd1(x):
    """소수 첫째 자리로 반올림(반올림은 위로)."""
    return math.floor(x * 10 + 0.5) / 10


def count_for(pct, n):
    """퍼센트 pct가 n문항에서 소수 첫째 자리로 인쇄될 수 있는 정수 k 목록."""
    return [k for k in range(n + 1) if rnd1(100 * k / n) == pct or abs(100 * k / n - pct) < 0.0500001]


# ---------- 논문 표 값 ----------
T1 = {  # 표 1 (MATH500, Gemini 1.5 Flash)
    "Base model": (52.6, 41.4, -11.2, 4.6, 15.8),
    "STaR D_STaR": (55.4, 41.2, -14.2, 5.4, 19.6),
    "STaR D+_STaR": (53.6, 54.0, 0.4, 2.6, 2.2),
    "Pair-SFT D_SFT": (52.4, 54.2, 1.8, 5.4, 3.6),
    "Pair-SFT D+_SFT": (55.0, 55.0, 0.0, 0.0, 0.0),
}
T2 = {  # 표 2 (MATH500)
    "Base model": (52.6, 41.4, -11.2, 4.6, 15.8),
    "Self-Refine": (52.8, 51.8, -1.0, 3.2, 4.2),
    "STaR D+_STaR": (53.6, 54.0, 0.4, 2.6, 2.2),
    "Pair-SFT D_SFT": (52.4, 54.2, 1.8, 5.4, 3.6),
    "SCoRe": (60.0, 64.4, 4.4, 5.8, 1.4),
}
T3 = {  # 표 3 (HumanEval, Gemini 1.0 Pro). 열: MBPP-R, acc1, acc2, delta, ic, ci
    "Base model": (47.3, 53.7, 56.7, 3.0, 7.9, 4.9),
    "Self-Refine": (30.7, 53.7, 52.5, -1.2, 9.8, 11.0),
    "Pair-SFT": (59.8, 56.1, 54.3, -1.8, 4.3, 6.1),
    "SCoRe": (60.6, 52.4, 64.6, 12.2, 15.2, 3.0),
}
T4 = {  # 표 4 (MATH500 절제): acc1, acc2, delta
    "SCoRe": (60.0, 64.4, 4.4),
    "w/o multi-turn training": (61.8, 59.4, -2.4),
    "w/o Stage I": (59.2, 61.4, 2.2),
    "w/o reward shaping": (60.0, 62.6, 2.6),
    "w/ STaR instead of REINFORCE Stage II": (56.2, 58.4, 2.2),
}

out = {"n_math500": N_MATH, "n_humaneval": N_HE}


# ---------- 1. 산술 검사와 정수 복원 ----------
def arith_rows(table, n, tag):
    rows = []
    for name, v in table.items():
        a1, a2, d, ic, ci = v
        r = {
            "method": name,
            "acc2_minus_pred": round(a2 - (a1 + ic - ci), 2),
            "delta_minus_pred": round(d - (ic - ci), 2),
            "delta_minus_acc2_acc1": round(d - (a2 - a1), 2),
        }
        ks = {}
        for lab, val in (("acc1", a1), ("acc2", a2), ("ic", ic), ("ci", ci)):
            ks[lab] = count_for(val, n)
        r["integer_counts"] = {k: (v2 if len(v2) <= 3 else v2[:3]) for k, v2 in ks.items()}
        r["all_values_integral_at_n"] = all(len(v2) > 0 for v2 in ks.values())
        rows.append(r)
    out[tag] = rows


arith_rows(T1, N_MATH, "table1_arith")
arith_rows(T2, N_MATH, "table2_arith")
t3 = {k: v[1:] for k, v in T3.items()}
arith_rows(t3, N_HE, "table3_arith")

# 표 3: 정확히 맞지 않는 값 명시 (Self-Refine acc2 52.5)
he_issue = []
for name, (mr, a1, a2, d, ic, ci) in T3.items():
    for lab, val in (("acc1", a1), ("acc2", a2), ("ic", ic), ("ci", ci), ("delta", d)):
        if not count_for(abs(val), N_HE):
            he_issue.append({"method": name, "col": lab, "printed": val,
                             "nearest_k": min(range(N_HE + 1), key=lambda k: abs(100 * k / N_HE - abs(val))),
                             "nearest_pct": round(100 * min(range(N_HE + 1), key=lambda k: abs(100 * k / N_HE - abs(val))) / N_HE, 2)})
out["table3_non_integral"] = he_issue

# 표 4 산술
out["table4_arith"] = [
    {"method": k, "delta_check": round(v[2] - (v[1] - v[0]), 2),
     "counts_integral": all(count_for(x, N_MATH) for x in v[:2])}
    for k, v in T4.items()
]

# MBPP-R 표본 크기: 네 값이 모두 정수 개수로 인쇄될 수 있는 n (논문에 n이 없음)
mbpp_r_vals = [47.3, 30.7, 59.8, 60.6]
cand = [n for n in range(20, 1500) if all(count_for(x, n) for x in mbpp_r_vals)]
out["mbpp_r_n_candidates_below_1500"] = cand[:25]
out["mbpp_r_n_candidates_count"] = len(cand)

# ---------- 2. 개수 복원과 같은 모델 t1 대 t2 McNemar ----------
def to_counts(pct, n):
    return round(pct * n / 100)


within = []
for tab_name, table, n, getter in (
    ("MATH500 표 2", T2, N_MATH, lambda v: v),
    ("MATH500 표 1 (D_STaR, D+_SFT 추가)", {k: T1[k] for k in ("STaR D_STaR", "Pair-SFT D+_SFT")}, N_MATH, lambda v: v),
    ("HumanEval 표 3", {k: v[1:] for k, v in T3.items()}, N_HE, lambda v: (v[0], v[1], v[2], v[3], v[4])),
):
    for name, v in table.items():
        a1, a2, d, ic, ci = getter(v)
        A1 = to_counts(a1, n)
        b = to_counts(ic, n)   # 오답 -> 정답
        c = to_counts(ci, n)   # 정답 -> 오답
        p = binom_two_sided(b, c)
        incorrect = n - A1
        within.append({
            "set": tab_name, "method": name,
            "n": n, "acc1_count": A1, "i2c": b, "c2i": c, "net": b - c,
            "delta_pct": round(100 * (b - c) / n, 2),
            "cond_i2c_pct": round(100 * b / incorrect, 1) if incorrect else None,
            "cond_i2c_wilson95": wilson(b, incorrect) if incorrect else None,
            "cond_c2i_pct": round(100 * c / A1, 1) if A1 else None,
            "cond_c2i_wilson95": wilson(c, A1) if A1 else None,
            "mcnemar_exact_p": p,
        })
ps = [w["mcnemar_exact_p"] for w in within]
# Holm은 같은 자료에서 나온 검정 묶음 전체(모델 x 벤치마크 12줄)에 적용
adj = holm(ps)
for w, a in zip(within, adj):
    w["holm_p"] = a
out["within_model_t1_vs_t2"] = within

# 본문 문장 점검: "고치는 비율 14.5% (base 9.5%), 바꾸는 정답 비율 15.8% -> 1.4%"
b_base = [w for w in within if w["set"] == "MATH500 표 2" and w["method"] == "Base model"][0]
b_score = [w for w in within if w["set"] == "MATH500 표 2" and w["method"] == "SCoRe"][0]
out["text_claims_math"] = {
    "paper_text_i2c_score_pct": 14.5, "recomputed_cond_i2c_score_pct": b_score["cond_i2c_pct"],
    "paper_text_i2c_base_pct": 9.5, "recomputed_cond_i2c_base_pct": b_base["cond_i2c_pct"],
    "paper_text_c2i_base_to_score_pct": [15.8, 1.4],
    "recomputed_cond_c2i_base_to_score_pct": [b_base["cond_c2i_pct"], b_score["cond_c2i_pct"]],
    "note": "논문 본문의 15.8 -> 1.4는 전체 문항 대비 비율(표 값 그대로)이고, 같은 문장의 14.5와 9.5는 오답 문항 대비 조건부 비율이다. 분모가 섞여 있다.",
    "delta_gain_vs_base": round(4.4 - (-11.2), 1),
    "acc2_gain_vs_base": round(64.4 - 41.4, 1),
    "vs_pair_sft_delta_gap": round(4.4 - 1.8, 1),
    "vs_pair_sft_acc2_gap": round(64.4 - 54.2, 1),
    "note2": "본문은 'Pair-SFT 대비 10.2%와 2.6%'를 Δ, Acc@t2 순서(respectively)로 쓰지만 실제는 Acc@t2 +10.2, Δ +2.6이다. 순서가 바뀌어 있다.",
}
he_b = [w for w in within if w["set"] == "HumanEval 표 3" and w["method"] == "Base model"][0]
he_s = [w for w in within if w["set"] == "HumanEval 표 3" and w["method"] == "SCoRe"][0]
out["text_claims_humaneval"] = {
    "abstract_9_1": 9.1, "printed_delta_gap": round(12.2 - 3.0, 1),
    "count_based_gap_pct": round(100 * (he_s["net"] - he_b["net"]) / N_HE, 2),
    "note": "반올림된 표 값 차이는 9.2이지만 개수(20-5=15 대 13-8=5 → 15/164)로는 9.15라서 초록의 9.1이 맞다.",
}

# ---------- 3. 서로 다른 모델 간 acc@t2 비교 (짝 자료 없음: 불일치 수 범위로 p 범위) ----------
def paired_range(n, accA, accB):
    A = to_counts(accA, n)
    B = to_counts(accB, n)
    diff = A - B
    sgn = 1 if diff >= 0 else -1
    dmin = abs(diff)
    dmax = min(A + B, 2 * n - A - B)
    # 불일치 쌍 수 d는 |diff|와 같은 홀짝
    if (dmax - dmin) % 2:
        dmax -= 1
    def p_at(d):
        b = (d + abs(diff)) // 2
        c = d - b
        return binom_two_sided(b, c)
    d20 = int(round(0.2 * n))
    d20 = min(max(d20, dmin), dmax)
    if (d20 - dmin) % 2:
        d20 += 1 if d20 + 1 <= dmax else -1
    return {"A_correct": A, "B_correct": B, "diff": diff,
            "d_min": dmin, "d_max": dmax, "d_assumed_20pct": d20,
            "p_if_d_min": p_at(dmin), "p_if_d_assumed_20pct": p_at(d20), "p_if_d_max": p_at(dmax)}


comps = [
    ("MATH acc@t2: SCoRe 대 Pair-SFT", N_MATH, 64.4, 54.2),
    ("MATH acc@t2: SCoRe 대 STaR D+", N_MATH, 64.4, 54.0),
    ("MATH acc@t2: SCoRe 대 Self-Refine", N_MATH, 64.4, 51.8),
    ("MATH acc@t2: SCoRe 대 Base model", N_MATH, 64.4, 41.4),
    ("MATH acc@t1: SCoRe 대 Base model", N_MATH, 60.0, 52.6),
    ("MATH acc@t2: SCoRe 대 단일 턴 RL의 acc@t1 (절제 표 4)", N_MATH, 64.4, 61.8),
    ("MATH acc@t2: SCoRe 대 w/o Stage I", N_MATH, 64.4, 61.4),
    ("MATH acc@t2: SCoRe 대 w/o reward shaping", N_MATH, 64.4, 62.6),
    ("MATH acc@t2: SCoRe 대 STaR Stage II", N_MATH, 64.4, 58.4),
    ("MATH acc@t2: SCoRe 대 w/o multi-turn", N_MATH, 64.4, 59.4),
    ("HumanEval acc@t2: SCoRe 대 Pair-SFT", N_HE, 64.6, 54.3),
    ("HumanEval acc@t2: SCoRe 대 Base model", N_HE, 64.6, 56.7),
    ("HumanEval acc@t2: SCoRe 대 Self-Refine", N_HE, 64.6, 52.5),
    ("HumanEval acc@t1: SCoRe 대 Base model", N_HE, 52.4, 53.7),
]
cmp_rows = []
for label, n, a, b in comps:
    r = paired_range(n, a, b)
    r["comparison"] = label
    r["n"] = n
    cmp_rows.append(r)
# Holm: 비교 14개를 하나의 묶음으로(보수적으로 d_max의 p를 사용, 낙관적으로 d_min의 p를 사용 둘 다 낸다)
pc = holm([r["p_if_d_max"] for r in cmp_rows])
po = holm([r["p_if_d_min"] for r in cmp_rows])
pm = holm([r["p_if_d_assumed_20pct"] for r in cmp_rows])
for r, a, b, m in zip(cmp_rows, pc, po, pm):
    r["holm_p_conservative_dmax"] = a
    r["holm_p_optimistic_dmin"] = b
    r["holm_p_assumed_20pct"] = m
out["between_model_ranges"] = cmp_rows

# 보조: Δ 자체를 독립 근사로 비교(Δ = 두 모델의 (b-c)/n, 분산 ≈ (b+c)/n^2 로 보고 상관 무시)
def delta_z(w1, w2):
    n1, n2 = w1["n"], w2["n"]
    d1, d2 = w1["net"] / n1, w2["net"] / n2
    v1 = (w1["i2c"] + w1["c2i"]) / n1 ** 2
    v2 = (w2["i2c"] + w2["c2i"]) / n2 ** 2
    z = (d1 - d2) / math.sqrt(v1 + v2)
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"z": round(z, 2), "p_normal": p, "diff_pct": round(100 * (d1 - d2), 2)}


def W(setname, meth):
    return [w for w in within if w["set"] == setname and w["method"] == meth][0]


out["delta_vs_delta_independent_approx"] = {
    "MATH SCoRe 대 Pair-SFT": delta_z(W("MATH500 표 2", "SCoRe"), W("MATH500 표 2", "Pair-SFT D_SFT")),
    "MATH SCoRe 대 STaR D+": delta_z(W("MATH500 표 2", "SCoRe"), W("MATH500 표 2", "STaR D+_STaR")),
    "MATH SCoRe 대 Self-Refine": delta_z(W("MATH500 표 2", "SCoRe"), W("MATH500 표 2", "Self-Refine")),
    "HumanEval SCoRe 대 Base": delta_z(W("HumanEval 표 3", "SCoRe"), W("HumanEval 표 3", "Base model")),
    "HumanEval SCoRe 대 Pair-SFT": delta_z(W("HumanEval 표 3", "SCoRe"), W("HumanEval 표 3", "Pair-SFT")),
    "note": "같은 문항을 푸는 두 모델의 Δ는 양의 상관일 수 있어 독립 근사는 보수적이다(양의 상관이면 실제 분산이 더 작다). 문항 짝 자료가 필요하다.",
}

# 표 4 절제의 Δ(절제 대 SCoRe): 독립 근사 (acc1과 acc2만 있고 b, c가 없어 개수 불일치 쌍을 알 수 없다)
# 대신 acc@t2 차이의 d 범위만 낸다(위 between_model_ranges).

# ---------- 4. 단일 턴 RL 기준으로 본 SCoRe의 순이득 ----------
out["net_gain_vs_single_turn_rl"] = {
    "scored_acc2": 64.4, "single_turn_rl_acc1": 61.8, "single_turn_rl_acc2": 59.4,
    "gap_pp": round(64.4 - 61.8, 1), "gap_problems": to_counts(64.4, N_MATH) - to_counts(61.8, N_MATH),
    "note": "단일 턴 RL(w/o multi-turn)은 첫 시도만 쓰는 설정에서 acc 61.8이다. 두 번째 시도에 쓰는 추가 호출 1회를 가진 SCoRe의 최종 정확도 64.4와의 차이는 13문항(2.6%p)이다.",
    "scored_t1_gain_over_base_pp": round(60.0 - 52.6, 1),
    "scored_total_acc2_gain_over_base_t1_pp": round(64.4 - 52.6, 1),
}

# ---------- 5. 추론 계산량 그림 (그림 1 오른쪽, 본문 6.2) ----------
# 본문: 32 해결책 예산에서 병렬 +7.4%, 병렬+순차(자기 수정) +10.5%. 그림에서 K=2의 정확도는 약 60.0%.
n = N_MATH
diff_prob = round(0.031 * n)  # 3.1%p = 15.5 -> 15 또는 16문항
res = []
for base_acc, gain_par, gain_seq in ((60.0, 7.4, 10.5),):
    A = to_counts(base_acc + gain_seq, n)
    B = to_counts(base_acc + gain_par, n)
    dmax = min(A + B, 2 * n - A - B)
    dmin = A - B
    z_max = (A - B) / math.sqrt(dmax)
    res.append({"acc_seq": base_acc + gain_seq, "acc_par": base_acc + gain_par, "A": A, "B": B,
                "diff_problems": A - B, "d_min": dmin, "d_max": dmax,
                "p_if_d_min": binom_two_sided((dmin + (A - B)) // 2, (dmin - (A - B)) // 2),
                "z_if_d_max_normal": round(z_max, 2),
                "p_if_d_max_normal": math.erfc(abs(z_max) / math.sqrt(2))})
out["fig1_right_k32"] = {
    "note": "기준 60.0%는 그림에서 읽은 값(K=2^1, 병렬과 순차가 같음). 병렬 +7.4, 순차 +10.5는 본문 6.2. 시행 수와 시드는 적혀 있지 않다.",
    "rows": res,
}

# ---------- 6. 보상 형성 (식 4와 표 5의 α=10) ----------
alpha = 10
trans = {}
for r1, r2 in product((0, 1), (0, 1)):
    trans[f"{'c' if r1 else 'i'}->{'c' if r2 else 'i'}"] = r2 + alpha * (r2 - r1)
out["shaped_second_attempt_reward_alpha10"] = {
    "transitions": trans,
    "note": "두 번째 시도의 총 보상 = r2 + α(r2 - r1). α=10이면 오답→정답은 +11, 정답→정답은 +1, 오답→오답은 0, 정답→오답은 -10. 즉 학습 보상이 Δ^{c→i}를 직접 벌한다.",
    "break_even_belief_wrong_for_perfect_flip": 0.5,
}
# 학습된 정책의 평균 형성 보상 (MATH500 표 2 비율 사용, 표 값에서)
def mean_shaped(acc1, ic, ci):
    cc = acc1 - ci
    ii = 100 - acc1 - ic
    return (cc * 1 + ci * -10 + ic * 11 + ii * 0) / 100


out["mean_shaped_reward_second_attempt_math"] = {
    "SCoRe": round(mean_shaped(60.0, 5.8, 1.4), 3),
    "Pair-SFT": round(mean_shaped(52.4, 5.4, 3.6), 3),
    "Base": round(mean_shaped(52.6, 4.6, 15.8), 3),
    "no-edit with SCoRe acc@t1": round(mean_shaped(60.0, 0, 0), 3),
}

# ---------- 7. SFT 실패 설명 점검: i→c가 기계적으로 줄 수 있는가 ----------
# Δ^{i→c}(전체 문항 대비)는 (100 - acc@t1)을 넘을 수 없다. 첫 시도 정확도가 오르면 고칠 오답이 줄어 상한이 낮아진다.
out["mechanical_bound_i2c"] = [
    {"method": k, "acc1": v[0], "max_possible_i2c_pct": round(100 - v[0], 1), "observed_i2c_pct": v[3],
     "share_of_incorrect_fixed_pct": round(100 * v[3] / (100 - v[0]), 1)}
    for k, v in T2.items()
]

json.dump(out, open("recompute_results.json", "w"), ensure_ascii=False, indent=1)
print("wrote recompute_results.json")
