"""TIGER 논문(EMNLP 2026, arXiv:2606.00232)의 인쇄된 표와 그림 값을 다시 계산한다.

입력: `../paper/paper.txt`(원문 PDF를 pdftotext -layout으로 바꾼 것)의 표 2·3·4·5·6·14·19·20·22·23 줄,
      `fig_values_results.json`(extract_fig_values.py가 PDF 벡터 좌표에서 읽은 그림 값).
저자 결과 파일이 없어 문항별 짝 비교(McNemar)와 부트스트랩은 못 하고,
  (A) 인쇄된 ±를 평균의 표준오차로 보는 정규 근사 z 검정,
  (B) ±를 3시드 표준편차로 보고 SE = ±/sqrt(3), Welch t(df=4)
두 해석으로 범위를 낸다. 이항 비율(CHAIRs 등)은 n=1000(논문 표 7)을 가정한 Wilson 구간을 쓴다.
실행: OMP_NUM_THREADS=1 python3 -I recompute.py -> recompute_results.json
"""
import json
import math
import re
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text(encoding="utf-8").split("\n")  # splitlines()는 쪽 구분(\f)에서도 끊어 줄 번호가 어긋난다
FIG = json.loads((HERE / "fig_values_results.json").read_text())
R = {}

PAIR = re.compile(r"(-?\d*\.?\d+)±(\d*\.?\d+)")


def row_pairs(line_no, name, n_expected):
    """paper.txt의 line_no(1부터) 줄에서 name으로 시작하는 행의 (평균, ±)를 읽는다."""
    line = TXT[line_no - 1]
    pos = line.find(name)
    assert pos >= 0, (line_no, name, line[:60])
    pairs = [(float(a), float(b)) for a, b in PAIR.findall(line[pos + len(name):])]
    assert len(pairs) >= n_expected, (name, len(pairs), line)
    return pairs[:n_expected]


# ---------------------------------------------------------------- 전사
T2_NAMES = ["Frozen", "BoN+CLIP", "BoN+VisPRM", "BoN+CycRew", "Woodpecker", "DeGF", "VCD", "Volcano", "TIGER"]
T2_COLS = [  # (열 이름, 방향: -1 낮을수록 좋음 / +1 높을수록 좋음)
    ("Qwen COCO CHAIRs", -1), ("Qwen COCO CHAIRi", -1), ("Qwen COCO BERT", 1),
    ("Qwen AMBER DiscAcc", 1), ("Qwen AMBER CHAIRg", -1), ("Qwen MMHal BERT", 1),
    ("LLaVA COCO CHAIRs", -1), ("LLaVA COCO CHAIRi", -1), ("LLaVA COCO BERT", 1),
    ("LLaVA AMBER DiscAcc", 1), ("LLaVA AMBER CHAIRg", -1), ("LLaVA MMHal BERT", 1),
]
t2 = {n: row_pairs(351 + i, n, 12) for i, n in enumerate(T2_NAMES)}
t14_names = ["Frozen", "L1 Naive fb", "L2 Text fb", "Woodpecker", "DeGF", "Volcano", "TIGER"]
t14 = {n: row_pairs(1839 + i, n, 9) for i, n in enumerate(t14_names)}
T14_COLS = [(f"{b} {m}", d) for b in ("GPT-5.5", "Gemini 3.5 Flash", "Claude Haiku 4.5")
            for m, d in (("CHAIRs", -1), ("CHAIRi", -1), ("BERT", 1))]
t3_names = ["Frozen", "BoN+CLAP", "BoN+CycRew", "AAD", "Volcano", "TIGER"]
t3 = {n: row_pairs(377 + i, n, 4) for i, n in enumerate(t3_names)}
T3_COLS = [("RougeL", 1), ("BLEU", 1), ("CLAP", 1), ("AEHR", -1)]
t4_names = ["Frozen", "BoN+VideoCLIP", "BoN+CycRew", "TCD", "Volcano", "TIGER"]
t4 = {n: row_pairs(391 + i, n, 4) for i, n in enumerate(t4_names)}
T4_COLS = [("HallucRate", -1), ("Accb", 1), ("Acch", 1), ("Paired", 1)]
t23_names = ["Frozen (L0)", "−GY (direct rw.)", "−graph (K=0)", "−λ (λ=0)", "Full (TIGER)"]
t23 = {n: row_pairs(1980 + i, n, 3) for i, n in enumerate(t23_names)}

R["transcription"] = {
    "table2_rows": len(t2), "table14_rows": len(t14), "table3_rows": len(t3), "table4_rows": len(t4), "table23_rows": len(t23),
    "note": "paper.txt의 줄에서 정규식으로 읽음(손 전사 아님). 표 2 TIGER 행을 예로 인쇄해 원문 PDF와 대조함.",
    "table2_TIGER_row": t2["TIGER"],
}


# ---------------------------------------------------------------- 통계 도구
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def two_prop(p1, n1, p2, n2):
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se else float("nan")
    return z, 2 * stats.norm.sf(abs(z))


def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * stats.binom.cdf(k, n, 0.5))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def diff_tests(m1, s1, m2, s2):
    """(m1 - m2)에 대한 두 해석의 양측 p."""
    d = m1 - m2
    zA = d / math.sqrt(s1 ** 2 + s2 ** 2) if (s1 or s2) else float("nan")
    pA = 2 * stats.norm.sf(abs(zA))
    seB = math.sqrt((s1 ** 2 + s2 ** 2) / 3)
    tB = d / seB if seB else float("nan")
    pB = 2 * stats.t.sf(abs(tB), 4)
    return d, zA, pA, tB, pB


# ---------------------------------------------------------------- 1. 산술 일관성
chk = {}
# 표 15 상대 감소(표 2·14의 Frozen, TIGER)
rel = {}
for name, f, t in [("Qwen", .070, .050), ("LLaVA", .060, .030), ("GPT-5.5", .120, .050), ("Gemini", .030, .010), ("Claude", .080, .050)]:
    rel[name] = {"frozen": f, "tiger": t, "rel_reduction_pct": round(100 * (f - t) / f, 1),
                 "img_counts_n1000": [round(f * 1000), round(t * 1000)],
                 "wilson_frozen": [round(x, 4) for x in wilson(round(f * 1000), 1000)],
                 "wilson_tiger": [round(x, 4) for x in wilson(round(t * 1000), 1000)]}
chk["table15_relative_reduction"] = rel
# 표 6 호출 수 = 2+2T
chk["table6_calls"] = {"T3": 2 + 2 * 3, "T5": 2 + 2 * 5, "early_stop_avg_rounds_2.71": round(2 + 2 * 2.71, 2),
                       "paper": {"T3": 8, "T5": 12, "early_stop": 7.4}}
# 표 6 시간: 호출당
chk["table6_seconds"] = {
    "frozen_1call": 38.5, "T3_8calls": 133, "T5_12calls": 199.3, "es_7.4calls": 123,
    "marginal_s_per_call_T3_to_T5": round((199.3 - 133) / 4, 1),
    "marginal_s_per_call_frozen_to_T3": round((133 - 38.5) / 7, 1),
    "implied_fixed_overhead_s": round(38.5 - (199.3 - 133) / 4, 1),
}
# 표 22 거시 평균
fz = [.541, .598, .672, .731, .747, .759, .796, .788]
tg = [.645, .681, .743, .796, .808, .811, .778, .774]
chk["table22_macro"] = {"frozen": round(sum(fz) / 8, 4), "tiger": round(sum(tg) / 8, 4), "delta": round(sum(tg) / 8 - sum(fz) / 8, 4),
                        "paper": {"frozen": .704, "tiger": .755, "delta": .051}, "n_per_category_if_equal": 96 / 8}
# 표 5 F1 = 2PR/(P+R)와 평균
cf = {"Hurricane": (.679, .631, .654, 1.00, .679, .809), "Wildfire": (.714, .583, .642, .962, .652, .777),
      "Flood": (.623, .661, .641, .943, .707, .808), "Explosion": (.583, .552, .567, .909, .594, .718),
      "Tornado": (.654, .587, .619, .978, .618, .757)}
t5 = {}
for k, (p0, r0, f0, p1, r1, f1) in cf.items():
    t5[k] = {"F1_frozen_recalc": round(2 * p0 * r0 / (p0 + r0), 3), "F1_frozen_paper": f0,
             "F1_tiger_recalc": round(2 * p1 * r1 / (p1 + r1), 3), "F1_tiger_paper": f1}
t5["means"] = {"P": [round(sum(v[0] for v in cf.values()) / 5, 3), round(sum(v[3] for v in cf.values()) / 5, 3)],
               "R": [round(sum(v[1] for v in cf.values()) / 5, 3), round(sum(v[4] for v in cf.values()) / 5, 3)],
               "F1": [round(sum(v[2] for v in cf.values()) / 5, 3), round(sum(v[5] for v in cf.values()) / 5, 3)],
               "paper": {"P": [.65, .96], "R": [.60, .65], "F1": [.62, .77]}}
chk["table5_crisisfacts"] = t5
R["arithmetic_checks"] = chk

# ---------------------------------------------------------------- 2. ±와 이항 표준오차, 값의 격자
gran = {}
chairs_cols = [i for i, (c, _) in enumerate(T2_COLS) if c.endswith("CHAIRs")]
for ci in chairs_cols:
    vals = [t2[n][ci][0] for n in T2_NAMES]
    sds = [t2[n][ci][1] for n in T2_NAMES]
    mult10 = sum(1 for v in vals if abs(v * 100 - round(v * 100)) < 1e-9)
    mult5 = sum(1 for v in vals if abs(v * 200 - round(v * 200)) < 1e-9)
    binom_se = [math.sqrt(v * (1 - v) / 1000) for v in vals]
    gran[T2_COLS[ci][0]] = {
        "values": vals, "n_values": len(vals), "n_multiple_of_.010": mult10, "n_multiple_of_.005": mult5,
        "p_all_multiple_of_.010_if_n1000_uniform_last_digit": round(0.1 ** len(vals), 12),
        "printed_pm": sds, "binomial_se_n1000": [round(x, 4) for x in binom_se],
        "ratio_pm_over_binomial_se": [round(a / b, 2) for a, b in zip(sds, binom_se)],
    }
# 표 14 CHAIRs
for bi, b in enumerate(("GPT-5.5", "Gemini 3.5 Flash", "Claude Haiku 4.5")):
    vals = [t14[n][bi * 3][0] for n in t14_names]
    gran[f"{b} CHAIRs (표 14)"] = {"values": vals, "n_multiple_of_.010": sum(1 for v in vals if abs(v * 100 - round(v * 100)) < 1e-9),
                                   "n_values": len(vals), "count_n1000": [round(v * 1000) for v in vals]}
# AMBER Disc.Acc ± 대 이항 SE(n=1000)
da = {}
for col_i in (3, 9):
    vals = [t2[n][col_i][0] / 100 for n in T2_NAMES]
    sds = [t2[n][col_i][1] / 100 for n in T2_NAMES]
    da[T2_COLS[col_i][0]] = {"printed_pm": [round(s * 100, 2) for s in sds],
                              "binomial_se_n1000_pct": [round(100 * math.sqrt(v * (1 - v) / 1000), 2) for v in vals]}
gran["AMBER Disc.Acc ± 대 이항 SE(n=1000)"] = da
# 3시드 평균이면 나올 3분의 1 격자(Disc.Acc)
thirds = {}
for col_i in (3, 9):
    vals = [t2[n][col_i][0] for n in T2_NAMES]
    thirds[T2_COLS[col_i][0]] = {"values": vals, "on_third_grid_(x*3 정수, 0.05 허용)": [bool(abs(v * 3 - round(v * 3)) < 0.06) for v in vals]}
gran["AMBER Disc.Acc 3분의 1 격자"] = thirds
R["granularity_and_pm"] = gran

# ---------------------------------------------------------------- 3. L1(naive feedback) 대 L0: 증폭 주장
amp = {}
# 그림 4 라벨(FIG["fig4_labels_raw"]): L0..L3 CHAIRi, CHAIRs, BERT
lab = {(x, y): t for x, y, t in FIG["fig4_labels_raw"]}
fig4 = {"L0": {"CHAIRi": .050, "CHAIRs": .070, "BERT": .588}, "L1": {"CHAIRi": .065, "CHAIRs": .080, "BERT": .528},
        "L2": {"CHAIRi": .050, "CHAIRs": .070, "BERT": .603}, "L3": {"CHAIRi": .035, "CHAIRs": .050, "BERT": .643}}
present = sorted(t for _, _, t in FIG["fig4_labels_raw"])
amp["fig4_values_read_from_pdf_text_labels"] = fig4
amp["fig4_labels_found"] = present
amp["fig4_vs_table2_23_L0_CHAIRi"] = {"fig4_L0_CHAIRi": .050, "table2_and_23_Frozen_CHAIRi": t2["Frozen"][1][0], "diff": round(t2["Frozen"][1][0] - .050, 3),
                                       "L1_minus_L0_if_fig4": round(.065 - .050, 3), "L1_minus_Frozen_if_table2": round(.065 - t2["Frozen"][1][0], 3)}
# 단위 해석 두 가지: n=1000, n=100(코드 REPRODUCE: 절제는 100장 부분집합)
for n in (1000, 100):
    k0, k1 = round(.070 * n), round(.080 * n)
    z, p = two_prop(.080, n, .070, n)
    lo0, hi0 = wilson(k0, n)
    lo1, hi1 = wilson(k1, n)
    amp[f"L1_vs_L0_CHAIRs_n{n}"] = {"counts": [k0, k1], "wilson_L0": [round(lo0, 4), round(hi0, 4)], "wilson_L1": [round(lo1, 4), round(hi1, 4)],
                                    "unpaired_z": round(z, 3), "unpaired_p": round(p, 3)}
# McNemar: b-c = +10 (n=1000) 또는 +1 (n=100). 불일치 d 변화에 따른 정확 p
mc = {}
for n, k in ((1000, 10), (100, 1)):
    rows = []
    for d in (k, 2 * k + 2 if n == 1000 else 4, 26, 30, 50, 100, 139):
        if d < k or (d - k) % 2:
            d += 1
        b = (d + k) // 2
        c = d - b
        rows.append({"discordant": d, "b_L1_only": b, "c_L0_only": c, "exact_p": round(exact_mcnemar_p(b, c), 4)})
    # 유의(p<.05)가 되는 최대 불일치 수
    dmax = None
    for d in range(k, 400):
        if (d - k) % 2:
            continue
        b = (d + k) // 2
        if exact_mcnemar_p(b, d - b) < 0.05:
            dmax = d
    p0, p1 = .07, .08
    exp_d = n * (p0 * (1 - p1) + p1 * (1 - p0))
    mc[f"n{n}"] = {"net_difference_images": k, "table": rows, "max_discordant_for_p<.05": dmax, "expected_discordant_if_independent": round(exp_d, 1)}
amp["L1_vs_L0_mcnemar_range"] = mc
# 다른 백본(표 14): L1 - Frozen
cross = {}
for bi, b in enumerate(("GPT-5.5", "Gemini 3.5 Flash", "Claude Haiku 4.5")):
    f, l1, l2, tg_ = (t14[n] for n in ("Frozen", "L1 Naive fb", "L2 Text fb", "TIGER"))
    cs = bi * 3
    row = {}
    for mi, mname in enumerate(("CHAIRs", "CHAIRi", "BERT")):
        i = cs + mi
        row[mname] = {"Frozen": f[i][0], "L1": l1[i][0], "L2": l2[i][0], "TIGER": tg_[i][0],
                      "L1_minus_Frozen": round(l1[i][0] - f[i][0], 3), "L2_minus_Frozen": round(l2[i][0] - f[i][0], 3)}
        d, zA, pA, tB, pB = diff_tests(l1[i][0], l1[i][1], f[i][0], f[i][1])
        row[mname]["L1_vs_Frozen_pA"] = round(pA, 3)
        row[mname]["L1_vs_Frozen_pB"] = round(pB, 3)
    cross[b] = row
qw = {"CHAIRs": {"Frozen": .070, "L1": .080, "L1_minus_Frozen": .010}, "CHAIRi": {"Frozen_table": t2["Frozen"][1][0], "Frozen_fig4": .050, "L1": .065},
      "BERT": {"Frozen": .588, "L1": .528, "L1_minus_Frozen": -.060}}
cross["Qwen2.5-Omni-7B(그림 4)"] = qw
amp["cross_backbone_L1_vs_Frozen"] = cross
amp["L1_CHAIRs_increase_count"] = {"backbones_with_L1_CHAIRs_above_Frozen": ["Qwen2.5-Omni-7B (+.010)", "Claude Haiku 4.5 (+.025)"],
                                   "equal": ["GPT-5.5 (0)"], "below": ["Gemini 3.5 Flash (-.013)"], "LLaVA": "L1 미보고(표 2에 L1 행 없음)"}
# 주 표의 '결합 조건 피드백' 방법(Volcano, Woodpecker, DeGF) 대 Frozen, CHAIRs
fb = {}
fb_methods = ("Woodpecker", "DeGF", "Volcano")
for ci, cname in [(0, "Qwen COCO"), (6, "LLaVA COCO")]:
    fb[cname] = {m: round(t2[m][ci][0] - t2["Frozen"][ci][0], 3) for m in fb_methods}
for bi, b in enumerate(("GPT-5.5", "Gemini 3.5 Flash", "Claude Haiku 4.5")):
    fb[b] = {m: round(t14[m][bi * 3][0] - t14["Frozen"][bi * 3][0], 3) for m in fb_methods}
amp["feedback_methods_CHAIRs_minus_Frozen"] = fb
cells = [v for d in fb.values() for v in d.values()]
amp["feedback_methods_cells"] = {"n_cells": len(cells), "increase": sum(1 for v in cells if v > 1e-9), "zero": sum(1 for v in cells if abs(v) < 1e-9), "decrease": sum(1 for v in cells if v < -1e-9)}
R["amplification_claim"] = amp

# ---------------------------------------------------------------- 4. 피드백 언급률(그림 6a)과 CHR(그림 2)
f6 = {}
for name, k in (("L1", 50), ("L2", 40), ("L3", 20)):
    lo, hi = wilson(k, 1000)
    f6[name] = {"rate": k / 1000, "wilson95": [round(lo, 4), round(hi, 4)]}
for a, b in (("L1", "L3"), ("L1", "L2"), ("L2", "L3")):
    z, p = two_prop(f6[a]["rate"], 1000, f6[b]["rate"], 1000)
    f6[f"{a}_vs_{b}"] = {"z": round(z, 2), "p_unpaired": round(p, 4)}
f6["holm_3tests"] = [round(x, 4) for x in holm([f6["L1_vs_L3"]["p_unpaired"], f6["L1_vs_L2"]["p_unpaired"], f6["L2_vs_L3"]["p_unpaired"]])]
R["fig6a_feedback_mention"] = f6

# 그림 2: 막대 라벨. x 위치로 4쌍을 짝지음(umbrella 100/121, boat 149/170, car 199/218, skis 245/267)
chr_pairs = {"umbrella": (13.3, 8.3), "boat": (12.7, 1.8), "car": (9.1, 1.8), "skis": (18.3, 8.3)}
f2 = {"values_free_vs_atomic_pct": chr_pairs, "ratio_per_pair": {k: round(a / b, 2) for k, (a, b) in chr_pairs.items()},
      "ratio_of_sums": round(sum(a for a, b in chr_pairs.values()) / sum(b for a, b in chr_pairs.values()), 2),
      "paper_claim_x": 2.6}
inf = {}
for k, (a, b) in chr_pairs.items():
    out = {}
    for n in (60, 110):
        ka, kb = round(a / 100 * n), round(b / 100 * n)
        z, p = two_prop(ka / n, n, kb / n, n)
        out[f"n{n}"] = {"counts": [ka, kb], "p_unpaired": round(p, 4)}
    inf[k] = out
f2["inferred_counts_if_n60_or_n110"] = inf
f2["note"] = "n=60에서 13.3·8.3·18.3·8.3이 정수 개수(8,5,11,5)가 되고 n=110에서 12.7·9.1·1.8이 정수 개수(14,10,2)가 된다. 쌍마다 표본 수가 다를 가능성(논문은 쌍당 약 110장)이라 추정이며 검정은 참고."
# 네 쌍 중 하나(umbrella)만 n=110 가정해도 유의하지 않은지: Holm(4)
ps = [inf[k]["n110"]["p_unpaired"] for k in chr_pairs]
f2["holm4_n110"] = [round(x, 4) for x in holm(ps)]
ps60 = [inf[k]["n60"]["p_unpaired"] for k in chr_pairs]
f2["holm4_n60"] = [round(x, 4) for x in holm(ps60)]
R["fig2_chr"] = f2

# ---------------------------------------------------------------- 5. 주 표: TIGER 대 Frozen·기준선
def table_tests(rows, cols, names, tag, tiger="TIGER", frozen="Frozen"):
    out = {}
    for ci, (cname, dirn) in enumerate(cols):
        m_t, s_t = rows[tiger][ci]
        base = [n for n in names if n != tiger]
        ps_a, ps_b, info = [], [], {}
        for n in base:
            m, s = rows[n][ci]
            d, zA, pA, tB, pB = diff_tests(m_t, s_t, m, s)
            better = (d * dirn) > 0
            ps_a.append(pA)
            ps_b.append(pB)
            info[n] = {"diff_tiger_minus_baseline": round(d, 4), "tiger_better": bool(better), "zA": round(zA, 2), "pA": round(pA, 4), "pB": round(pB, 4)}
        hA = holm(ps_a)
        hB = holm(ps_b)
        for n, a, b in zip(base, hA, hB):
            info[n]["holmA"] = round(a, 4)
            info[n]["holmB"] = round(b, 4)
        # 기준선 중 평균이 가장 좋은 것(Frozen 포함)
        best = max(base, key=lambda n: rows[n][ci][0] * dirn)
        rank = 1 + sum(1 for n in base if rows[n][ci][0] * dirn > m_t * dirn)
        out[cname] = {"tiger": m_t, "tiger_pm": s_t, "rank_by_mean_among_all": rank, "best_baseline": best, "best_baseline_mean": rows[best][ci][0],
                      "vs_frozen": info[frozen], "vs_best_baseline": info[best],
                      "n_baselines_tiger_better": sum(1 for v in info.values() if v["tiger_better"]),
                      "n_baselines_holmA_sig_better": sum(1 for v in info.values() if v["tiger_better"] and v["holmA"] < 0.05),
                      "n_baselines_holmB_sig_better": sum(1 for v in info.values() if v["tiger_better"] and v["holmB"] < 0.05),
                      "n_baselines": len(base)}
    summ = {"columns": len(cols),
            "tiger_rank1_by_mean": sum(1 for v in out.values() if v["rank_by_mean_among_all"] == 1),
            "vs_frozen_sig_pA<.05": sum(1 for v in out.values() if v["vs_frozen"]["tiger_better"] and v["vs_frozen"]["pA"] < 0.05),
            "vs_frozen_sig_pB<.05": sum(1 for v in out.values() if v["vs_frozen"]["tiger_better"] and v["vs_frozen"]["pB"] < 0.05),
            "vs_best_baseline_sig_pA<.05": sum(1 for v in out.values() if v["vs_best_baseline"]["tiger_better"] and v["vs_best_baseline"]["pA"] < 0.05),
            "vs_best_baseline_sig_pB<.05": sum(1 for v in out.values() if v["vs_best_baseline"]["tiger_better"] and v["vs_best_baseline"]["pB"] < 0.05),
            "all_pairs_holmA_sig": sum(v["n_baselines_holmA_sig_better"] for v in out.values()),
            "all_pairs_holmB_sig": sum(v["n_baselines_holmB_sig_better"] for v in out.values()),
            "all_pairs": sum(v["n_baselines"] for v in out.values())}
    return {"per_column": out, "summary": summ}


R["main_tests"] = {
    "table2": table_tests(t2, T2_COLS, T2_NAMES, "t2"),
    "table3": table_tests(t3, T3_COLS, t3_names, "t3"),
    "table4": table_tests(t4, T4_COLS, t4_names, "t4"),
    "table14": table_tests(t14, T14_COLS, t14_names, "t14"),
}

# Table 2 Qwen COCO CHAIRs: TIGER 대 Frozen McNemar 범위
mc2 = {}
k = 20
rows = []
for d in (20, 40, 60, 80, 113):
    b = (d + k) // 2
    rows.append({"discordant": d, "exact_p": round(exact_mcnemar_p(b, d - b), 4)})
dmax = max(d for d in range(k, 400, 2) if exact_mcnemar_p((d + k) // 2, d - (d + k) // 2) < 0.05)
mc2 = {"net_difference_images": k, "table": rows, "max_discordant_for_p<.05": dmax,
       "expected_discordant_if_independent": round(1000 * (.07 * .95 + .05 * .93), 1)}
R["main_tests"]["table2_qwen_coco_chairs_tiger_vs_frozen_mcnemar"] = mc2

# ---------------------------------------------------------------- 6. 절제와 내부 구성요소(표 23, 그림 4)
ab = {}
for n in t23_names[:-1]:
    for ci, mn in ((0, "CHAIRs"), (1, "CHAIRi"), (2, "BERT")):
        d, zA, pA, tB, pB = diff_tests(t23["Full (TIGER)"][ci][0], t23["Full (TIGER)"][ci][1], t23[n][ci][0], t23[n][ci][1])
        ab[f"Full vs {n} {mn}"] = {"diff": round(d, 4), "pA": round(pA, 4), "pB": round(pB, 4)}
R["table23_ablation_full_vs_variant"] = ab
R["table23_values"] = t23

# 표 19 커버리지 구간, 표 20 섭동
cov = {"n": [43, 20, 33], "frozen": [.070, .080, .091], "tiger": [.047, .053, .061]}
cov["implied_image_counts_frozen"] = [round(n * v, 2) for n, v in zip(cov["n"], cov["frozen"])]
cov["implied_image_counts_tiger"] = [round(n * v, 2) for n, v in zip(cov["n"], cov["tiger"])]
cov["total_n"] = sum(cov["n"])
cov["note"] = "버킷마다 Frozen에서 TIGER로 가며 이미지 약 1장(3→2, 약 1.6→1.1, 3→2) 차이. 방향만 말할 수 있다."
R["table19_coverage_buckets"] = cov
R["table20_perturbation"] = {"tiger_none": .050, "delete10": .052, "delete30": .054, "inject10": .053, "inject30": .053,
                             "diff_images_n1000": [2, 4, 3, 3], "frozen": .070,
                             "se_n1000_at_.05": round(math.sqrt(.05 * .95 / 1000), 4)}

# ---------------------------------------------------------------- 7. 그림 6(b): 사실 구성(PDF 벡터에서 읽음)
f6b = FIG["fig6b_facts_per_sample"]
fz_, tg_ = f6b["Frozen_Y0"], f6b["TIGER_YT"]
f6b_out = {"frozen": fz_, "tiger": tg_,
           "total_change_pct": round(100 * (tg_["total"] - fz_["total"]) / fz_["total"], 1),
           "wrong_change_pct": round(100 * (tg_["wrong"] - fz_["wrong"]) / fz_["wrong"], 1),
           "correct_total": [round(fz_["correct_in_GX"] + fz_["correct_not_in_GX"], 2), round(tg_["correct_in_GX"] + tg_["correct_not_in_GX"], 2)],
           "wrong_share_of_facts_frozen_pct": round(100 * fz_["wrong"] / fz_["total"], 1),
           "wrong_share_of_facts_tiger_pct": round(100 * tg_["wrong"] / tg_["total"], 1),
           "net_removed_facts_per_sample": round(fz_["total"] - tg_["total"], 2),
           "note": "'wrong'은 5개 참조 캡션에서 추출한 그래프와 유사도(τ=0.55)가 낮은 사실이다. 참조 캡션은 짧고 성기므로 환각이 아닌 참인 세부도 들어간다. 라벨 기준(문장 임베딩, 같은 LLM 추출기)은 TIGER 내부 구성요소와 같다."}
R["fig6b_fact_composition"] = f6b_out

# ---------------------------------------------------------------- 8. 수렴 정리: 이론적 감소 상한의 크기
th = {}
for eps in (0.25, 0.5, 1.0):
    for alpha, T in ((0.2, 5), (0.2, 3)):
        th[f"eps={eps},alpha={alpha},T={T}"] = {"transient_factor_(1-alpha*eps)^T": round((1 - alpha * eps) ** T, 3),
                                                 "floor_multiplier_1/(alpha*eps)": round(1 / (alpha * eps), 1)}
R["theorem31_numbers"] = th
R["theorem31_note"] = ("정리 3.1의 상계 (1-αε)^T R(0) + (β+ξ)/(αε)는 기본값 α=0.2, T=5에서 ε=1(완전한 수리)이어도 초기 위험의 33%가 남는다. "
                       "ε, β, ξ를 실험에서 추정한 값은 어디에도 없다. 위험 R은 사실별 위험의 합이므로 사실을 지우기만 해도 줄어든다.")

# ---------------------------------------------------------------- 9. 호출 예산(표 10, 표 6, 그림 8)
bud = {
    "TIGER_T5": {"backbone_calls": 12, "wall_s": 199.3}, "TIGER_T3": {"backbone_calls": 8, "wall_s": 133},
    "Frozen": {"backbone_calls": 1, "wall_s": 38.5}, "BoN_N3": {"backbone_calls": "3 샘플(한 번에 묶음 추정)", "wall_s": 42.3},
    "Volcano_paper_T3": {"backbone_calls": 1 + 2 * 3, "wall_s": 230.0}, "Volcano_code_T5": {"backbone_calls": 1 + 2 * 5, "extract_calls": 5, "wall_s": 230.0},
    "Woodpecker": {"backbone_calls": "4 + DINO", "wall_s": 245.9},
}
R["call_budgets"] = bud
fig8 = sorted(float(t[:-1]) for _, _, t in FIG["fig8_labels_raw"])
R["fig8_wall_clock_labels_s"] = fig8

# 저장
(HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("wrote recompute_results.json")
for k in ("amplification_claim",):
    print(json.dumps({kk: R[k][kk] for kk in R[k] if "L1" in kk or "feedback" in kk}, ensure_ascii=False, indent=1)[:3500])
for t in ("table2", "table3", "table4", "table14"):
    print(t, json.dumps(R["main_tests"][t]["summary"]))
print(json.dumps(R["fig6a_feedback_mention"]))
print(json.dumps(R["fig2_chr"], ensure_ascii=False)[:1500])
print(json.dumps(R["fig6b_fact_composition"], ensure_ascii=False))
