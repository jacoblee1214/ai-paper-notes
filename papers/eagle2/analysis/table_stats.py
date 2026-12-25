"""Eagle 2 (arXiv:2501.14818v1) 표 5, 6, 7, N, M 재계산과 표본 오차 점검.

입력은 논문 표를 옮긴 상수(아래)와 문항 수 n뿐이고, 모델 추론·학습은 하지 않는다.
출력: table_results.json
검정은 벤치마크별 이항 근사(정규)이다. 두 체크포인트가 같은 문항을 풀므로 정답 상관 rho를 두고
SE_diff = sqrt(SE1^2 + SE2^2 - 2*rho*SE1*SE2)를 쓴다(rho=0은 독립 가정의 상한, rho=0.6은 가정한 민감도 값).
학습 시드에서 오는 변동은 모델 하나당 한 번의 실행이라 이 계산에 들어 있지 않다.
"""
import json
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table_results.json")

BENCH = ["DocVQA", "ChartQA", "InfoVQA", "TextVQA", "OCRBench", "MMStar", "RWQA", "AI2D",
         "MMMU", "MMB1.1", "MMVet", "HallB", "MathVista"]
# 문항 수. OCRBench는 1000문항 정답 수(점수 그대로), 나머지는 % 점수.
# 출처: lmms 계열 HF datasets-server size API(이 저장소 llava_onevision, qwen2_vl 분석에서 확인한 값),
# 가정: TextVQA val 5000(표준 분할), MMB1.1 EN dev 4377(미확인, v1.0 dev 4329와 SE 차이 0.02), HallBench 951(미확인).
N = {"DocVQA": 5188, "ChartQA": 2500, "InfoVQA": 3288, "TextVQA": 5000, "OCRBench": 1000,
     "MMStar": 1500, "RWQA": 765, "AI2D": 3088, "MMMU": 900, "MMB1.1": 4377, "MMVet": 218,
     "HallB": 951, "MathVista": 1000}
ASSUMED_N = ["TextVQA", "MMB1.1", "HallB"]

NA = None
# 표 5 (2단계 학습, 데이터 절제). 열: BENCH 순서 + 논문 보고 평균. 단계2 추가 표본 수(M)
T5 = [
    ("Cambrian-7B", 7.0, [77.8, 73.3, NA, 71.7, 624, 50.7, 64.2, 74.6, 42.7, NA, 48.0, 30.6, 49.0], None),
    ("Eagle2-Baseline", 5.2, [77, 65.9, 50, 69.9, 589, 47.3, 60.3, 74.7, 49.7, 71.2, 45.9, 44.8, 49.2], 58.8),
    ("+ Naive OCR", 0.8, [78, 67.0, 57, 73.7, 719, 49.3, 59.9, 74.4, 50.7, 72.1, 45.5, 46.3, 50.7], 61.3),
    ("+ Chart, Table & OCR QA", 2.0, [88, 78.3, 65, 77.6, 783, 51.7, 62.7, 76.2, 50.1, 72.7, 50.1, 39.9, 54.1], 65.0),
    ("+ Science & Math", 0.7, [89, 78.8, 64, 77.7, 777, 52.5, 63.4, 77.1, 50.7, 75.6, 51.5, 38.9, 51.2], 65.2),
    ("+ Caption", 0.5, [88, 79.0, 63, 78.0, 784, 53.7, 61.0, 77.2, 52.9, 77.9, 55.8, 39.5, 49.7], 65.7),
    ("+ Grounding & Counting", 0.2, [88, 79.4, 64, 77.9, 792, 54.3, 61.7, 77.1, 51.8, 77.6, 54.2, 39.6, 53.7], 66.0),
    ("+ Text-Only", 2.3, [88, 78.5, 63, 77.9, 792, 55.5, 65.4, 76.5, 51.4, 76.5, 58.8, 37.3, 57.5], 66.6),
    ("+ General", 1.0, [88, 80.0, 63, 77.8, 797, 55.9, 65.9, 76.9, 52.2, 78.9, 56.8, 40.8, 55.5], 67.0),
]
# 표 6 (3단계 학습). 단계2 표본 수(M)
T6 = [
    ("Cambrian-7B", 7.0, [77.8, 73.3, NA, 71.7, 624, 50.7, 64.2, 74.6, 42.7, 68.2, 48.0, 30.6, 49.0], None),
    ("Introducing Stage 1.5", 0.0, [89.9, 82.7, 71.1, 79.5, 812, 58.5, 69.4, 78.6, 50.9, 81.7, 55.7, 47.1, 60.1], 69.7),
    ("+ Stage 2", 12.7, [91.0, 84.0, 72.5, 81.0, 825, 61.4, 69.0, 81.0, 52.0, 83.0, 56.3, 46.4, 61.4], 70.9),
    ("+ Naive Subset Selection", 8.2, [90.4, 83.7, 72.0, 79.7, 798, 62.8, 67.8, 83.6, 51.7, 81.9, 56.1, 46.7, 61.0], 70.6),
    ("+ Data Formatting/Filtering", 8.2, [91.1, 84.5, 72.3, 81.2, 843, 62.1, 67.7, 83.0, 53.2, 82.2, 55.8, 46.6, 62.0], 71.2),
    ("+ Advanced Subset Selection", 4.6, [90.8, 84.1, 73.3, 81.4, 843, 62.7, 68.9, 84.1, 52.5, 82.5, 59.3, 49.2, 60.5], 71.8),
    ("+ Data Augmentation", 4.6, [91.8, 85.1, 73.6, 81.1, 839, 61.4, 68.4, 83.9, 53.6, 82.4, 60.1, 48.4, 63.5], 72.1),
    ("+ Re-Update Stage 1.5", 4.6, [91.3, 85.9, 73.3, 81.9, 842, 61.7, 68.2, 83.5, 53.6, 82.4, 61.3, 49.0, 65.2], 72.4),
    ("+ Mixture of Vision Encoders", 4.6, [92.6, 86.4, 77.2, 83.0, 868, 62.6, 69.3, 83.9, 56.1, 81.9, 62.2, 49.3, 63.8], 73.5),
]
# 표 N (패킹: 탐욕 대 균형 인식). 균형 행은 표 6 마지막 행과 같다.
TN = {
    "greedy": ([92.6, 84.7, 76.5, 83.8, 855, 62.7, 67.8, 84.0, 54.7, 81.7, 63.0, 47.9, 61.6], 72.8),
    "balanced": ([92.6, 86.4, 77.2, 83.0, 868, 62.6, 69.3, 83.9, 56.1, 81.9, 62.2, 49.3, 63.8], 73.5),
}
# 표 7. 열 순서: DocVQA ChartQA InfoVQA TextVQA OCRBench MMStar RWQA AI2D MMMU MMB1.1 MMVet HallB MathVista, OpenCompass
T7 = {
    "GPT-4o-0513": ([92.8, 85.7, NA, NA, 736, 63.9, 75.4, 84.6, 69.2, 82.2, 69.1, 55.0, 61.3], 69.9),
    "GPT-4V": ([88.4, 78.5, 75.1, 78.0, 656, 56.0, 68.0, 78.6, 61.7, 79.8, 67.5, 43.9, 54.7], 63.5),
    "Gemini-1.5-Pro": ([93.1, 87.2, 81.0, 78.7, 754, NA, 70.4, NA, 62.2, NA, NA, NA, 63.9], 64.4),
    "LLaVA-OneVision-0.5B": ([70.0, 61.4, 41.8, NA, 565, 37.7, 55.6, 57.1, 31.4, 50.3, 32.2, 31.7, 33.8], 41.3),
    "InternVL2-1B": ([81.7, 72.9, 50.9, 70.0, 754, 45.7, 50.3, 64.1, 36.7, 59.7, 32.7, 34.0, 37.7], 48.3),
    "Eagle2-1B": ([81.8, 77.0, 54.8, 76.6, 767, 48.5, 55.4, 70.9, 38.8, 63.0, 40.9, 35.3, 45.3], 52.4),
    "InternVL2-2B": ([86.9, 76.2, 58.9, 73.4, 784, 50.1, 57.3, 74.1, 36.3, 69.6, 39.5, 37.9, 46.3], 54.0),
    "Qwen2-VL-2B": ([90.1, 73.0, 65.5, 79.7, 809, 48.0, 62.6, 78.9, 41.1, 72.2, 49.5, 41.7, 43.0], 57.2),
    "Eagle2-2B": ([88.0, 82.3, 65.8, 79.1, 818, 56.4, 63.1, 79.3, 43.1, 74.9, 53.8, 45.8, 54.7], 61.2),
    "InternVL2-8B": ([91.6, 83.3, 74.8, 77.4, 794, 60.9, 64.4, 83.8, 51.8, 79.4, 54.2, 45.2, 58.3], 64.1),
    "Qwen2-VL-7B": ([94.6, 83.0, 74.3, 84.3, 845, 60.7, 70.1, 83.0, 54.1, 81.0, 62.0, 50.5, 58.2], 67.0),
    "MiniCPM-V2.6": ([90.8, 82.4, NA, 80.1, 852, 57.5, 65.0, 82.1, 49.8, 78.0, 60.0, 48.1, 60.6], 65.2),
    "LLaVA-OneVision-7B": ([87.5, 80.0, 68.8, NA, 622, 61.7, 66.3, 81.4, 48.8, 80.9, 57.5, 31.6, 63.2], 60.1),
    "InternVL2-26B": ([92.9, 84.9, 75.9, 82.3, 825, 61.0, 68.3, 84.5, 50.7, 81.2, 62.1, 50.7, 59.4], 66.4),
    "LLaVA-OneVision-72B": ([91.7, 83.7, 74.9, NA, 741, 66.1, 71.9, 85.6, 56.6, 84.5, 60.6, 47.5, 68.4], 68.0),
    "LLaMA-3.2-90B-Vision": ([90.1, 85.5, NA, NA, 783, 55.3, NA, NA, 60.3, 77.3, 64.1, 44.1, 57.3], 63.4),
    "Eagle2-9B": ([92.6, 86.4, 77.2, 83.0, 868, 62.6, 69.3, 83.9, 56.1, 80.6, 62.2, 49.3, 63.8], 68.2),
}
EAGLE_OWN = {"Eagle2-1B", "Eagle2-2B", "Eagle2-9B"}  # 표 7에서 OpenCompass 열이 * (8개 벤치마크 평균)
OC8 = ["OCRBench", "MMStar", "AI2D", "MMMU", "MMB1.1", "MMVet", "HallB", "MathVista"]

# Qwen2-VL-7B의 다른 출처 값 (BENCH 순서). Qwen2-VL 논문 표 1(이 저장소 qwen2_vl/paper/paper.txt 400-420행)과
# Eagle2-9B 모델 카드(HF README) 표.
QWEN_OWN = [94.5, 83.0, 76.5, 84.3, 866, 60.7, 70.1, 83.0, 54.1, 80.7, 62.0, 50.6, 58.2]
QWEN_CARD = [94.5, 83.0, 74.3, 84.3, 845, 60.7, 70.1, NA, 54.1, 79.4, 62.0, 50.6, 58.2]


def se_pct(b, score):
    """점수(% 또는 OCRBench 점수)의 표준오차를 % 단위로 돌려준다(이항 근사)."""
    p = score / 1000.0 if b == "OCRBench" else score / 100.0
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 100.0 * math.sqrt(p * (1 - p) / N[b])


def pts(b, score):
    return score / 10.0 if b == "OCRBench" else score


def pval(z):
    return math.erfc(abs(z) / math.sqrt(2))


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    m = len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def diff_test(row_a, row_b, rho):
    """row_b - row_a. 벤치마크별 Δ(점), SE_diff, z, p, 평균 Δ와 그 SE를 돌려준다."""
    per = {}
    ps, names = [], []
    var_sum = 0.0
    n_valid = 0
    d_sum = 0.0
    for b, a, c in zip(BENCH, row_a, row_b):
        if a is None or c is None:
            continue
        sa, sc = se_pct(b, a), se_pct(b, c)
        sd = math.sqrt(max(sa * sa + sc * sc - 2 * rho * sa * sc, 1e-12))
        d = pts(b, c) - pts(b, a)
        z = d / sd
        per[b] = {"delta": round(d, 2), "se_diff": round(sd, 3), "z": round(z, 2), "p": pval(z)}
        ps.append(pval(z))
        names.append(b)
        var_sum += sd * sd
        d_sum += d
        n_valid += 1
    rej = holm(ps)
    for b, r in zip(names, rej):
        per[b]["holm_sig"] = r
    avg_d = d_sum / n_valid
    avg_se = math.sqrt(var_sum) / n_valid
    return per, avg_d, avg_se


def recompute_avg(row):
    vals = [pts(b, v) for b, v in zip(BENCH, row)]
    return sum(vals) / len(vals)


def steps(table, label):
    out = []
    for i in range(2 if label == "T5" else 1, len(table)):
        prev, cur = table[i - 1], table[i]
        if label == "T6" and i == 1:
            prev = T5[-1]  # 표 5 마지막 행과 비교(학습 절차가 다름)
        rec = {"step": cur[0], "vs": prev[0], "reported_avg_delta": round(cur[3] - prev[3], 2)}
        for rho in (0.0, 0.6):
            per, ad, ase = diff_test(prev[2], cur[2], rho)
            sig = [b for b, v in per.items() if v["holm_sig"]]
            up = sum(1 for v in per.values() if v["delta"] > 0)
            rec[f"rho{rho}"] = {
                "avg_delta": round(ad, 2), "avg_se_diff": round(ase, 3), "avg_z": round(ad / ase, 2),
                "avg_sig_95": abs(ad / ase) > 1.96, "n_bench": len(per), "n_up": up,
                "holm_sig_bench": sig, "per_bench": per,
            }
        out.append(rec)
    return out


def main():
    res = {"N": N, "assumed_n": ASSUMED_N}

    # 1) 평균 재계산 (OCRBench/10)
    avg_check = {}
    for name, tab in (("T5", T5), ("T6", T6)):
        rows = []
        for lab, _, vals, rep in tab:
            if any(v is None for v in vals) or rep is None:
                continue
            rc = recompute_avg(vals)
            rows.append({"row": lab, "reported": rep, "recomputed": round(rc, 2), "abs_diff": round(abs(rc - rep), 2)})
        avg_check[name] = rows
    res["avg_check"] = avg_check

    # 표 5의 DocVQA·InfoVQA가 정수로 인쇄돼 있어 소수 한 자리 불확실성(±0.5)이 평균에 주는 폭
    res["t5_rounding_half_width_avg"] = round((0.5 + 0.5) / 13, 3)

    # 2) 단계별 검정
    res["T5_steps"] = steps(T5, "T5")
    res["T6_steps"] = steps(T6, "T6")

    # 2b) 누적 비교: 개별 단계가 작아도 합쳐서 보면 어떤지
    t5d = {r[0]: r for r in T5}
    t6d = {r[0]: r for r in T6}
    cum = {}
    for lab, a, b in (
        ("t5_baseline_to_general", t5d["Eagle2-Baseline"], t5d["+ General"]),
        ("t6_stage2_to_reupdate", t6d["+ Stage 2"], t6d["+ Re-Update Stage 1.5"]),
        ("t6_stage1.5_only_to_move", t6d["Introducing Stage 1.5"], t6d["+ Mixture of Vision Encoders"]),
        ("t6_naive_subset_to_reupdate", t6d["+ Naive Subset Selection"], t6d["+ Re-Update Stage 1.5"]),
    ):
        rec = {"reported_delta": round(b[3] - a[3], 2)}
        for rho in (0.0, 0.6):
            per, ad, ase = diff_test(a[2], b[2], rho)
            rec[f"rho{rho}"] = {"avg_delta": round(ad, 2), "avg_se": round(ase, 3), "z": round(ad / ase, 2),
                                "holm_sig": [k for k, v in per.items() if v["holm_sig"]]}
        cum[lab] = rec
    res["cumulative"] = cum

    # 3) 본문 "n of 14 benchmarks" 문장 재계산
    def count_up(a, b):
        ups, tot = 0, 0
        for x, y in zip(a[2], b[2]):
            if x is None or y is None:
                continue
            tot += 1
            ups += 1 if y > x else 0
        return ups, tot
    claims = {}
    t6 = {r[0]: r for r in T6}
    u, t = count_up(t6["+ Naive Subset Selection"], t6["+ Data Formatting/Filtering"])
    claims["format_filter_up_vs_naive_subset"] = {"up": u, "of_benchmarks": t, "avg_also_up": True,
                                                  "paper_text": "8 out of 14", "incl_avg": (u + 1, t + 1)}
    u, t = count_up(t6["+ Re-Update Stage 1.5"], t6["+ Mixture of Vision Encoders"])
    claims["move_up_vs_reupdate"] = {"up": u, "of_benchmarks": t, "paper_text": "12 out of 14", "incl_avg": (u + 1, t + 1)}
    u, t = count_up(t6["+ Stage 2"], t6["+ Naive Subset Selection"])
    claims["naive_subset_up"] = {"up": u, "of_benchmarks": t}
    res["claims_counts"] = claims

    # 4) 표 N: 패킹 비교 (순수 엔지니어링 변경이므로 실행 간 변동의 참고값)
    g, bal = TN["greedy"][0], TN["balanced"][0]
    diffs = [round(pts(b, y) - pts(b, x), 2) for b, x, y in zip(BENCH, g, bal)]
    m = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1))
    rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    per0, ad0, ase0 = diff_test(g, bal, 0.0)
    per6, ad6, ase6 = diff_test(g, bal, 0.6)
    res["tableN"] = {
        "diffs": dict(zip(BENCH, diffs)), "mean_diff": round(m, 2), "sd_diff": round(sd, 2), "rms_diff": round(rms, 2),
        "avg_recomputed": [round(recompute_avg(g), 2), round(recompute_avg(bal), 2)], "reported_avg": [72.8, 73.5],
        "n_up": sum(1 for d in diffs if d > 0), "n_down": sum(1 for d in diffs if d < 0),
        "avg_delta": round(ad0, 2), "avg_se_rho0": round(ase0, 3), "avg_z_rho0": round(ad0 / ase0, 2),
        "avg_se_rho0.6": round(ase6, 3), "avg_z_rho0.6": round(ad6 / ase6, 2),
        "holm_sig_rho0": [b for b, v in per0.items() if v["holm_sig"]],
        "holm_sig_rho0.6": [b for b, v in per6.items() if v["holm_sig"]],
    }

    # 5) 표 7: OpenCompass 열 재계산, 본문 비교 문장
    oc = {}
    for name, (vals, rep) in T7.items():
        d = dict(zip(BENCH, vals))
        if any(d[b] is None for b in OC8):
            oc[name] = {"reported": rep, "recomputed8": None, "note": "8개 중 결측"}
            continue
        r8 = sum(pts(b, d[b]) for b in OC8) / 8
        oc[name] = {"reported": rep, "recomputed8": round(r8, 2), "abs_diff": round(abs(r8 - rep), 2),
                    "own_star": name in EAGLE_OWN}
    res["opencompass_check"] = oc

    e9 = T7["Eagle2-9B"][0]

    def compare(other_vals, rho=0.0):
        win = tie = lose = 0
        wl = {"win": [], "tie": [], "lose": []}
        for b, e, o in zip(BENCH, e9, other_vals):
            if e is None or o is None:
                continue
            sa, sc = se_pct(b, e), se_pct(b, o)
            sd_ = math.sqrt(sa * sa + sc * sc - 2 * rho * sa * sc)
            d = pts(b, e) - pts(b, o)
            if abs(d) < 1.96 * sd_:
                tie += 1
                wl["tie"].append(b)
            elif d > 0:
                win += 1
                wl["win"].append(b)
            else:
                lose += 1
                wl["lose"].append(b)
        return {"win": win, "tie": tie, "lose": lose, **wl}

    cmp7 = {}
    for name in ["GPT-4o-0513", "GPT-4V", "InternVL2-8B", "Qwen2-VL-7B", "MiniCPM-V2.6", "LLaVA-OneVision-7B",
                 "InternVL2-26B", "LLaVA-OneVision-72B", "LLaMA-3.2-90B-Vision"]:
        ov = T7[name][0]
        raw_up = sum(1 for b, e, o in zip(BENCH, e9, ov) if e is not None and o is not None and e > o)
        raw_n = sum(1 for e, o in zip(e9, ov) if e is not None and o is not None)
        cmp7[name] = {"point_wins": raw_up, "n_compared": raw_n, "oc_listed": [T7["Eagle2-9B"][1], T7[name][1]],
                      "sig_rho0": compare(ov, 0.0)}
    res["table7_compare"] = cmp7

    # OpenCompass(8개 평균) 차이의 표본 오차(rho=0)
    oc8 = {}
    for name in ["InternVL2-8B", "Qwen2-VL-7B", "MiniCPM-V2.6", "InternVL2-26B", "LLaVA-OneVision-72B", "GPT-4o-0513"]:
        d_other = dict(zip(BENCH, T7[name][0]))
        d_e = dict(zip(BENCH, e9))
        if any(d_other[b] is None for b in OC8):
            continue
        diff = sum(pts(b, d_e[b]) - pts(b, d_other[b]) for b in OC8) / 8
        var = sum(se_pct(b, d_e[b]) ** 2 + se_pct(b, d_other[b]) ** 2 for b in OC8)
        se = math.sqrt(var) / 8
        oc8[name] = {"diff8": round(diff, 2), "se": round(se, 3), "z": round(diff / se, 2)}
    res["oc8_diff"] = oc8

    # 6) Qwen2-VL-7B 기준선 출처에 따라 결론이 바뀌는지
    for lab, base in (("table7", T7["Qwen2-VL-7B"][0]), ("qwen_paper", QWEN_OWN), ("eagle_card", QWEN_CARD)):
        pw = sum(1 for e, o in zip(e9, base) if e is not None and o is not None and e > o)
        n_ = sum(1 for e, o in zip(e9, base) if e is not None and o is not None)
        cmp7["Qwen2-VL-7B__" + lab] = {"point_wins": pw, "n_compared": n_, "sig_rho0": compare(base, 0.0)}
    res["qwen_baseline_sources"] = {
        "table7": T7["Qwen2-VL-7B"][0], "qwen_paper": QWEN_OWN, "eagle_card": QWEN_CARD,
        "cells_differ_table7_vs_qwen_paper": [
            {"bench": b, "table7": a, "qwen_paper": c} for b, a, c in zip(BENCH, T7["Qwen2-VL-7B"][0], QWEN_OWN) if a != c],
    }
    qp = T7["Qwen2-VL-7B"][0]
    res["qwen_gap_shrink"] = {
        b: {"gap_table7": round(pts(b, e) - pts(b, q), 2), "gap_qwen_paper": round(pts(b, e) - pts(b, qo), 2)}
        for b, e, q, qo in zip(BENCH, e9, qp, QWEN_OWN) if b in ("InfoVQA", "OCRBench", "MMB1.1")
    }

    # 6b) 그림 2의 Qwen2-VL-7B 기준 표식(71.2) 대 13개 평균 재계산
    def avg13(vals):
        v = [pts(b, x) for b, x in zip(BENCH, vals) if x is not None]
        return round(sum(v) / len(v), 2), len(v)
    se13 = math.sqrt(sum(se_pct(b, v) ** 2 for b, v in zip(BENCH, T7["Eagle2-9B"][0]))) / 13
    res["qwen_avg13"] = {"table7": avg13(T7["Qwen2-VL-7B"][0]), "qwen_paper": avg13(QWEN_OWN),
                         "eagle2_9b_table7_values": avg13(T7["Eagle2-9B"][0]), "eagle2_9b_table6_final": avg13(T6[-1][2]),
                         "diff_vs_table7": round(avg13(T7["Eagle2-9B"][0])[0] - avg13(T7["Qwen2-VL-7B"][0])[0], 2),
                         "diff_vs_qwen_paper": round(avg13(T7["Eagle2-9B"][0])[0] - avg13(QWEN_OWN)[0], 2),
                         "se_diff_rho0": round(math.sqrt(2) * se13, 3), "note": "그림 2의 Qwen2-VL-7B 표식에는 숫자 라벨이 없다(눈금상 약 72)"}

    # 7) 최종 모델의 벤치마크별 Wilson 구간(참고)
    wil = {}
    for b, v in zip(BENCH, e9):
        p = (v / 1000.0 if b == "OCRBench" else v / 100.0)
        n = N[b]
        z = 1.96
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        wil[b] = {"score": v, "n": n, "lo": round(100 * (c - h), 2), "hi": round(100 * (c + h), 2)}
    res["eagle2_9b_wilson"] = wil

    # 8) 평균(13개) 자체의 표본 오차
    se_terms = [se_pct(b, v) for b, v in zip(BENCH, e9)]
    res["avg13_se_final"] = round(math.sqrt(sum(s * s for s in se_terms)) / 13, 3)
    res["share_var_mmvet"] = round(se_terms[BENCH.index("MMVet")] ** 2 / sum(s * s for s in se_terms), 3)

    with open(OUT, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: list(o))
    print("saved", OUT)


if __name__ == "__main__":
    main()
