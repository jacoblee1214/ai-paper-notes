"""원문 Table 3(제로샷 평가) 재계산: (1) Average 열, (2) '모든 평가에서 크기별 최고' 주장, (3) 같은 토크나이저·데이터의 Pythia와의 차이가 표본 오차 안인가.
Table 3 값은 원문 텍스트에서 옮겼다. 벤치마크 표본 수는 lm-evaluation-harness 표준 분할의 크기이며 원문에는 적혀 있지 않다(확인 필요).
결과는 table3_results.json. CPU, 1초 미만."""
import json
import math

# 열: LAMBADA ppl, LAMBADA acc, HellaSwag, PIQA, Arc-E, Arc-C, WinoGrande, Average (원문)
T = {
 "Hybrid H3-130M": (89.48, 25.77, 31.7, 64.2, 44.4, 24.2, 50.6, 40.1),
 "Pythia-160M": (38.10, 33.0, 30.2, 61.4, 43.2, 24.1, 51.9, 40.6),
 "Mamba-130M": (16.07, 44.3, 35.3, 64.5, 48.0, 24.3, 51.9, 44.7),
 "Hybrid H3-360M": (12.58, 48.0, 41.5, 68.1, 51.4, 24.7, 54.1, 48.0),
 "Pythia-410M": (10.84, 51.4, 40.6, 66.9, 52.1, 24.6, 53.8, 48.2),
 "Mamba-370M": (8.14, 55.6, 46.5, 69.5, 55.1, 28.0, 55.3, 50.0),
 "Pythia-1B": (7.92, 56.1, 47.2, 70.7, 57.0, 27.1, 53.5, 51.9),
 "Mamba-790M": (6.02, 62.7, 55.1, 72.1, 61.2, 29.5, 56.1, 57.1),
 "GPT-Neo 1.3B": (7.50, 57.2, 48.9, 71.1, 56.2, 25.9, 54.9, 52.4),
 "Hybrid H3-1.3B": (11.25, 49.6, 52.6, 71.3, 59.2, 28.1, 56.9, 53.0),
 "OPT-1.3B": (6.64, 58.0, 53.7, 72.4, 56.7, 29.6, 59.5, 55.0),
 "Pythia-1.4B": (6.08, 61.7, 52.1, 71.0, 60.5, 28.5, 57.2, 55.2),
 "RWKV-1.5B": (7.04, 56.4, 52.5, 72.4, 60.5, 29.4, 54.6, 54.3),
 "Mamba-1.4B": (5.04, 64.9, 59.1, 74.2, 65.5, 32.8, 61.5, 59.7),
 "GPT-Neo 2.7B": (5.63, 62.2, 55.8, 72.1, 61.1, 30.2, 57.6, 56.5),
 "Hybrid H3-2.7B": (7.92, 55.7, 59.7, 73.3, 65.6, 32.3, 61.4, 58.0),
 "OPT-2.7B": (5.12, 63.6, 60.6, 74.8, 60.8, 31.3, 61.0, 58.7),
 "Pythia-2.8B": (5.04, 64.7, 59.3, 74.0, 64.1, 32.9, 59.7, 59.1),
 "RWKV-3B": (5.24, 63.9, 59.6, 73.7, 67.8, 33.1, 59.6, 59.6),
 "Mamba-2.8B": (4.23, 69.2, 66.1, 75.2, 69.7, 36.3, 63.5, 63.3),
 "GPT-J-6B": (4.10, 68.3, 66.3, 75.4, 67.0, 36.6, 64.1, 63.0),
 "OPT-6.7B": (4.25, 67.7, 67.2, 76.3, 65.6, 34.9, 65.5, 62.9),
 "Pythia-6.9B": (4.45, 67.1, 64.0, 75.2, 67.3, 35.5, 61.3, 61.7),
 "RWKV-7.4B": (4.38, 67.2, 65.5, 76.1, 67.8, 37.5, 61.0, 62.5),
}
COLS = ["lambada_ppl", "lambada_acc", "hellaswag", "piqa", "arc_e", "arc_c", "winogrande"]
# 표본 수(lm-eval-harness 표준 분할, 원문에 없음): lambada_openai 5153, hellaswag val 10042, piqa val 1838, arc_easy test 2376, arc_challenge test 1172, winogrande val 1267
N = {"lambada_acc": 5153, "hellaswag": 10042, "piqa": 1838, "arc_e": 2376, "arc_c": 1172, "winogrande": 1267}
R = {}

# (1) Average 열
avg = {}
for m, v in T.items():
    calc = sum(v[1:7]) / 6
    avg[m] = {"reported": v[7], "recomputed": round(calc, 2), "abs_diff": round(abs(calc - v[7]), 2)}
R["average_check"] = avg
R["average_max_abs_diff"] = max(a["abs_diff"] for a in avg.values())

# (2) 크기별 묶음에서 Mamba가 모든 열에서 최고인가 (캡션: "best-in-class on every single evaluation result")
groups = {
 "130M": ["Hybrid H3-130M", "Pythia-160M", "Mamba-130M"],
 "370M": ["Hybrid H3-360M", "Pythia-410M", "Mamba-370M"],
 "790M": ["Pythia-1B", "Mamba-790M"],
 "1.4B": ["GPT-Neo 1.3B", "Hybrid H3-1.3B", "OPT-1.3B", "Pythia-1.4B", "RWKV-1.5B", "Mamba-1.4B"],
 "2.8B": ["GPT-Neo 2.7B", "Hybrid H3-2.7B", "OPT-2.7B", "Pythia-2.8B", "RWKV-3B", "Mamba-2.8B"],
}
best = {}
for g, ms in groups.items():
    mamba = [m for m in ms if m.startswith("Mamba")][0]
    row = {}
    for j, c in enumerate(COLS):
        better_is_low = c == "lambada_ppl"
        vals = {m: T[m][j] for m in ms}
        top = (min if better_is_low else max)(vals.values())
        row[c] = {"mamba": vals[mamba], "best": top, "mamba_is_best_or_tied": vals[mamba] == top}
    row["average"] = {"mamba": T[mamba][7], "best": max(T[m][7] for m in ms), "mamba_is_best_or_tied": T[mamba][7] == max(T[m][7] for m in ms)}
    best[g] = row
R["best_in_class"] = best
R["best_in_class_misses"] = [(g, c) for g, r in best.items() for c, x in r.items() if not x["mamba_is_best_or_tied"]]

# (3) 같은 학습 조건의 Pythia와 비교(Mamba 크기 k vs Pythia 같은 크기와 2배 크기)
pairs = [("Mamba-130M", "Pythia-160M"), ("Mamba-130M", "Pythia-410M"), ("Mamba-370M", "Pythia-410M"), ("Mamba-370M", "Pythia-1B"),
         ("Mamba-790M", "Pythia-1B"), ("Mamba-790M", "Pythia-1.4B"), ("Mamba-1.4B", "Pythia-1.4B"), ("Mamba-1.4B", "Pythia-2.8B"),
         ("Mamba-2.8B", "Pythia-2.8B"), ("Mamba-2.8B", "Pythia-6.9B")]


def z_diff(p1, p2, n):
    p1, p2 = p1 / 100, p2 / 100
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)  # 독립 표본 근사. 같은 문항이므로 대응 검정이 더 날카롭지만 문항별 예측이 없어 보수적으로
    return (p1 - p2) / se, se * 100


cmp_ = []
for a, b in pairs:
    ma, mb = sum(T[a][1:7]) / 6, sum(T[b][1:7]) / 6  # 열 평균으로 다시 계산한 Average(보고된 열이 틀렸을 수 있어 둘 다 기록)
    row = {"mamba": a, "pythia": b, "avg_diff_reported": round(T[a][7] - T[b][7], 1), "avg_diff_recomputed": round(ma - mb, 2), "cols": {}}
    for j, c in enumerate(COLS):
        if c in N:
            z, se = z_diff(T[a][j], T[b][j], N[c])
            row["cols"][c] = {"diff": round(T[a][j] - T[b][j], 1), "se_pts": round(se, 2), "z": round(z, 2)}
    # Average는 6개 열의 평균: 열 간 독립 가정으로 SE 합성
    se_avg = math.sqrt(sum(z_diff(T[a][j], T[b][j], N[c])[1] ** 2 for j, c in enumerate(COLS) if c in N)) / 6
    row["avg_se_pts_indep_cols"] = round(se_avg, 2)
    row["avg_z_recomputed"] = round((ma - mb) / se_avg, 2)
    cmp_.append(row)
R["mamba_vs_pythia"] = cmp_

# 초록 주장: Mamba-3B가 Pythia-3B보다 평균 4점 높고 Pythia-7B를 넘는다
R["claim_4pts_vs_pythia_2.8B"] = round(T["Mamba-2.8B"][7] - T["Pythia-2.8B"][7], 1)
R["claim_vs_pythia_6.9B"] = round(T["Mamba-2.8B"][7] - T["Pythia-6.9B"][7], 1)
R["mamba_2.8B_vs_GPT-J-6B"] = round(T["Mamba-2.8B"][7] - T["GPT-J-6B"][7], 1)
json.dump(R, open("table3_results.json", "w"), ensure_ascii=False, indent=1)
print("avg max diff", R["average_max_abs_diff"], [m for m, a in avg.items() if a["abs_diff"] > 0.1])
print("misses", R["best_in_class_misses"])
for r in cmp_:
    print(r["mamba"], "vs", r["pythia"], "avg_diff", r["avg_diff_reported"], r["avg_diff_recomputed"], "z", r["avg_z_recomputed"], {c: x["z"] for c, x in r["cols"].items()})
print(R["claim_4pts_vs_pythia_2.8B"], R["claim_vs_pythia_6.9B"], R["mamba_2.8B_vs_GPT-J-6B"])
