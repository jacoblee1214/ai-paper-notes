"""표 재계산과 표본 오차 검정: 표 2, 3, 4, 11, 18, 20과 요약문 수치("16%", "13.5%", "12%", "40배").
논문에는 문항별 결과·시드·표준오차가 없다. 그래서
  (a) 벤치마크 표준 문항 수 n으로 Wilson 구간과 두 비율 z 검정(문항을 독립으로 보는 비짝지음 -> 짝지은 검정보다 보수적),
  (b) 짝지은 불일치율 d를 가정한 MDE
를 쓴다. n은 공개 표준 크기(기억 기반, 공식 데이터 카드 미대조): MMLU test 14042, HellaSwag val 10042,
Winogrande val 1267, ARC-C test 1172, GSM8K test 1319, TruthfulQA 817, HumanEval 164, MBPP 500, PIQA val 1838.
실행: python3 -I table_check.py -> table_check_results.json (analysis/ 안에서)"""
import json, math
from scipy.stats import norm, binomtest

N = {"mmlu": 14042, "hellaswag": 10042, "winogrande": 1267, "arc_c": 1172, "gsm8k": 1319, "truthfulqa": 817,
     "humaneval": 164, "mbpp": 500, "piqa": 1838}
OUT = {"assumed_n": N}


def wilson(p, n, z=1.96):
    p = p / 100
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def z2(p1, p2, n1, n2):
    a, b = p1 / 100, p2 / 100
    pp = (a * n1 + b * n2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (a - b) / se
    return z, 2 * (1 - norm.cdf(abs(z)))


def paired_p(delta, p, n, d):
    """짝지은: 불일치율 d(두 모델이 서로 다르게 맞히는 문항 비율), 차이 delta(%p). SE = sqrt(d/n)."""
    se = math.sqrt(d / n)
    z = (delta / 100) / se
    return 2 * (1 - norm.cdf(abs(z)))


def mde_paired(n, d, z=1.96 + 0.84):
    return 100 * z * math.sqrt(d / n)


def mde_unpaired(p, n):
    return 100 * (1.96 + 0.84) * math.sqrt(2 * (p / 100) * (1 - p / 100) / n)


def cmp(name, a, b, bench, d_list=(0.1, 0.2, 0.3)):
    n = N[bench]
    z, p = z2(a, b, n, n)
    return {"cmp": name, "bench": bench, "a": a, "b": b, "diff_pp": round(a - b, 2),
            "unpaired_p": float(f"{p:.3g}"),
            "paired_p": {str(d): float(f"{paired_p(a - b, (a + b) / 2, n, d):.3g}") for d in d_list}}


rows = []
# 표 2 (8B): Minitron 8B 대 공개 모델
M8 = {"winogrande": 79.0, "arc_c": 52.6, "mmlu": 63.8, "hellaswag": 80.7, "gsm8k": 51.3, "truthfulqa": 42.6, "mbpp": 35.2, "humaneval": 31.6}
T2 = {"Llama-3 8B": {"winogrande": 77.6, "arc_c": 57.8, "mmlu": 65.3, "hellaswag": 82.1, "gsm8k": 50.3, "truthfulqa": 43.9, "mbpp": 42.4, "humaneval": 28.1},
      "Mistral 7B": {"winogrande": 78.5, "arc_c": 60.3, "mmlu": 64.1, "hellaswag": 83.2, "gsm8k": 37, "truthfulqa": 42.6, "mbpp": 38.8, "humaneval": 28.7},
      "Gemma 7B": {"winogrande": 78, "arc_c": 61, "mmlu": 64, "hellaswag": 82, "gsm8k": 50, "truthfulqa": 45, "mbpp": 39, "humaneval": 32},
      "Nemotron-3 8B": {"winogrande": 75.9, "arc_c": 52.8, "mmlu": 54.7, "hellaswag": 78.5, "gsm8k": 24.0, "truthfulqa": 36.5, "mbpp": 27.04, "humaneval": 20.7},
      "Nemotron-4 15B": {"winogrande": 83.6, "arc_c": 58.8, "mmlu": 66.6, "hellaswag": 84.6, "gsm8k": 48.5, "truthfulqa": 40.7, "mbpp": 38, "humaneval": 35.4}}
t2 = []
for m, d in T2.items():
    for b, v in d.items():
        t2.append(cmp(f"Minitron 8B vs {m}", M8[b], v, b))
OUT["table2"] = t2


def classify(r):
    pu, p2 = r["unpaired_p"], r["paired_p"]["0.2"]
    if pu < 0.05:
        return "유의(비짝지음도)"
    if p2 < 0.05:
        return "짝지음 d=0.2에서만 유의"
    return "구분 불가"
for r in t2:
    r["class"] = classify(r)
OUT["table2_summary"] = {m: {c: sum(1 for r in t2 if r["cmp"].endswith(m) and r["class"] == c) for c in ("유의(비짝지음도)", "짝지음 d=0.2에서만 유의", "구분 불가")} for m in T2}
# "perform on par with Mistral, Gemma, Llama-3 8B"의 MMLU만 별도
OUT["table2_mmlu_on_par"] = [r for r in t2 if r["bench"] == "mmlu"]

# 표 3 (4B)
M4 = {"winogrande": 74.0, "arc_c": 50.9, "mmlu": 58.6, "hellaswag": 75.0, "gsm8k": 24.1, "truthfulqa": 42.9, "mbpp": 28.2, "humaneval": 23.3}
T3 = {"Phi-2": {"winogrande": 74, "arc_c": 61, "mmlu": 57.5, "hellaswag": 75.2, "gsm8k": 55, "truthfulqa": 44, "mbpp": 47, "humaneval": 50},
      "Gemma 2B": {"winogrande": 67, "arc_c": 48, "mmlu": 42, "hellaswag": 72, "gsm8k": 18, "truthfulqa": 33, "mbpp": 29, "humaneval": 24},
      "Gemma2 2.6B": {"winogrande": 70.9, "arc_c": 55.4, "mmlu": 51.3, "hellaswag": 73.0, "gsm8k": 23.9, "mbpp": 29.6, "humaneval": 17.7}}
t3 = []
for m, d in T3.items():
    for b, v in d.items():
        t3.append(cmp(f"Minitron 4B vs {m}", M4[b], v, b))
for r in t3:
    r["class"] = classify(r)
OUT["table3"] = t3
OUT["table3_vs_phi2_summary"] = [(r["bench"], r["diff_pp"], r["class"]) for r in t3 if "Phi-2" in r["cmp"]]

# 표 4 (가지치기 baseline) - 차이가 크므로 최소 격차만
t4 = []
for m, v in (("LLM-Pruner", 25.2), ("SliceGPT", 37.1), ("LaCo", 45.9), ("ShortGPT", 54.7)):
    t4.append(cmp(f"8B MMLU Minitron vs {m}", 63.8, v, "mmlu"))
for m, v in (("LLM-Pruner", 23.33), ("SliceGPT", 28.92), ("LaCo", 26.45), ("ShortGPT", 43.96), ("Sheared LLaMa", 26.4)):
    t4.append(cmp(f"4B MMLU Minitron vs {m}", 58.6, v, "mmlu"))
OUT["table4_mmlu"] = t4
OUT["table4_note"] = "표 4의 비교 대상은 크기가 다름: 깊이 가지치기 baseline은 9.8B(비임베딩 9.5B)이고 Minitron 8B는 8.3B(6.2B). Sheared LLaMA 4B열은 2.7B."

# 표 11 (4B 학습 전략): MMLU, HellaSwag. 지표·shot 수 미기재
T11 = {"RandInit150B": (46.22, 24.36), "RandInit400B": (48.23, 26.24), "Pruned150B": (50.85, 24.57),
       "PrunedDistill15B_100B": (51.04, 37.81), "PrunedDistill8B_100B": (52.04, 42.45)}
t11 = []
for a, b in (("PrunedDistill15B_100B", "RandInit150B"), ("PrunedDistill15B_100B", "Pruned150B"), ("PrunedDistill8B_100B", "PrunedDistill15B_100B"),
             ("PrunedDistill8B_100B", "RandInit400B"), ("PrunedDistill8B_100B", "RandInit150B")):
    for i, bench in ((0, "hellaswag"), (1, "mmlu")):
        t11.append(cmp(f"{a} vs {b}", T11[a][i], T11[b][i], bench))
OUT["table11"] = t11
# MMLU 무작위 수준(25%)과의 거리
OUT["table11_mmlu_vs_chance"] = {k: {"mmlu": v[1], "z_vs_25": round((v[1] - 25) / (100 * math.sqrt(.25 * .75 / N["mmlu"])), 2)} for k, v in T11.items()}
# 요약문의 수치 대응
OUT["headline_mmlu"] = {
    "Table11 8B-pruned-distill 42.45 - RandInit400B 26.24 (pp)": round(42.45 - 26.24, 2),
    "Table11 8B-pruned-distill 42.45 - RandInit150B 24.36 (pp)": round(42.45 - 24.36, 2),
    "Table11 15B-pruned-distill 37.81 - RandInit150B (pp), 캡션 '13.5%'": round(37.81 - 24.36, 2),
    "Table11 hellaswag 51.04-46.22 (pp), 캡션 '4.8%'": round(51.04 - 46.22, 2),
    "Table11 one-shot vs iterative: 42.45/37.81 - 1 (상대 %), 본문 '12%'": round(100 * (42.45 / 37.81 - 1), 1),
    "Table11 one-shot vs iterative: 42.45 - 37.81 (pp)": round(42.45 - 37.81, 2),
    "Table2 MMLU 63.8 - Nemotron-3 8B 54.7 (pp), 그림 1 '9% better'": round(63.8 - 54.7, 2),
    "Table2 MMLU 63.8 / 54.7 - 1 (상대 %)": round(100 * (63.8 / 54.7 - 1), 1),
    "Table3 MMLU 58.6 - Gemma 2B 42 (pp)": round(58.6 - 42, 2),
    "Table3 MMLU 58.6 / 42 - 1 (상대 %)": round(100 * (58.6 / 42 - 1), 1),
    "Table3 MMLU 58.6 - Gemma2 51.3 (pp)": round(58.6 - 51.3, 2),
}

# 표 18 (L_is 유무)와 표 20 (단일 대 다단계)
def tri(name, a, b, bench):
    return cmp(name, a, b, bench)
OUT["table18"] = [tri("Llogits+Lis 18.9B vs Llogits 18.9B", 58.0, 58.3, "mmlu"), tri("same", 73.6, 73.8, "hellaswag"), tri("same", 26.8, 26.2, "humaneval"),
                  tri("Llogits 94B vs 18.9B", 62.8, 58.3, "mmlu"), tri("same", 79.7, 73.8, "hellaswag"), tri("same", 30.4, 26.2, "humaneval")]
OUT["table20"] = [tri("Phase1+2(113B) vs Phase2(94B)", 54.7, 61.9, "mmlu"), tri("same", 80.3, 80.1, "hellaswag"), tri("same", 77.2, 76.7, "piqa"), tri("same", 25.6, 30.5, "humaneval")]
OUT["mde_pp"] = {b: {"paired_d0.1": round(mde_paired(n, 0.1), 2), "paired_d0.2": round(mde_paired(n, 0.2), 2), "paired_d0.3": round(mde_paired(n, 0.3), 2)} for b, n in N.items()}
OUT["wilson_95_at_reported"] = {"MMLU 63.8": wilson(63.8, N["mmlu"]), "HellaSwag 80.7": wilson(80.7, N["hellaswag"]), "HumanEval 31.6": wilson(31.6, N["humaneval"]),
                                "GSM8K 51.3": wilson(51.3, N["gsm8k"]), "ARC-C 52.6": wilson(52.6, N["arc_c"]), "Winogrande 79.0": wilson(79.0, N["winogrande"])}
OUT["wilson_95_at_reported"] = {k: [round(x, 2) for x in v] for k, v in OUT["wilson_95_at_reported"].items()}

# Holm 보정: 표 2 Minitron 8B 대 Llama-3 8B 8개 벤치마크(비짝지음 p)
def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [0] * m; run = 0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj
l3 = [r for r in t2 if r["cmp"].endswith("Llama-3 8B")]
adj = holm([r["unpaired_p"] for r in l3])
OUT["table2_vs_llama3_holm"] = [{"bench": r["bench"], "diff_pp": r["diff_pp"], "p": r["unpaired_p"], "holm_p": round(a, 4)} for r, a in zip(l3, adj)]

# 요약문 "16%"에 대한 가능한 해석 표
# 점검: 표 11 iso-compute와 표 3의 같은 토큰 예산 차이
OUT["table11_vs_table3_same_budget"] = {"Table3 Minitron 4B (94B tokens) MMLU": 58.6, "Table11 4B prune-from-8B (100B) MMLU": 42.45,
                                        "gap_pp": round(58.6 - 42.45, 2), "Table3 hellaswag(10, acc_norm)": 75.0, "Table11 hellaswag": 52.04,
                                        "note": "표 11은 사전 CT 체크포인트 기준 ablation이고 shot 수·지표 미기재. 같은 토큰 수에서 최종 모델이 MMLU 16pp 높음"}
json.dump(OUT, open("table_check_results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: OUT[k] for k in ("table2_summary", "table2_mmlu_on_par", "table3_vs_phi2_summary", "headline_mmlu", "table11", "table11_mmlu_vs_chance", "table18", "table20", "mde_pp", "wilson_95_at_reported", "table2_vs_llama3_holm")}, indent=0, ensure_ascii=False))
