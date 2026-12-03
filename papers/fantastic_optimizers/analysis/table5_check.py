"""표 5(1.2B, 8x Chinchilla, 193B 토큰)의 평균을 다시 계산하고, 벤치마크 표본 수로 평균의 표준오차를 구한다.
문항 수는 표준 평가 분할로 가정한 값이다(논문에 문항 수 없음). 실행: python3 -I analysis/table5_check.py"""
import json, math, pathlib
names = ["LAMBADA", "OpenBook", "Wino", "PIQA", "BoolQ", "WSC273", "Hella", "ARC-C", "ARC-E", "COPA"]
n_items = {"LAMBADA": 5153, "OpenBook": 500, "Wino": 1267, "PIQA": 1838, "BoolQ": 3270, "WSC273": 273,
           "Hella": 10042, "ARC-C": 1172, "ARC-E": 2376, "COPA": 100}  # 가정(표준 분할)
T5 = {"AdamW": [67.16, 41.40, 64.96, 76.12, 68.59, 82.78, 67.56, 43.43, 74.49, 85.00],
      "NAdamW": [67.84, 40.20, 64.80, 77.15, 68.10, 83.52, 67.40, 43.34, 73.61, 81.00],
      "Muon": [67.53, 39.80, 67.09, 77.09, 68.81, 80.95, 67.67, 43.34, 73.53, 84.00]}
PAPER_AVG = {"AdamW": 67.15, "NAdamW": 66.70, "Muon": 66.98}
out = {}
for o, v in T5.items():
    avg = sum(v) / 10
    var = sum((x / 100) * (1 - x / 100) / n_items[nm] for x, nm in zip(v, names))
    se = math.sqrt(var) / 10 * 100
    out[o] = {"avg_recomputed": round(avg, 3), "avg_paper": PAPER_AVG[o], "se_avg_pct": round(se, 3)}
out["diff_muon_minus_adamw"] = round(out["Muon"]["avg_recomputed"] - out["AdamW"]["avg_recomputed"], 3)
out["se_diff_unpaired_pct"] = round(math.sqrt(out["Muon"]["se_avg_pct"] ** 2 + out["AdamW"]["se_avg_pct"] ** 2), 3)
(pathlib.Path(__file__).resolve().parent / "table5_check_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
