"""digitize_appx_figs_results.json의 곡선으로 AIME(그림 12, 13), TTRL·1-shot(그림 15), 복합 보상(그림 16)의 증분을 문항 수 단위로 바꾼다. 난수 없음.

증분 = (원곡선의 마지막 20% 단계 평균) - (처음 1/30 단계 평균). 원곡선(불투명도 0.2)이 있으면 그것을, 없으면 평활 곡선을 쓴다.
잡음(SE): 원곡선 - 평활 곡선의 표준편차 s를 단계 사이 독립 잡음으로 보고, 두 평균(길이 n1, n2)의 차의 표준오차 = s * sqrt(1/n1 + 1/n2). 이 값은 평가 표본(문항 x 8 표본)의 우연 변동만 담는다.
문항 수 환산: avg@8 한 문항의 무게는 AIME 30문항 3.33점, AMC 83문항 1.2점(`eval_checkpoint.py`의 AMC-TTT 83문항, 03 §9.3), MATH-500 0.2점(문항 하나가 전부 0에서 전부 1로 바뀔 때). 증분을 이 무게로 나눈 값이 "문항 환산".
복합 보상(그림 16): 복합 보상(실선) 대 원 보상(파선)의 마지막 20% 단계 평균 차이.
결과는 appx_figs_analysis_results.json. 실행: python -I analysis/appx_figs_analysis.py (numpy)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = json.load(open(HERE / "digitize_appx_figs_results.json"))
W = {"AIME24": 100 / 30, "AIME25": 100 / 30, "AMC": 100 / 83, "MATH-500": 100 / 500}


def gain(d):
    t = d.get("raw") or d.get("smooth")
    g = (t["mean_last20pct"] - t["mean_first10"]) * 100
    s = d.get("raw_minus_smooth_std")
    n = t["n"]
    n1, n2 = max(2, n // 30), max(2, n // 5)
    se = None if s is None else s * 100 * np.sqrt(1 / n1 + 1 / n2)
    return g, se, t["n"], t["last_step"]


out = {"aime": [], "fig15": [], "fig16": []}
for key, v in R.items():
    if key.startswith(("Fig12", "Fig13")):
        bench = "AIME24" if "AIME24" in key else "AIME25"
        model = key.split(" ", 1)[1].rsplit(" ", 1)[0]
        for rw, d in v["series"].items():
            g, se, n, last = gain(d)
            out["aime"].append({"fig": key.split()[0], "model": model, "bench": bench, "reward": rw, "gain_points": round(g, 2), "se_points": None if se is None else round(float(se), 2),
                                "gain_problems": round(g / W[bench], 2), "n_points": n, "last_step": last})
    elif key.startswith("Fig15"):
        bench = "MATH-500" if "MATH" in key else "AMC"
        method = "TTRL" if "TTRL" in key else "1-shot"
        for model, d in v["series"].items():
            g, se, n, last = gain(d)
            out["fig15"].append({"method": method, "bench": bench, "model": model, "gain_points": round(g, 2), "se_points": None if se is None else round(float(se), 2),
                                 "gain_problems": round(g / W[bench], 1), "start": d["raw"]["mean_first10"] if "raw" in d else d["smooth"]["mean_first10"], "end": (d.get("raw") or d["smooth"])["mean_last20pct"]})
    elif key.startswith("Fig16"):
        bench = "MATH-500" if "MATH" in key else "AMC"
        rw = key.split()[1]
        for model, d in v["series"].items():
            c, o = d["compound"], d["original"]
            last = lambda t: t["mean_last20pct"]
            out["fig16"].append({"reward": rw, "bench": bench, "model": model, "compound_end": last(c), "original_end": last(o), "diff_points": round((last(c) - last(o)) * 100, 1),
                                 "diff_problems": round((last(c) - last(o)) * 100 / W[bench], 1), "compound_start": c["mean_first10"], "original_start": o["mean_first10"]})
A = out["aime"]
QWEN = ("Qwen",)
out["summary"] = {
    "aime_qwen_math_7b": {f"{r['bench']} {r['reward']}": (r["gain_points"], r["gain_problems"]) for r in A if r["model"] == "Qwen2.5-Math-7B"},
    "aime_cells_total": len(A),
    "aime_qwen_cells_gain_ge_1problem": {b: sum(1 for r in A if r["bench"] == b and r["model"].startswith("Qwen") and r["gain_problems"] >= 1.0) for b in ("AIME24", "AIME25")},
    "aime_qwen_cells_total": {b: sum(1 for r in A if r["bench"] == b and r["model"].startswith("Qwen")) for b in ("AIME24", "AIME25")},
    "aime_nonqwen_cells_gain_ge_1problem": {b: sum(1 for r in A if r["bench"] == b and not r["model"].startswith("Qwen") and r["gain_problems"] >= 1.0) for b in ("AIME24", "AIME25")},
    "aime_nonqwen_cells_total": {b: sum(1 for r in A if r["bench"] == b and not r["model"].startswith("Qwen")) for b in ("AIME24", "AIME25")},
    "aime_random_reward_gains": {f"{r['model']} {r['bench']}": (r["gain_points"], r["gain_problems"]) for r in A if r["reward"] == "random" and (r["model"].startswith("Qwen"))},
}
json.dump(out, open(HERE / "appx_figs_analysis_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out["summary"], ensure_ascii=False, indent=0))
for r in A:
    if r["model"].startswith("Qwen"):
        print(r["fig"], r["model"], r["bench"], r["reward"], r["gain_points"], r["se_points"], r["gain_problems"], r["n_points"], r["last_step"])
for r in out["fig15"]:
    print(r)
for r in out["fig16"]:
    print(r)
