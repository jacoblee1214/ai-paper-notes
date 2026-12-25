"""공식 학습 스크립트(launch_scripts/train_multitask_model.py, 커밋 793fa38)의 혼합 규칙으로 표 7 표집률을 다시 계산한다.

규칙(코드 olmo/data/__init__.py 150-181행): 묶음(demo 0.15, aux 0.50, pointing 0.35) 안에서 sqrt(데이터셋 크기)에 비례하고,
튜플 (이름, N)은 크기를 N으로 대체한다. 크기는 표 7의 이미지 수로 대신했다(코드는 len(dataset), 이미지별 묶음).
실행: python3 -I analysis/mixture_check.py -> analysis/mixture_results.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tables import T7  # noqa: E402

by = {r[0]: r for r in T7}
img = lambda n: by[n][3]  # noqa: E731
aux_core = {n: img(n) for n in ["VQA v2.0", "TextVQA", "OK-VQA", "ChartQA", "DocVQA", "InfographicVQA", "AI2D", "A-OKVQA",
                                "AndroidControl", "ScienceQA", "TabWMP", "ST-VQA", "TallyQA", "Docs-Charts", "Docs-Tables",
                                "Docs-Other", "Docs-Diagrams"]}
aux_core.update({"DVQA": 10_000, "FigureQA": 10_000, "PlotQA": 20_000})  # 코드의 (이름, N) 감량


def rates(group, share):
    tot = sum(math.sqrt(v) for v in group.values())
    return {k: 100 * share * math.sqrt(v) / tot for k, v in group.items()}


res = {}
no_clocks = rates(aux_core, 0.50)
with_clocks = rates({**aux_core, "Clocks": 250_000}, 0.50)  # 코드에서 주석 처리된 줄: ("clocks", 250000)
docs = ["Docs-Charts", "Docs-Tables", "Docs-Other", "Docs-Diagrams"]
res["aux_docs"] = {k: {"table7": by[k][2], "code_no_clocks": round(no_clocks[k], 2), "code_with_clocks_250k": round(with_clocks[k], 2)} for k in docs}
res["aux_docs_max_abs_diff_no_clocks"] = round(max(abs(no_clocks[k] - by[k][2]) for k in docs), 2)
res["aux_docs_max_abs_diff_with_clocks"] = round(max(abs(with_clocks[k] - by[k][2]) for k in docs), 2)
res["aux_others"] = {k: {"table7": by[k][2], "code_no_clocks": round(no_clocks[k], 2)} for k in aux_core if k not in docs}
res["clocks_if_included_250k"] = round(with_clocks["Clocks"], 2)
res["table7_clocks"] = by["Clocks"][2]
demo = rates({"AskModelAnything": img("AskModelAnything"), "Cap": 50_000, "CapQA": img("CapQA"), "PointQA": img("PointQA")}, 0.15)
res["demo"] = {k: {"table7": by[k][2], "code": round(v, 2)} for k, v in demo.items()}
res["demo_sum_table7"] = round(sum(by[k][2] for k in demo), 1)
res["pointing_sum_table7_points_plus_count"] = round(by["Points"][2] + by["Count"][2], 1)
res["aux_sum_table7_with_clocks"] = round(sum(r[2] for r in T7 if r[1] == "acad") + sum(by[k][2] for k in docs) + by["Clocks"][2], 1)
res["note"] = "Table 7 sums by code groups: demo 15.1, pointing 35.0, aux 50.0 (only if Clocks is counted in aux)."
with open(os.path.join(HERE, "mixture_results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("aux_docs", "aux_docs_max_abs_diff_no_clocks", "aux_docs_max_abs_diff_with_clocks",
                                       "demo", "demo_sum_table7", "pointing_sum_table7_points_plus_count",
                                       "aux_sum_table7_with_clocks", "clocks_if_included_250k")}, ensure_ascii=False, indent=1))
