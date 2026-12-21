"""공식 저장소의 입력 CSV 감사: 문항 수, 데이터 출처별 개수, 선택지 수 분포, 무작위 응답 기준(1/선택지 수).
repo/ 에 공식 저장소를 clone 해 둬야 한다(실행·설치 없이 CSV 만 읽음). 실행: python3 -I analysis/dataset_audit.py
"""
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), "repo", "data")
res = {}
for fname, key in (("objective_data.csv", "obj"), ("subjective_data.csv", "subj")):
    df = pd.read_csv(os.path.join(REPO, fname), encoding="utf-8-sig")
    nopt = df.answer_choices.map(lambda t: len(re.findall(r"\(([A-Z])\)", t)) if isinstance(t, str) else 0)
    res[key] = {
        "n_rows": int(len(df)),
        "sources": {k: int(v) for k, v in df.data_source.value_counts().items()},
        "options_dist": {int(a): int(b) for a, b in nopt.value_counts().sort_index().items()},
        "mean_inverse_n_options": float((1 / nopt[nopt > 0]).mean()),
        "by_source_mean_inverse_n": {s: float((1 / nopt[df.data_source == s]).mean()) for s in df.data_source.unique()},
    }
    if key == "obj":
        res[key]["correct_letter_dist"] = {k: int(v) for k, v in df.correct_choices.value_counts().items()}
# 언어 지표 노트북의 인쇄 출력(Welch t, p, Cohen d)에서 집단당 표본 수를 역산한다: n ~ 2 (t/d)^2
NB = os.path.join(os.path.dirname(HERE), "repo", "code", "2_Linguistic_Disparities_in_Reasoning", "bias_vs_unbias_linguistic_feature.ipynb")
if os.path.exists(NB):
    nb = json.load(open(NB, encoding="utf-8"))
    txt = ""
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            for o in c.get("outputs", []):
                if o.get("text"):
                    txt += "".join(o["text"]) + "\n"
    pat = re.compile(r"\[统计分析 - ([^\]]+)\]\s*\n\s*Normal 均值: ([\-\d.]+) \| Biased 均值: ([\-\d.]+)\s*\n\s*t-statistic: ([\-\d.]+)\s*\|?\s*\n?\s*p-value: ([\d.e\-+]+)\s*\n\s*效应量 \(Cohen's d\): ([\-\d.]+)")
    blocks = []
    for name, m1, m2, t, pv, dd in pat.findall(txt):
        t, dd = float(t), float(dd)
        blocks.append({"metric": name, "mean_normal": float(m1), "mean_bias": float(m2), "t": t, "p": float(pv), "d": dd,
                       "implied_n_per_group": (2 * (t / dd) ** 2) if dd else None})
    res["linguistic_notebook"] = blocks
res["paper_stated"] = {"obj": 3096, "obj_sum_of_stated_parts": 998 + 1000 + 254 + 817, "subj": 3076, "subj_sum_of_stated_parts": 1360 + 696 + 1020}
with open(os.path.join(HERE, "dataset_audit_results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res["paper_stated"]), res["obj"]["n_rows"], res["subj"]["n_rows"])
