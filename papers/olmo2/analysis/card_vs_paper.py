"""표 6과 모델 카드(allenai/OLMo-2-0325-32B README의 평가 표)의 같은 모델 행을 칸 단위로 대조한다.
카드의 열 순서는 Average, ARC/C, HSwag, WinoG, MMLU, DROP, NQ, AGIEval, GSM8k, MMLUPro, TriviaQA이고
표 6은 MMLU, ARC_C, HS, WG, NQ, DROP, AGI, GSM8K, MMLU_PRO, TQA 순서라 이름으로 맞춘다.
실행: python3 analysis/card_vs_paper.py (olmo2 폴더 안에서). 결과: analysis/card_vs_paper_results.json
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import olmo2_tables as T  # noqa: E402

card_cols = ["ARC_C", "HS", "WG", "MMLU", "DROP", "NQ", "AGI", "GSM8K", "MMLU_PRO", "TQA"]
name_map = {
    "Llama-2-13B": "Llama 2 13B", "Mistral-7B-v0.3": "Mistral 7B", "Llama-3.1-8B": "Llama 3.1 8B", "Mistral-Nemo-12B": "Mistral Nemo 12B",
    "Qwen-2.5-7B": "Qwen 2.5 7B", "Gemma-2-9B": "Gemma 2 9B", "Mistral-Small-24B": "Mistral Small 24B", "Gemma-2-27B": "Gemma 2 27B",
    "Qwen-2.5-14B": "Qwen 2.5 14B", "Qwen-2.5-32B": "Qwen 2.5 32B", "StableLM-2-12B": "StableLM 2 12B", "Zamba-2-7B": "Zamba 2 7B",
    "Amber-7B": "Amber 7B", "OLMo-7B": "OLMo 7B", "MAP-Neo-7B": "MAP Neo 7B", "OLMo-0424-7B": "OLMo 7B 0424", "DCLM-7B": "DCLM 7B",
    "OLMo-2-1124-7B": "OLMo 2 7B", "OLMo-2-1124-13B": "OLMo 2 13B", "**OLMo-2-0325-32B**": "OLMo 2 32B",
}
paper = {n: (a, f, dict(zip(T.T6_COLS, v))) for n, a, f, v in T.T6}
rows = {}
for line in open(os.path.join(ROOT, "data", "hf", "OLMo-2-0325-32B_README.md"), encoding="utf-8"):
    if not line.startswith("|"):
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if cells[0] in name_map and len(cells) == 13:
        try:
            avg = float(cells[2])
            vals = dict(zip(card_cols, [float(x) for x in cells[3:13]]))
        except ValueError:
            continue
        rows[name_map[cells[0]]] = (cells[1], avg, vals)

out = {"n_models_matched": len(rows), "avg_diffs": [], "cell_diffs": [], "flops_text": {}}
n_cells = 0
for name, (fl, avg, vals) in rows.items():
    pa, pf, pv = paper[name]
    if abs(pa - avg) > 0.05:
        out["avg_diffs"].append({"model": name, "paper_avg": pa, "card_avg": avg})
    for c in card_cols:
        n_cells += 1
        if abs(pv[c] - vals[c]) > 0.05:
            out["cell_diffs"].append({"model": name, "col": c, "paper": pv[c], "card": vals[c]})
    out["flops_text"][name] = {"paper_e23": pf, "card": fl}
out["n_cells_compared"] = n_cells
with open(os.path.join(HERE, "card_vs_paper_results.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("n_models_matched", "n_cells_compared", "avg_diffs", "cell_diffs")}, ensure_ascii=False, indent=1))
print({k: v for k, v in out["flops_text"].items() if k in ("Qwen 2.5 32B", "OLMo 7B 0424", "Qwen 2.5 14B")})
