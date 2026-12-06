"""그림 8(환경별 누적 성공률 곡선, 모델 8개)의 마지막 점을 PDF 벡터 좌표에서 읽어 표 1의 SR과 대조한다.
SR이 t_max 시점의 누적 성공률 P_tmax와 같은지(표 1의 SR 정의) 확인하는 점검. 입력: ../paper/paper.pdf 21쪽. pymupdf 필요.
실행: python3 -I analysis/extract_fig8.py"""
import itertools, json, sys
from pathlib import Path
import pymupdf
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table_data as D

page = pymupdf.open(HERE.parent / "paper" / "paper.pdf")[20]
Y0, Y1 = 183.4, 87.21  # 0.0, 1.0 눈금
def val(y): return (Y0 - y) / (Y0 - Y1)
panels = {20: "BlocksWorld", 30: "FrozenLake", 60: "AlfWorld", 15: "WebShop"}
series = {}  # (환경, 색) -> 곡선
panel_x = []
for d in page.get_drawings():
    if d["type"] == "s" and d.get("fill") is None and len(d["items"]) in (15, 20, 30, 60):
        pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
        panel_x.append((round(d["rect"].x0, 1), len(d["items"]), tuple(round(c, 2) for c in d["color"]), [val(p.y) for p in pts]))
xs = sorted({p[0] for p in panel_x})
env_by_x = dict(zip(xs, ["BlocksWorld", "FrozenLake", "Sudoku", "AlfWorld", "WebShop"]))  # 패널 순서(왼쪽부터)
colors = sorted({p[2] for p in panel_x})
final = {}
for x0, n, col, vals in panel_x:
    final[(env_by_x[x0], col)] = vals[-1]
models = ["Gemini 2.5 Pro", "Llama-3.3-70B-Instruct", "Mistral-7B-Instruct", "Phi-4", "Phi-4-reasoning",
          "Qwen3-30B-A3B-Instruct", "Qwen3-30B-A3B-Thinking", "Qwen3-4B-Instruct"]
T1 = D.parse(D.T1, 10); idx = {m: i for i, m in enumerate(D.MODELS)}
def sr(m, e): return T1[idx[m]][2 * D.ENVS.index(e)] / 100
best = None
for perm in itertools.permutations(models):
    err = 0.0
    for c, m in zip(colors, perm):
        for e in D.ENVS:
            err += abs(final[(e, c)] - sr(m, e))
    if best is None or err < best[0]: best = (err, perm)
err, perm = best
rows = {}
for c, m in zip(colors, perm):
    rows[m] = {e: [round(final[(e, c)], 3), sr(m, e)] for e in D.ENVS}
maxerr = max(abs(a - b) for r in rows.values() for a, b in r.values())
mism = [(m, e, a, b) for m, r in rows.items() for e, (a, b) in r.items() if abs(a - b) > 0.006]
res = {"colors": [list(c) for c in colors], "assignment_by_best_match": dict(zip(map(str, colors), perm)),
       "total_abs_error_sum_over_40_cells": round(err, 3), "max_abs_error_one_cell": round(maxerr, 4),
       "cells_with_error_gt_0.006": mism, "final_P_vs_SR_table1": rows}
Path(__file__).with_name("extract_fig8_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "final_P_vs_SR_table1"}, ensure_ascii=False, indent=1))
