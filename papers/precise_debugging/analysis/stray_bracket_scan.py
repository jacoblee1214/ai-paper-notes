"""Kimi-K2.6 출력 첫 줄에 낀 ']' 한 줄을 모든 모델의 점수 파일에서 찾고, 그 줄을 빼고 정밀도를 다시 셉니다.

점수 파일의 unmatched_pred(또는 pred_block)에 '1번 줄 Add, 내용 ]'가 있으면 감지합니다.
실행: python3 -I analysis/stray_bracket_scan.py   (저장소 루트 기준 precise_debugging/에서)
"""
import json, glob, os, re, collections
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
res = {}
corr = {}
for f in sorted(glob.glob(os.path.join(ROOT, "data/results/*/eval_results/*_scores.json"))):
    m = re.match(r"(.+)_on_(.+?)_(pdb_single_hard|pdb_single|pdb_multi)_round_1_scores\.json", os.path.basename(f))
    model, bench, tag = m.groups()
    d = json.load(open(f))["Symbolic block scores"]
    n = hit = 0
    for tid, sc in d.items():
        if "matched_blocks" not in sc:
            continue
        n += 1
        found = False
        for ln, e in sc["unmatched_pred"].items():
            if ln.strip() == "1" and e.get("type") == "Add" and e.get("modified", "").strip() == "]":
                found = True
        for bid, mb in sc["matched_blocks"].items():
            blk = mb.get("pred_block", mb)
            for ln, e in blk.get("diff", {}).items():
                if ln.strip().startswith("1") and ln.strip().split()[0] == "1" and e.get("type") == "Add" and e.get("modified", "").strip() == "]":
                    found = True
        if found:
            hit += 1
            if model == "kimi-k2.6" and tag == "pdb_single_hard":
                corr[(bench, tid)] = True
    res[f"{model}|{bench}|{tag}"] = [hit, n]
nz = {k: v for k, v in res.items() if v[0] > 0}
print("files with stray ']' first-line Add:", json.dumps(nz, indent=1))
# 정밀도 보정: ']' 줄을 예측 편집 수에서 뺀다
it = pd.read_parquet(os.path.join(ROOT, "data/items.parquet"))
k = it[(it["model"] == "kimi-k2.6") & (it["set"] == "single_hard")].copy()
k["hit"] = [(b, t) in corr for b, t in zip(k["bench"], k["task_id"])]
k["n_pred_fix"] = k["n_pred"] - k["hit"].astype(int)
k["prec_fix"] = [min(c / n, 1.0) if n > 0 else 0.0 for c, n in zip(k["credit"], k["n_pred_fix"])]
out = {"hits": int(k["hit"].sum()), "n": int(len(k)),
       "prec_reported": float(k["prec"].mean() * 100), "prec_without_bracket_line": float(k["prec_fix"].mean() * 100),
       "unit_reported": float(k["unit"].mean() * 100),
       "unit_hit": float(k[k["hit"]]["unit"].mean() * 100), "unit_nonhit": float(k[~k["hit"]]["unit"].mean() * 100),
       "unit_if_hit_like_nonhit": float((k[~k["hit"]]["unit"].sum() + k["hit"].sum() * k[~k["hit"]]["unit"].mean()) / len(k) * 100),
       "rec_hit": float(k[k["hit"]]["rec"].mean() * 100), "rec_nonhit": float(k[~k["hit"]]["rec"].mean() * 100)}
print(json.dumps(out, indent=1))
json.dump({"scan": res, "kimi_k26_correction": out}, open(os.path.join(ROOT, "analysis/stray_bracket_results.json"), "w"), indent=1)
