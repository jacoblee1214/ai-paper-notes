"""정밀도가 버그 수 k에 따라 오르는 이유 점검: 신용 상한이 k*(1+eps)로 커지는지, 같은 크기의 큰 편집에서 k별 정밀도를 비교.
입력 data/items.parquet. 출력 analysis/cap_results.json. (Single 5751문항, 13모델)"""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
df = pd.read_parquet(os.path.join(ROOT, "data/items.parquet"))
ids = set(json.load(open(os.path.join(ROOT, "data/results/task_ids/pdb_single_bigcodebench.json")))) | \
      set(json.load(open(os.path.join(ROOT, "data/results/task_ids/pdb_single_livecodebench.json"))))
s = pd.concat([df[(df["set"] == "single_full") & df["task_id"].isin(ids)], df[df["set"] == "single_hard"]])
out = {}
g = s.groupby("bug_count")
out["by_k"] = {int(k): {"mean_prec": float(v["prec"].mean() * 100), "mean_n_pred": float(v["n_pred"].mean()),
                        "median_n_pred": float(v["n_pred"].median()), "mean_credit": float(v["credit"].mean()),
                        "max_credit": int(v["credit"].max()), "cap_k_1_plus_eps": int(k * 3)} for k, v in g}
# 같은 예측 편집 크기 구간에서 k별 정밀도(통과·미통과 모두)
bins = [(1, 3), (4, 6), (7, 12), (13, 40)]
tab = {}
for lo, hi in bins:
    sub = s[(s["n_pred"] >= lo) & (s["n_pred"] <= hi)]
    tab[f"n_pred {lo}-{hi}"] = {int(k): {"n": int(len(v)), "prec": float(v["prec"].mean() * 100)} for k, v in sub.groupby("bug_count")}
out["prec_by_npred_bin_and_k"] = tab
# 신용이 상한 k*(1+eps)에 닿은 비율(=정밀도 상한에 막힌 문항)
s2 = s.assign(cap=s["bug_count"] * 3)
out["share_credit_at_cap"] = {int(k): float((v["credit"] >= v["cap"]).mean()) for k, v in s2.groupby("bug_count")}
# 평균 신용 / k
out["mean_credit_per_bug"] = {int(k): float((v["credit"] / v["bug_count"]).mean()) for k, v in s2.groupby("bug_count")}
json.dump(out, open(os.path.join(ROOT, "analysis/cap_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
