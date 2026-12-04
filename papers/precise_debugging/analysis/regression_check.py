"""수정이 만든 새 실패 점검: 재현율 1(모든 주입 버그를 정답 블록과 짝지어 고쳤다고 판정)인데 단위 테스트는 실패한 문항("회귀형 수리")의 비율과,
과한 편집(정밀도)이 그 위험을 예측하는지. Single 5751문항, 모델 13개(Kimi-K2.6은 출력 첫 줄 ']' 문제로 별도 표시).
입력 data/items.parquet, analysis/stray_bracket_scan.py의 판별을 재사용하지 않고 모델 단위로 K2.6을 빼서 비교."""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
df = pd.read_parquet(os.path.join(ROOT, "data/items.parquet"))
ids = set(json.load(open(os.path.join(ROOT, "data/results/task_ids/pdb_single_bigcodebench.json")))) | \
      set(json.load(open(os.path.join(ROOT, "data/results/task_ids/pdb_single_livecodebench.json"))))
s = pd.concat([df[(df["set"] == "single_full") & df["task_id"].isin(ids)], df[df["set"] == "single_hard"]])
out = {}
def stats(sub, tag):
    f = sub[sub["unit"] == 0]
    r1 = sub[sub["rec"] >= 1 - 1e-12]
    bins = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0 - 1e-12), (1.0 - 1e-12, 2)]
    rows = {}
    for lo, hi in bins:
        g = r1[(r1["prec"] >= lo) & (r1["prec"] < hi)] if hi < 2 else r1[r1["prec"] >= lo]
        rows[f"prec[{lo:.2f},{min(hi,1):.2f})"] = {"n": int(len(g)), "fail_rate": float((g["unit"] == 0).mean()) if len(g) else None}
    return {"n": int(len(sub)), "fail_share_with_rec1": float((f["rec"] >= 1 - 1e-12).mean()),
            "n_fail": int(len(f)), "p_fail_given_rec1": float((r1["unit"] == 0).mean()),
            "by_prec_bin_given_rec1": rows,
            "n_pred_extra_ge5_fail_rate_given_rec1": float((r1[r1["n_pred"] - r1["credit"] >= 5]["unit"] == 0).mean()),
            "n_pred_extra_le0_fail_rate_given_rec1": float((r1[r1["n_pred"] - r1["credit"] <= 0]["unit"] == 0).mean())}
out["all13"] = stats(s, "all13")
out["without_kimi_k26"] = stats(s[s["model"] != "kimi-k2.6"], "no_k26")
out["by_model_fail_share_with_rec1"] = {m: float(((v[v["unit"] == 0]["rec"] >= 1 - 1e-12)).mean()) for m, v in s.groupby("model")}
out["by_model_p_fail_given_rec1"] = {m: float((v[v["rec"] >= 1 - 1e-12]["unit"] == 0).mean()) for m, v in s.groupby("model")}
json.dump(out, open(os.path.join(ROOT, "analysis/regression_results.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ["all13", "without_kimi_k26"]}, indent=1))
print(json.dumps(out["by_model_fail_share_with_rec1"], indent=1)); print(json.dumps(out["by_model_p_fail_given_rec1"], indent=1))
