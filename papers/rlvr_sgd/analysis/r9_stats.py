"""r9_fig1_fig3_results.json에서 03 §7.1에 쓸 요약값을 계산한다. 실행: python rlvr_sgd/analysis/r9_stats.py (저장소 루트에서)"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d = json.load(open(ROOT / "analysis" / "r9_fig1_fig3_results.json"))
res = {}
for name in ("p1_train_reward_math", "p2_val_reward_math", "p3_train_reward_unlabeled", "p4_val_reward_unlabeled"):
    r = {}
    for lab in ("sgd", "adamw"):
        x, y = np.array(d[name][lab]).T
        last = x >= x.max() - 0.2 * (x.max() - x.min())
        r[lab] = {"n": len(x), "x_range": [float(x.min()), float(x.max())], "y_first": float(y[0]), "y_last": float(y[-1]),
                  "y_max": float(y.max()), "mean_last20pct": round(float(y[last].mean()), 4)}
        for thr in (0.3, 0.5, 0.6):
            hit = np.where(y >= thr)[0]
            r[lab][f"first_step_ge_{thr}"] = float(x[hit[0]]) if len(hit) else None
    res[name] = r
for name in ("fig3c_qwen3_8b_layerwise_sparsity", "fig3d_llama31_8b_layerwise_sparsity"):
    r = {}
    for lab in ("sgd", "adamw"):
        x, y = np.array(d[name][lab]).T
        upd = 100 - y
        r[lab] = {"layers": len(x), "sparsity_min": round(float(y.min()), 2), "sparsity_max": round(float(y.max()), 2), "sparsity_mean_unweighted": round(float(y.mean()), 2),
                  "updated_pct_mean": round(float(upd.mean()), 3), "layer0_sparsity": round(float(y[0]), 2), "argmin_layer": int(x[y.argmin()])}
    r["updated_ratio_adamw_over_sgd_mean"] = round(r["adamw"]["updated_pct_mean"] / r["sgd"]["updated_pct_mean"], 1)
    res[name] = r
json.dump(res, open(ROOT / "analysis" / "r9_stats_results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
