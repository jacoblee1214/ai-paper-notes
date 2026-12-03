"""repo/marin의 experiments/optimizer_sweep/Analysis/Results/**/result.json에서
(옵티마이저, 모델, 배수)별 baseline 손실, min_loss, 1차원 ablation 런 수를 읽어
analysis/repo_results.json으로 저장한다. 사용: python3 -I analysis/export_repo_results.py <repo/marin 경로>"""
import json, glob, sys, pathlib
base = pathlib.Path(sys.argv[1]) / "experiments/optimizer_sweep/Analysis/Results"
out = {}
for p in sorted(base.glob("*/*/*/result.json")):
    o, s, r = p.parts[-4:-1]
    d = json.loads(p.read_text())
    abl = [a for a in (d.get("ablations") or [])]
    n_missing = sum(1 for a in abl if a.get("loss") is None)
    abl = [a for a in abl if isinstance(a.get("loss"), (int, float))]
    n_missing = len(d.get("ablations") or []) - len(abl)
    out[f"{o}|{s}|{r}x"] = {
        "baseline": d.get("baseline", {}).get("loss"),
        "min_loss": d.get("min_loss"),
        "n_ablation_runs": len(abl),
        "n_ablation_missing_loss": n_missing,
        "n_ablation_finite": sum(1 for a in abl if a["loss"] < 5),
        "n_within_3e-3": sum(1 for a in abl if a["loss"] < 5 and a["loss"] - (d.get("min_loss") or 0) <= 3e-3),
        "best_config": d.get("best_config"),
        "approx_best_n": len(d.get("approximate_best_config_list", [])),
    }
pathlib.Path(__file__).resolve().parent.joinpath("repo_results.json").write_text(json.dumps(out, indent=1))
print(len(out), "result files")
