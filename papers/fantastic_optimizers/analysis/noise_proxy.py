"""효과가 거의 없을 설정(epsilon, muon_epsilon, max_grad_norm)만 바꾼 ablation 런의 손실이
기준 런과 얼마나 다른지 본다. 시드는 같으므로 '시드 간 분산'의 하한 근사일 뿐이다.
실행: python3 -I analysis/noise_proxy.py repo/marin  → analysis/noise_proxy_results.json"""
import json, sys, pathlib, statistics as st
base = pathlib.Path(sys.argv[1]) / "experiments/optimizer_sweep/Analysis/Results"
out = {}
rows = []
for p in sorted(base.glob("*/*/*/result.json")):
    o, s, r = p.parts[-4:-1]
    d = json.loads(p.read_text())
    b = d["baseline"]["loss"]
    for a in d.get("ablations") or []:
        if a["param"] in ("epsilon", "muon_epsilon", "max_grad_norm") and isinstance(a["loss"], (int, float)):
            rows.append((a["param"], o, s, r, a["value"], a["loss"] - b, a["loss"]))
for par in ("epsilon", "muon_epsilon", "max_grad_norm"):
    ds = [x[5] for x in rows if x[0] == par and abs(x[5]) < 0.05]
    nan = sum(1 for x in rows if x[0] == par and abs(x[5]) >= 0.05)
    if ds:
        out[par] = {"n": len(ds), "n_excluded_diverged_or_large": nan, "mean": st.mean(ds), "std": st.pstdev(ds),
                    "max_abs": max(abs(x) for x in ds), "frac_abs_lt_1e-3": sum(abs(x) < 1e-3 for x in ds) / len(ds)}
# 크기별
for s in ("130m", "300m", "520m", "1.2b"):
    ds = [x[5] for x in rows if x[2] == s and abs(x[5]) < 0.05 and x[0] in ("epsilon", "muon_epsilon")]
    if ds:
        out[f"eps_{s}"] = {"n": len(ds), "std": st.pstdev(ds), "max_abs": max(abs(x) for x in ds)}
(pathlib.Path(__file__).resolve().parent / "noise_proxy_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
