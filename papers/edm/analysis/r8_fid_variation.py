"""R8: FID 반복 변동의 문헌값으로 03 §5의 σ = 1-2% 가정을 바꿔 계산한다(닫힌 식 산술, 표본 추출 없음).

문헌값: Chong & Forsyth (arXiv:1911.07023) 표 1의 Normal 열, 같은 생성기에서 FID50k를 50번 반복한 평균 ± 표준편차.
세 번 중 최솟값의 기대 편향은 -3/(2 sqrt(pi)) sigma = -0.8463 sigma.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
BIAS = 3 / (2 * math.sqrt(math.pi))

lit = {  # (FID50k 평균, 표준편차), 50회 반복, 생성기 고정
    "DCGAN": (14.61, 0.0579), "ProGAN": (9.94, 0.0411), "StyleGAN": (4.33, 0.0413),
    "BigGAN": (9.94, 0.0564), "BigGAN_CIFAR10": (8.26, 0.0467),
}
out = {"literature": {k: {"mean": m, "std": s, "rel_std_pct": 100 * s / m} for k, (m, s) in lit.items()}}
abs_lo, abs_hi = min(s for _, s in lit.values()), max(s for _, s in lit.values())
out["abs_std_range"] = [abs_lo, abs_hi]
out["rel_std_range_pct"] = [min(100 * s / m for m, s in lit.values()), max(100 * s / m for m, s in lit.values())]

cmp_ = {"cifar10_cond_1.79_vs_1.85": (1.79, 1.85), "cifar10_uncond_1.97_vs_2.10": (1.97, 2.10), "imagenet64_1.36_vs_1.48": (1.36, 1.48)}
res = {}
for name, (mine, other) in cmp_.items():
    gap = other - mine
    row = {"gap_abs": gap, "gap_pct": 100 * gap / other}
    for label, sig in (("rel1pct", 0.01 * mine), ("rel2pct", 0.02 * mine), ("abs_lo", abs_lo), ("abs_hi", abs_hi)):
        row[label] = {"sigma": sig, "bias": BIAS * sig, "gap_after_bias": gap - BIAS * sig,
                      "gap_in_sigma": gap / sig, "gap_after_bias_in_sigma": (gap - BIAS * sig) / sig}
    res[name] = row
out["comparisons"] = res
out["extrapolated_rel_std_at_FID_1.8_pct"] = [100 * abs_lo / 1.8, 100 * abs_hi / 1.8]
(HERE / "r8_fid_variation_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["literature"], indent=0)[:0])
for k, v in out["literature"].items():
    print(k, round(v["rel_std_pct"], 3))
print("abs", abs_lo, abs_hi, "rel range", out["rel_std_range_pct"], "extrap at 1.8", out["extrapolated_rel_std_at_FID_1.8_pct"])
for n, r in res.items():
    print(n, "gap", round(r["gap_abs"], 3), round(r["gap_pct"], 2), "%")
    for l in ("rel1pct", "rel2pct", "abs_lo", "abs_hi"):
        x = r[l]
        print("  ", l, "sigma", round(x["sigma"], 4), "bias", round(x["bias"], 4), "gap-bias", round(x["gap_after_bias"], 4), "z", round(x["gap_in_sigma"], 2), "z_after", round(x["gap_after_bias_in_sigma"], 2))
