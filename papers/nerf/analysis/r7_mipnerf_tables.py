"""R7: Mip-NeRF 표 2(단일 해상도 Blender)와 표 1(다중 해상도)을 논문 PDF(arXiv:2103.13415)에서 옮겨 NeRF 표 1과 대조하고 재계산한다.

옮긴 값은 Mip-NeRF 본문 표 2의 행 전체(PSNR, SSIM, LPIPS, 평균 오차)와 표 1의 평균 오차 열, NeRF 논문 표 1의 Realistic Synthetic 열이다.
재계산: 평균 오차 = 기하 평균(MSE = 10^(-PSNR/10), sqrt(1 - SSIM), LPIPS) (Mip-NeRF §4 서술), 상대 감소율, NeRF 표 1과의 일치.
실행: python r7_mipnerf_tables.py -> r7_mipnerf_tables_results.json
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("r7_mipnerf_tables_results.json")

# (이름, PSNR, SSIM, LPIPS, 보고된 평균 오차) — Mip-NeRF 표 2
T2 = [
    ("SRN", 22.26, 0.846, 0.170, 0.0735),
    ("Neural Volumes", 26.05, 0.893, 0.160, 0.0507),
    ("LLFF", 24.88, 0.911, 0.114, 0.0480),
    ("NSVF", 31.74, 0.953, 0.047, 0.0190),
    ("NeRF (TF Impl.)", 31.01, 0.947, 0.081, 0.0245),
    ("NeRF (Jax Impl.)", 31.74, 0.953, 0.050, 0.0194),
    ("NeRF + Centered Pixels", 32.30, 0.957, 0.046, 0.0178),
    ("NeRF + Center, Misc.", 32.28, 0.957, 0.046, 0.0178),
    ("Mip-NeRF", 33.09, 0.961, 0.043, 0.0161),
    ("Mip-NeRF w/o Misc.", 33.04, 0.960, 0.043, 0.0162),
    ("Mip-NeRF w/o Single MLP", 32.71, 0.959, 0.044, 0.0168),
    ("Mip-NeRF w/o IPE", 32.48, 0.958, 0.045, 0.0173),
]
# NeRF 논문 표 1, Realistic Synthetic 360°
NERF_T1 = {"SRN": (22.26, 0.846, 0.170), "Neural Volumes": (26.05, 0.893, 0.160), "LLFF": (24.88, 0.911, 0.114), "NeRF (TF Impl.)": (31.01, 0.947, 0.081)}
# Mip-NeRF 표 1(다중 해상도 Blender)의 평균 오차 열
T1_AVG = {"NeRF (Jax Impl.)": 0.0288, "NeRF + Area Loss": 0.0305, "NeRF + Area, Centered Pixels": 0.0191,
          "NeRF + Area, Center, Misc.": 0.0190, "Mip-NeRF": 0.0114, "Mip-NeRF w/o Misc.": 0.0114, "Mip-NeRF w/o Single MLP": 0.0115,
          "Mip-NeRF w/o Area Loss": 0.0139, "Mip-NeRF w/o IPE": 0.0186}


def avg(psnr, ssim, lpips):
    return (10 ** (-psnr / 10) * math.sqrt(1 - ssim) * lpips) ** (1 / 3)


res = {"table2": [], "nerf_table1_match": {}, "relative": {}, "multiscale": {}}
for name, p, s, l, rep in T2:
    a = avg(p, s, l)
    res["table2"].append(dict(name=name, psnr=p, ssim=s, lpips=l, avg_reported=rep, avg_recomputed=a, abs_diff=abs(a - rep), rel_diff=(a - rep) / rep))
for name, v in NERF_T1.items():
    row = next(r for r in T2 if r[0] == name)
    res["nerf_table1_match"][name] = dict(nerf_table1=v, mipnerf_table2=row[1:4], same=tuple(row[1:4]) == v)
rep = {r[0]: r[4] for r in T2}
res["relative"] = {
    "mipnerf_vs_nerf_jax_reduction": 1 - rep["Mip-NeRF"] / rep["NeRF (Jax Impl.)"],
    "mipnerf_vs_nerf_tf_reduction": 1 - rep["Mip-NeRF"] / rep["NeRF (TF Impl.)"],
    "nerf_jax_vs_tf_reduction": 1 - rep["NeRF (Jax Impl.)"] / rep["NeRF (TF Impl.)"],
    "centered_pixels_vs_jax_reduction": 1 - rep["NeRF + Centered Pixels"] / rep["NeRF (Jax Impl.)"],
    "mipnerf_vs_centered_reduction": 1 - rep["Mip-NeRF"] / rep["NeRF + Centered Pixels"],
    "psnr_tf_to_jax": 31.74 - 31.01, "psnr_jax_to_centered": 32.30 - 31.74, "psnr_centered_to_mipnerf": 33.09 - 32.30,
    "share_of_total_psnr_gain_tf_to_mipnerf": {"impl(TF->Jax)": 0.73 / 2.08, "centered pixels": 0.56 / 2.08, "mip-NeRF method": 0.79 / 2.08},
    "note": "표 2의 NeRF(TF)->Mip-NeRF PSNR 이득 33.09 - 31.01 = 2.08 dB 중 구현 교체(TF->Jax) 0.73, 화소 중심 0.56, 방법(IPE 등) 0.79",
}
res["multiscale"] = {
    "mipnerf_vs_nerf_jax_reduction": 1 - T1_AVG["Mip-NeRF"] / T1_AVG["NeRF (Jax Impl.)"],
    "mipnerf_vs_improved_nerf_reduction": 1 - T1_AVG["Mip-NeRF"] / T1_AVG["NeRF + Area, Center, Misc."],
    "w/o_IPE_vs_improved_nerf": T1_AVG["Mip-NeRF w/o IPE"] / T1_AVG["NeRF + Area, Center, Misc."],
}
res["abstract_claims"] = {"17% (단일 해상도)": "NeRF(Jax)와의 비교에서만 17.0%, 원 TF NeRF 대비 34.3%", "60% (다중 해상도)": "NeRF(Jax) 대비 60.4%, 개선된 NeRF(Area, Center, Misc.) 대비 40.0%"}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for r in res["table2"]:
    print(f"{r['name']:28s} 보고 {r['avg_reported']:.4f} 재계산 {r['avg_recomputed']:.4f} (상대 {r['rel_diff']*100:+.1f}%)")
print(json.dumps(res["nerf_table1_match"]))
print(json.dumps(res["relative"], ensure_ascii=False, indent=1))
print(json.dumps(res["multiscale"], indent=1))
