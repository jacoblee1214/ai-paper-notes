"""R2 (2027-01-02): 다른 레시피의 공개 표에서 Gflops 대 FID 상관을 다시 계산한다. 표 재계산만(학습·추론 없음).

자료(모두 논문 표에서 옮긴 값):
  DiT 표 4(부록, 256x256, 400K, p = 2 네 점과 전체 12점), SiT 표 1(arXiv:2401.08740, 같은 구조·같은 Gflops, 400K, FID 57.6/33.0/18.8/17.2),
  REPA 표 8(arXiv:2410.06940, SiT + REPA 400K, 무유도 FID B 24.4, L 10.0, XL 7.9; S는 없음),
  EDM2 표 2(arXiv:2312.02696, ImageNet-512 U-Net, 무유도·유도 FID와 논문의 Gflops 추정치).
SiT, REPA는 DiT와 구조가 같아 Gflops는 DiT 표 4의 p = 2 값(118.64 등)을 쓴다. EDM2의 Gflops는 논문의 자체 추정이라 DiT의 GMACs와 단위가 같다고 볼 수 없어 섞지 않는다.
실행: python r2_cross_recipe.py"""
import json
from pathlib import Path

import numpy as np

import minimal_impl as M

HERE = Path(__file__).parent
G2 = {s: M.TABLE4[f"{s}/2"][0] for s in ("S", "B", "L", "XL")}
DIT2 = {s: M.TABLE4[f"{s}/2"][2] for s in G2}
SIT = {"S": 57.6, "B": 33.0, "L": 18.8, "XL": 17.2}
REPA = {"B": 24.4, "L": 10.0, "XL": 7.9}
EDM2_512 = {"XS": (46, 3.53, 2.91), "S": (102, 2.56, 2.23), "M": (181, 2.25, 2.01), "L": (282, 2.06, 1.88), "XL": (406, 1.96, 1.85), "XXL": (552, 1.91, 1.81)}


def corr(g, f):
    lg, f = np.log10(np.array(g, float)), np.array(f, float)
    r = float(np.corrcoef(lg, f)[0, 1])
    rl = float(np.corrcoef(lg, np.log10(f))[0, 1])
    rank = lambda a: np.argsort(np.argsort(a))
    sp = float(np.corrcoef(rank(lg), rank(f))[0, 1])
    slope = float(np.polyfit(lg, np.log10(f), 1)[0])   # FID ~ Gflops^slope
    n = len(f)
    out = {"n": n, "pearson_log10G_FID": r, "pearson_log10G_log10FID": rl, "spearman": sp, "loglog_slope": slope}
    if n > 3:
        z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
        out["ci95"] = [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]
    return out


def main():
    R = {}
    t4 = M.TABLE4
    R["DiT_table4_all12"] = corr([v[0] for v in t4.values()], [v[2] for v in t4.values()])
    R["DiT_p2_S_B_L_XL"] = corr([G2[s] for s in G2], [DIT2[s] for s in G2])
    R["SiT_p2_S_B_L_XL"] = corr([G2[s] for s in G2], [SIT[s] for s in G2])
    R["SiT_REPA_p2_B_L_XL"] = corr([G2[s] for s in REPA], [REPA[s] for s in REPA])
    R["DiT_p2_B_L_XL_only"] = corr([G2[s] for s in REPA], [DIT2[s] for s in REPA])
    # 같은 Gflops(같은 구조)에서 레시피만 바꾼 FID 비
    R["same_arch_fid_ratio_vs_DiT"] = {
        "SiT/DiT": {s: SIT[s] / DIT2[s] for s in G2},
        "SiT+REPA/DiT": {s: REPA[s] / DIT2[s] for s in REPA},
    }
    # 레시피를 섞은 풀링(DiT p=2 4점 + SiT 4점 + SiT+REPA 3점, Gflops는 구조별 같은 값)
    g = [G2[s] for s in G2] * 2 + [G2[s] for s in REPA]
    f = [DIT2[s] for s in G2] + [SIT[s] for s in G2] + [REPA[s] for s in REPA]
    R["pooled_DiT_SiT_REPA_p2"] = corr(g, f)
    # 레시피 고정효과를 뺀 잔차 상관(레시피별 평균 log FID를 뺌)
    lg = np.log10(g)
    lf = np.log10(f)
    grp = np.array([0] * 4 + [1] * 4 + [2] * 3)
    lfc = lf - np.array([lf[grp == k].mean() for k in grp])
    lgc = lg - np.array([lg[grp == k].mean() for k in grp])
    R["within_recipe_demeaned_pearson_logG_logFID"] = float(np.corrcoef(lgc, lfc)[0, 1])
    R["EDM2_imagenet512_unet"] = {
        "no_cfg": corr([v[0] for v in EDM2_512.values()], [v[1] for v in EDM2_512.values()]),
        "with_cfg": corr([v[0] for v in EDM2_512.values()], [v[2] for v in EDM2_512.values()]),
    }
    (HERE / "r2_cross_recipe_results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
