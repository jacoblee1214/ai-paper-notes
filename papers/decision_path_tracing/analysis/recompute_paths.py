"""공식 저장소가 공개한 추적 결과(traced_causal_paths)로 논문 표의 일부를 다시 계산한다.

모델 추론은 하지 않는다. 입력은 표본마다 {블록: [인과 노드 집합, ...]} 형태의 JSON뿐이다.
다시 계산하는 것:
  (1) 설정별 표본 수 N (논문 본문에 없음)
  (2) 표 F/G의 s*(블록별 최대 인과 집합 크기)와 p (저장소 calculate_empirical_p.py의 식)
  (3) PSt(경로 노드 비율)의 CPT 열
  (4) 인과 집합 안에서 노드 종류(잔차, MLP, 어텐션, 어텐션+MLP)별 포함 비율
  (5) 정리 2의 독립 덮개 가정: 기대 합집합 크기 대 관측 합집합 크기
  (6) 표 A의 적중률 칸이 k/N 꼴인지 (N이 (1)과 맞는지)

실행: python3 analysis/recompute_paths.py <traced_causal_paths 폴더>
      기본값은 repo/CPT/paper_results/traced_causal_paths (공식 저장소 clone)
결과: analysis/recompute_paths_results.json
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT = ROOT / "repo" / "CPT" / "paper_results" / "traced_causal_paths"

# (폴더 이름, 모델, 데이터, n=블록당 경로 노드 수, D=블록 수, 종류)
SETTINGS = [
    ("language/rome_factual_1000_gpt2-xs", "GPT2-xs", "KNOWNS1000", 14, 6, "seq"),
    ("language/rome_factual_1000_pythia-14m", "Pythia-14m", "KNOWNS1000", 6, 6, "par"),
    ("language/rome_factual_1000_pythia-1b", "Pythia-1b", "KNOWNS1000", 10, 16, "par"),
    ("language/lama_trex_gpt2-xs", "GPT2-xs", "T-REx", 14, 6, "seq"),
    ("language/lama_trex_pythia-14m", "Pythia-14m", "T-REx", 6, 6, "par"),
    ("language/lama_trex_pythia-1b", "Pythia-1b", "T-REx", 10, 16, "par"),
    ("vision/imagenet_deit_tiny", "DeiT-tiny", "ImageNet", 8, 12, "vit"),
    ("vision/imagenet_vit_tiny", "ViT-tiny", "ImageNet", 8, 12, "vit"),
    ("vision/officehome_deit_tiny", "DeiT-tiny", "OfficeHome", 8, 12, "vit"),
    ("vision/officehome_vit_tiny", "ViT-tiny", "OfficeHome", 8, 12, "vit"),
]

# 논문 표 A의 CPT 적중률, PSt (언어: 모델 x {KNOWNS1000, T-REx}, 비전: 모델 x {ImageNet, OfficeHome})
TABLE_A_CPT = {
    ("GPT2-xs", "KNOWNS1000"): (1.000, 0.578), ("GPT2-xs", "T-REx"): (0.990, 0.558),
    ("Pythia-14m", "KNOWNS1000"): (0.970, 0.725), ("Pythia-14m", "T-REx"): (0.992, 0.696),
    ("Pythia-1b", "KNOWNS1000"): (0.952, 0.470), ("Pythia-1b", "T-REx"): (0.984, 0.444),
    ("DeiT-tiny", "ImageNet"): (0.968, 0.486), ("DeiT-tiny", "OfficeHome"): (0.963, 0.505),
    ("ViT-tiny", "ImageNet"): (0.974, 0.623), ("ViT-tiny", "OfficeHome"): (0.951, 0.526),
}

# 표 A의 모든 적중률 칸 (방법 -> {(모델, 데이터): 값})
TABLE_A_HIT = {
    "NT1": {("GPT2-xs", "KNOWNS1000"): 0.0, ("GPT2-xs", "T-REx"): 0.0, ("Pythia-14m", "KNOWNS1000"): 0.0, ("Pythia-14m", "T-REx"): 0.0,
            ("Pythia-1b", "KNOWNS1000"): 0.0, ("Pythia-1b", "T-REx"): 0.0, ("DeiT-tiny", "ImageNet"): 0.0, ("DeiT-tiny", "OfficeHome"): 0.018,
            ("ViT-tiny", "ImageNet"): 0.0, ("ViT-tiny", "OfficeHome"): 0.014},
    "NT10%": {("GPT2-xs", "KNOWNS1000"): 0.0, ("GPT2-xs", "T-REx"): 0.0, ("Pythia-14m", "KNOWNS1000"): 0.0, ("Pythia-14m", "T-REx"): 0.0,
              ("Pythia-1b", "KNOWNS1000"): 0.0, ("Pythia-1b", "T-REx"): 0.0, ("DeiT-tiny", "ImageNet"): 0.0, ("DeiT-tiny", "OfficeHome"): 0.018,
              ("ViT-tiny", "ImageNet"): 0.0, ("ViT-tiny", "OfficeHome"): 0.018},
    "ETall": {("GPT2-xs", "KNOWNS1000"): 0.556, ("GPT2-xs", "T-REx"): 0.709, ("Pythia-14m", "KNOWNS1000"): 0.0, ("Pythia-14m", "T-REx"): 0.0,
              ("Pythia-1b", "KNOWNS1000"): 0.0, ("Pythia-1b", "T-REx"): 0.0, ("DeiT-tiny", "ImageNet"): 0.483, ("DeiT-tiny", "OfficeHome"): 0.532,
              ("ViT-tiny", "ImageNet"): 0.285, ("ViT-tiny", "OfficeHome"): 0.405},
    "ETcls": {("GPT2-xs", "KNOWNS1000"): 0.556, ("GPT2-xs", "T-REx"): 0.631, ("Pythia-14m", "KNOWNS1000"): 0.104, ("Pythia-14m", "T-REx"): 0.201,
              ("Pythia-1b", "KNOWNS1000"): 0.554, ("Pythia-1b", "T-REx"): 0.448, ("DeiT-tiny", "ImageNet"): 0.441, ("DeiT-tiny", "OfficeHome"): 0.315,
              ("ViT-tiny", "ImageNet"): 0.070, ("ViT-tiny", "OfficeHome"): 0.217},
    "ET-IGall": {("GPT2-xs", "KNOWNS1000"): 0.556, ("GPT2-xs", "T-REx"): 0.466, ("Pythia-14m", "KNOWNS1000"): 0.373, ("Pythia-14m", "T-REx"): 0.791,
                 ("Pythia-1b", "KNOWNS1000"): 0.976, ("Pythia-1b", "T-REx"): 0.970, ("DeiT-tiny", "ImageNet"): 0.721, ("DeiT-tiny", "OfficeHome"): 0.611,
                 ("ViT-tiny", "ImageNet"): 0.021, ("ViT-tiny", "OfficeHome"): 0.175},
    "ET-IGcls": {("GPT2-xs", "KNOWNS1000"): 0.611, ("GPT2-xs", "T-REx"): 0.534, ("Pythia-14m", "KNOWNS1000"): 0.269, ("Pythia-14m", "T-REx"): 0.458,
                 ("Pythia-1b", "KNOWNS1000"): 0.964, ("Pythia-1b", "T-REx"): 0.969, ("DeiT-tiny", "ImageNet"): 0.593, ("DeiT-tiny", "OfficeHome"): 0.397,
                 ("ViT-tiny", "ImageNet"): 0.030, ("ViT-tiny", "OfficeHome"): 0.127},
    "CPT": {k: v[0] for k, v in TABLE_A_CPT.items()},
}

# 표 3 (논문이 보고한 평균 적중률)
TABLE3_HIT = {
    "NT1": (0.000, 0.008), "NT10%": (0.000, 0.009), "ETall": (0.211, 0.426), "ETcls": (0.416, 0.261),
    "ET-IGall": (0.689, 0.382), "ET-IGcls": (0.634, 0.287), "CPT": (0.981, 0.964),
}
LANG = [("GPT2-xs", "KNOWNS1000"), ("GPT2-xs", "T-REx"), ("Pythia-14m", "KNOWNS1000"), ("Pythia-14m", "T-REx"),
        ("Pythia-1b", "KNOWNS1000"), ("Pythia-1b", "T-REx")]
VIS = [("DeiT-tiny", "ImageNet"), ("DeiT-tiny", "OfficeHome"), ("ViT-tiny", "ImageNet"), ("ViT-tiny", "OfficeHome")]

# 표 F/G: 논문이 보고한 전체 s*와 p (언어는 T-REx, 비전은 ImageNet 기준으로 그림 2와 같음), 블록별 s*(평균)
PAPER_S = {
    "GPT2-xs": (5.35, 0.0192, [11.45, 5.75, 5.18, 2.78, 2.57, 4.35], [0.0003, 0.0144, 0.0216, 0.1457, 0.1771, 0.0401]),
    "Pythia-14m": (3.85, 0.0587, [3.73, 3.45, 3.17, 3.14, 2.84, 4.28], [0.0647, 0.0812, 0.1024, 0.1055, 0.1380, 0.0422]),
    "Pythia-1b": (3.38, 0.0860, [5.52, 6.45, 4.29, 6.58, 2.90, 3.46, 3.68, 2.16, 2.35, 3.18, 1.65, 4.26, 1.64, 1.43, 2.24, 2.34],
                  [0.0170, 0.0088, 0.0420, 0.0080, 0.1299, 0.0806, 0.0675, 0.2761, 0.2232, 0.1021, 0.5580, 0.0428, 0.5648, 0.8705, 0.2506, 0.2257]),
    "ViT-tiny": (3.85, 0.0590, [6.28, 5.15, 5.43, 4.24, 3.94, 3.78, 3.26, 3.47, 3.30, 2.72, 2.33, 2.26],
                 [0.0099, 0.0222, 0.0181, 0.0435, 0.0551, 0.0622, 0.0954, 0.0799, 0.0918, 0.1543, 0.2264, 0.2444]),
    "DeiT-tiny": (2.77, 0.1470, [5.52, 4.22, 3.37, 2.90, 2.37, 1.80, 2.33, 2.29, 2.10, 2.26, 2.37, 1.67],
                  [0.0170, 0.0442, 0.0866, 0.1306, 0.2182, 0.4349, 0.2271, 0.2377, 0.2941, 0.2454, 0.2185, 0.5388]),
}


def est_p(s_avg):
    """저장소 calculate_empirical_p.py의 estimate_p_from_avg_n_star."""
    if s_avg == 1:
        return 1.0
    lo = 1 / (2 ** (s_avg + 1) - 2)
    hi = 1 / (2 ** s_avg - 2)
    return min(1.0, 0.5 * (lo + hi))


def load(folder):
    out = {}
    for d in sorted((folder / "results").iterdir()):
        idx = int(d.name[1:])
        with open(d / f"C{idx:06d}.json") as f:
            out[idx] = {int(b): v for b, v in json.load(f).items()}
    return out


def node_type(i, kind, n):
    if i == 0:
        return "residual"
    if i == 1:
        return "mlp"
    if kind == "par":
        return "attn"
    h = (n - 2) // 2
    return "attn" if i < h + 2 else "attn+mlp"


def infer_N(rate, cands):
    """rate(소수 3자리)가 k/N 꼴이 되는 가장 작은 N 후보들."""
    ks = []
    for N in cands:
        k = round(rate * N)
        if abs(k / N - rate) < 0.0005 + 1e-12:
            ks.append(N)
    return ks


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = {"settings": {}, "hit_rate_consistency": {}, "table3_unweighted_vs_weighted": {}}
    data = {}
    for rel, model, ds, n, D, kind in SETTINGS:
        paths = load(folder / rel)
        data[(model, ds)] = (paths, n, D, kind)

    for (model, ds), (paths, n, D, kind) in data.items():
        N = len(paths)
        nblocks = [len(v) for v in paths.values()]
        smax = np.array([[max(len(s) for s in p[b]) for b in range(D)] for p in paths.values()])  # N x D
        ksets = np.array([[len(p[b]) for b in range(D)] for p in paths.values()])
        union = np.array([[len(set().union(*map(set, p[b]))) for b in range(D)] for p in paths.values()])
        savg = np.array([[np.mean([len(s) for s in p[b]]) for b in range(D)] for p in paths.values()])
        pst = (union / n).mean(axis=1).mean()
        counts = {t: 0.0 for t in ["residual", "mlp", "attn", "attn+mlp"]}
        for p in paths.values():
            for b in range(D):
                u = set().union(*map(set, p[b]))
                for i in u:
                    counts[node_type(i, kind, n)] += 1
        denom = N * D
        per_type_total = {"residual": 1, "mlp": 1, "attn": (n - 2) if kind == "par" else (n - 2) // 2,
                          "attn+mlp": 0 if kind == "par" else (n - 2) // 2}
        frac = {t: (counts[t] / denom / per_type_total[t]) if per_type_total[t] else None for t in counts}
        # 정리 2의 독립 덮개 모형: 각 노드가 집합 하나에 들어갈 확률 s_avg/n, k개 집합
        exp_cover = (1 - (1 - savg / n) ** ksets)  # 노드 하나가 합집합에 들어갈 기대 확률 (표본 x 블록)
        exp_union_frac = float(exp_cover.mean())
        obs_union_frac = float((union / n).mean())
        frac_full = float((union == n).mean())  # 합집합이 블록 노드를 전부 덮은 (표본, 블록)
        p_all_cover_model = float(((exp_cover) ** n).mean())  # 정리 2의 p_hat 식 (독립 가정 하)
        res["settings"][f"{model}|{ds}"] = {
            "N": N, "n": n, "D": D, "all_blocks_present": bool(all(k == D for k in nblocks)),
            "s_star_mean": float(smax.mean()), "s_star_std_overall": float(smax.std()),
            "p_est_overall": est_p(float(smax.mean())), "p_poly": 1 / (2 ** n - 2),
            "s_star_block_mean": [float(x) for x in smax.mean(axis=0)],
            "s_star_block_std": [float(x) for x in smax.std(axis=0)],
            "p_block": [est_p(float(x)) for x in smax.mean(axis=0)],
            "mean_num_sets_per_block": float(ksets.mean()), "mean_set_size": float(savg.mean()),
            "frac_block_with_one_set": float((ksets == 1).mean()),
            "PSt_CPT_recomputed": float(pst), "PSt_CPT_paper": TABLE_A_CPT[(model, ds)][1],
            "node_inclusion_in_union": frac,
            "obs_union_frac": obs_union_frac, "indep_cover_expected_frac": exp_union_frac,
            "frac_blocks_fully_covered_observed": frac_full,
            "theorem2_phat_mean_under_independence": p_all_cover_model,
            "only_residual_frac_by_block": [float(np.mean([set().union(*map(set, p[b])) == {0} for p in paths.values()])) for b in range(D)],
            "blocks_with_union_of_only_residual_pct": float(np.mean([[set().union(*map(set, p[b])) == {0} for b in range(D)] for p in paths.values()]) * 100),
        }

    # 논문 표 F/G와 비교 (언어는 T-REx, 비전은 ImageNet)
    cmp = {}
    for key, r in res["settings"].items():
        model, ds = key.split("|")
        if ds not in ("T-REx", "ImageNet"):
            continue
        ps, pp, bs, bp = PAPER_S[model]
        cmp[model] = {
            "overall_s_paper": ps, "overall_s_recomputed": round(r["s_star_mean"], 2),
            "overall_p_paper": pp, "overall_p_recomputed": round(r["p_est_overall"], 4),
            "max_abs_block_s_diff": float(np.max(np.abs(np.array(bs) - np.array(r["s_star_block_mean"])))),
            "max_abs_block_p_diff": float(np.max(np.abs(np.array(bp) - np.array(r["p_block"])))),
        }
    res["table_FG_comparison"] = cmp

    # 표 A의 적중률 칸이 k/N 꼴인가 (N은 JSON의 표본 수)
    bad = []
    total = 0
    for method, cells in TABLE_A_HIT.items():
        for key, rate in cells.items():
            N = res["settings"][f"{key[0]}|{key[1]}"]["N"]
            k = round(rate * N)
            total += 1
            if abs(k / N - rate) > 0.0005 + 1e-12:
                bad.append((method, key, rate, N, k / N))
    res["hit_rate_consistency"] = {"cells_checked": total, "cells_not_k_over_N": bad}

    # 표 3 적중률: 칸별 단순 평균(논문) 대 표본 수 가중 평균
    for method, cells in TABLE_A_HIT.items():
        out = {}
        for name, group, paper in (("language", LANG, TABLE3_HIT[method][0]), ("vision", VIS, TABLE3_HIT[method][1])):
            Ns = np.array([res["settings"][f"{k[0]}|{k[1]}"]["N"] for k in group], dtype=float)
            rs = np.array([cells[k] for k in group])
            out[name] = {"paper": paper, "unweighted": round(float(rs.mean()), 3), "weighted_by_N": round(float((rs * Ns).sum() / Ns.sum()), 3)}
        res["table3_unweighted_vs_weighted"][method] = out

    res["paper_pst_vs_recomputed"] = {
        k: {"paper": v["PSt_CPT_paper"], "recomputed": round(v["PSt_CPT_recomputed"], 3)} for k, v in res["settings"].items()
    }
    with open(HERE / "recompute_paths_results.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    print("N per setting:")
    for k, v in res["settings"].items():
        print(f"  {k:24s} N={v['N']:5d} n={v['n']:2d} D={v['D']:2d} s*={v['s_star_mean']:.2f} p={v['p_est_overall']:.4f} "
              f"PSt={v['PSt_CPT_recomputed']:.3f} (paper {v['PSt_CPT_paper']:.3f}) sets/block={v['mean_num_sets_per_block']:.2f} size={v['mean_set_size']:.2f}")
    print("Table F/G:")
    for m, c in cmp.items():
        print("  ", m, c)
    print("hit-rate k/N consistency:", res["hit_rate_consistency"]["cells_checked"], "cells;", len(bad), "not k/N")
    for b in bad:
        print("    ", b)
    print("Table 3 unweighted vs weighted:")
    for m, v in res["table3_unweighted_vs_weighted"].items():
        print("  ", m, v)


if __name__ == "__main__":
    main()
