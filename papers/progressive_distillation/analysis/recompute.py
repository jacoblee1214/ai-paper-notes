"""논문 표 1·2와 §5.2 비용 서술의 재계산. 공개 수치(논문 표)만 쓰고 모델·표본은 없다. numpy, scipy 필요.
실행: python recompute.py  -> recompute_results.json
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import minimal_impl as m

HERE = Path(__file__).parent

# 표 1: CIFAR-10 비조건부, 원 모델(증류 없음). (출력 매개화, 손실 가중) -> (확률 표집기 FID, IS, DDIM FID, IS). N/A는 None.
T1 = {
    ("(x,eps)", "SNR"): (2.54, 9.88, 2.78, 9.56),
    ("(x,eps)", "trunc"): (2.47, 9.85, 2.76, 9.49),
    ("(x,eps)", "SNR+1"): (2.52, 9.79, 2.87, 9.45),
    ("x", "SNR"): (2.65, 9.80, 2.75, 9.56),
    ("x", "trunc"): (2.53, 9.92, 2.51, 9.58),
    ("x", "SNR+1"): (2.56, 9.84, 2.65, 9.52),
    ("eps", "SNR"): (2.59, 9.84, 2.91, 9.52),
    ("eps", "trunc"): None,
    ("eps", "SNR+1"): (2.56, 9.77, 3.27, 9.41),
    ("v", "SNR"): (2.65, 9.86, 3.05, 9.56),
    ("v", "trunc"): (2.45, 9.80, 2.75, 9.52),
    ("v", "SNR+1"): (2.49, 9.77, 2.87, 9.43),
}
# 표 2: CIFAR-10 빠른 표집 비교. (방법, 모델 평가 수) -> FID
T2 = {
    "Progressive Distillation": {1: 9.12, 2: 4.51, 4: 3.00, 8: 2.57},
    "Knowledge distillation (Luhman)": {1: 9.36},
    "DDIM (Song et al.)": {10: 13.36, 20: 6.84, 50: 4.67, 100: 4.16},
    "FastDPM": {10: 9.90, 20: 5.05, 50: 3.20, 100: 2.86},
    "Improved DDPM respacing (reimpl.)": {25: 7.53, 50: 4.99},
    "Dynamic step-size extrapolation": {48: 82.42, 151: 2.73, 180: 2.44, 274: 2.60, 330: 2.56},
    "LSGM": {138: 2.10},
}
# §5.2·부록 E: 원 모델 학습 갱신 수, 배치, 시작 스텝 수
BASE = {"CIFAR-10": dict(base_updates=800_000, batch=128, N0=8192),
        "ImageNet 64": dict(base_updates=550_000, batch=2048, N0=1024),
        "LSUN 128": dict(base_updates=400_000, batch=2048, N0=1024)}


def table1():
    rows = [(k, v) for k, v in T1.items() if v is not None]
    sto = np.array([v[0] for _, v in rows])
    ddim = np.array([v[2] for _, v in rows])
    out = {"n_cells": len(rows)}
    out["best_stochastic"] = [list(rows[int(sto.argmin())][0]), float(sto.min())]
    out["best_ddim"] = [list(rows[int(ddim.argmin())][0]), float(ddim.min())]
    for name, arr in [("stochastic", sto), ("ddim", ddim)]:
        best = arr.min()
        out[f"{name}_range"] = [float(arr.min()), float(arr.max())]
        out[f"{name}_cells_within_0.1_of_best"] = int((arr - best <= 0.1 + 1e-12).sum())
        out[f"{name}_cells_within_0.2_of_best"] = int((arr - best <= 0.2 + 1e-12).sum())
        pairs = list(itertools.combinations(range(len(arr)), 2))
        d = np.array([abs(arr[a] - arr[b]) for a, b in pairs])
        out[f"{name}_pairs_total"] = len(pairs)
        out[f"{name}_pairs_diff_gt_0.1"] = int((d > 0.1).sum())
        out[f"{name}_pairs_diff_gt_0.2"] = int((d > 0.2).sum())
    rho = spearmanr(sto, ddim)
    out["spearman_stochastic_vs_ddim"] = [float(rho.statistic), float(rho.pvalue)]
    gap = ddim - sto
    out["ddim_minus_stochastic"] = {"min": float(gap.min()), "max": float(gap.max()), "mean": float(gap.mean()),
                                    "n_ddim_worse": int((gap > 0).sum()), "n_cells": len(gap)}
    # 주변 평균(표 셀 수가 다르므로 셀 수 표기)
    marg = {"param": {}, "weight": {}}
    for key, arr_s, arr_d in [("param", sto, ddim)]:
        for p in ["(x,eps)", "x", "eps", "v"]:
            idx = [i for i, (k, _) in enumerate(rows) if k[0] == p]
            marg["param"][p] = {"n": len(idx), "stochastic": float(sto[idx].mean()), "ddim": float(ddim[idx].mean())}
    for w in ["SNR", "trunc", "SNR+1"]:
        idx = [i for i, (k, _) in enumerate(rows) if k[1] == w]
        marg["weight"][w] = {"n": len(idx), "stochastic": float(sto[idx].mean()), "ddim": float(ddim[idx].mean())}
    out["marginal_means"] = marg
    # 같은 (매개화 x, v) 안에서 가중 SNR+1 대 trunc 등 짝 비교는 3 시드 평균과 ±0.1 잡음 안인지
    out["note"] = "저자: 3 시드 평균이어도 학습 잡음으로 ±0.1 (표 1 캡션). 이 값이 표준편차인지 범위인지는 적혀 있지 않다."
    return out


def interp_nfe_for_fid(points, fid):
    """(NFE, FID) 점들에서 log NFE에 대해 FID를 선형 보간해 주어진 FID에 이르는 NFE를 구한다. 범위 밖이면 None과 방향."""
    ks = sorted(points)
    fs = [points[k] for k in ks]
    if fid < min(fs):
        return None, "below_range"
    if fid > max(fs):
        return None, "above_range"
    for a, b in zip(ks[:-1], ks[1:]):
        fa, fb = points[a], points[b]
        if fb <= fid <= fa:
            w = (fa - fid) / (fa - fb)
            return float(math.exp(math.log(a) + w * (math.log(b) - math.log(a)))), "interp"
    return None, "none"


def table2():
    out = {"pd": T2["Progressive Distillation"]}
    pd = T2["Progressive Distillation"]
    res = {}
    for base in ["DDIM (Song et al.)", "FastDPM"]:
        res[base] = {}
        for n, f in pd.items():
            nfe, kind = interp_nfe_for_fid(T2[base], f)
            if kind == "interp":
                res[base][n] = {"equal_fid_nfe": nfe, "speedup": nfe / n, "kind": "log-NFE 선형 보간"}
            else:
                hi = max(T2[base])
                res[base][n] = {"equal_fid_nfe": None, "speedup_lower_bound": hi / n, "kind": f"기준선 최대 NFE {hi}에서도 PD보다 FID가 {'높음' if kind == 'below_range' else '낮음'}"}
    out["speedup_vs_baselines"] = res
    out["pd_vs_luhman_1step"] = {"pd": pd[1], "luhman": T2["Knowledge distillation (Luhman)"][1],
                                  "abs_diff": T2["Knowledge distillation (Luhman)"][1] - pd[1],
                                  "rel_diff_pct": 100 * (T2["Knowledge distillation (Luhman)"][1] - pd[1]) / T2["Knowledge distillation (Luhman)"][1]}
    # PD 곡선의 반감 비율: 스텝을 절반으로 줄일 때 FID가 몇 배 오르나
    ks = sorted(pd, reverse=True)
    out["pd_fid_ratio_per_halving"] = {f"{a}->{b}": pd[b] / pd[a] for a, b in zip(ks[:-1], ks[1:])}
    out["ddim_fid_ratio_per_doubling_nfe"] = {"10->20": T2["DDIM (Song et al.)"][20] / T2["DDIM (Song et al.)"][10],
                                              "20->50(x2.5)": T2["DDIM (Song et al.)"][50] / T2["DDIM (Song et al.)"][20],
                                              "50->100": T2["DDIM (Song et al.)"][100] / T2["DDIM (Song et al.)"][50]}
    return out


def cost():
    res = {}
    for name, cfg in BASE.items():
        r = {}
        for end in (4, 1):
            c = m.distillation_cost(cfg["N0"], end, cfg["batch"])
            base_examples = cfg["base_updates"] * cfg["batch"]
            entry = {"students": c["students"], "updates": c["updates"], "updates_over_base": c["updates"] / cfg["base_updates"],
                     "examples_over_base": c["updates"] * cfg["batch"] / base_examples}
            for frac in (0.0, 1 / 3, 0.5):
                entry[f"cost_over_base_fwd{frac:.2f}"] = m.update_units(c, frac) / cfg["base_updates"]
            entry["teacher_forwards"] = c["teacher_forwards"]
            r[f"to_{end}_step"] = entry
        # Luhman식 사전 생성(교사를 N0스텝 돌려 M쌍을 만든다)과의 손익분기 쌍 수 M*: M* N0 = PD의 교사 순전파 수
        c1 = m.distillation_cost(cfg["N0"], 1, cfg["batch"])
        r["breakeven_pairs_for_direct_distillation_to_1_step"] = c1["teacher_forwards"] / cfg["N0"]
        res[name] = r
    return res


def main():
    out = {"table1": table1(), "table2": table2(), "cost": cost()}
    (HERE / "recompute_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
