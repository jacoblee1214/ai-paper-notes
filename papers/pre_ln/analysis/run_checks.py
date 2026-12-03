"""minimal_impl.py로 Pre-LN 논문(arXiv:2002.04745)의 초기화 시점 성질을 재서 results.json에 저장한다. 학습 없음.

실행: (저장소 루트에서) OMP_NUM_THREADS=1 python3 pre_ln/analysis/run_checks.py   (수 초~1분)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minimal_impl as M  # noqa: E402

torch.set_num_threads(1)
SEEDS = 10
BOOT = 400


def per_seed(d, L, arch, seeds=SEEDS, paper=True, final_ln=True, params=("w2",), batch=4, n=32):
    """seeds개 초기화에서 measure를 실행해 결과 목록을 돌려준다."""
    return [M.measure(M.init_model(d, L, seed=s, paper=paper, final_ln=final_ln), arch,
                      seed=s, params=params, batch=batch, n=n) for s in range(seeds)]


def last_w2(results):
    return np.array([r["grad"]["w2"][-1] for r in results])


def slope_with_ci(Ls, G, rng):
    """G: (len(Ls), seeds). 시드 평균의 로그-로그 기울기와 시드 부트스트랩 95% 구간."""
    s0, se = M.loglog_slope(Ls, G.mean(1))
    bs = []
    for _ in range(BOOT):
        idx = rng.integers(0, G.shape[1], G.shape[1])
        bs.append(M.loglog_slope(Ls, G[:, idx].mean(1))[0])
    return dict(slope=s0, se_fit=se, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def main():
    rng = np.random.default_rng(0)
    out = {"config": dict(seeds=SEEDS, bootstrap=BOOT, batch=4, n=32, vocab=512, ln_eps=M.LN_EPS,
                          note="paper 설정: 단일 헤드, d x d, W^Q=W^K=0, W^O 없음. realistic: 4헤드, Xavier Q K V O, d_ff=4d")}

    # ---- E6 보조정리 1
    out["lemma1"] = {f"sigma={s},d={d}": dict(mc=M.relu_gaussian_sq_norm(s, d, 20000), exact=s * s * d / 2)
                     for s, d in [(1.0, 64), (1.0, 256), (2.0, 128)]}

    # ---- E7 보조정리 3 (층 정규화 야코비안)
    g = torch.Generator().manual_seed(0)
    lem3 = []
    for d in (16, 64, 128):
        for scale, shift in [(1.0, 0.0), (3.0, 0.0), (0.3, 2.0)]:
            x = torch.randn(d, generator=g, dtype=torch.float64) * scale + shift
            spec, closed, nx = M.ln_jacobian_spectral_norm(x)
            lem3.append(dict(d=d, scale=scale, shift=shift, spectral=spec, closed=closed, sqrt_d_over_norm=d ** 0.5 / nx))
    out["lemma3"] = lem3

    # ---- E1 보조정리 2 (층 입력 노름)
    e1 = {}
    for arch in ("post", "pre"):
        rs = per_seed(128, 24, arch, params=("w2",))
        sq_in = np.stack([r["sq_in"] for r in rs])             # (seeds, L+1)
        e1[arch] = dict(sq_in_mean=sq_in.mean(0).tolist(), sq_in_std=sq_in.std(0, ddof=1).tolist())
        if arch == "post":
            x5 = np.stack([r["sq_x5"] for r in rs])
            e1[arch]["sq_x5_mean"] = float(x5.mean()); e1[arch]["sq_x5_std_over_seeds"] = float(x5.mean(1).std(ddof=1))
            e1[arch]["sq_x5_per_layer_mean"] = x5.mean(0).tolist()
    pre = np.array(e1["pre"]["sq_in_mean"])
    e1["pre"]["increments"] = np.diff(pre).tolist()
    e1["pre"]["bounds_hold_all_l"] = bool(all(1 + l / 2 <= pre[l] <= 1 + 1.5 * l for l in range(1, len(pre))))
    e1["pre"]["linear_fit_slope_per_layer"], e1["pre"]["linear_fit_intercept"] = [float(v) for v in np.polyfit(np.arange(len(pre)), pre, 1)]
    # 극단: n=1은 attention 출력 노름^2이 정확히 d(증가량 1.5d), n 크고 첫 층은 0.5 + 1/n
    ext = {}
    for n, B in [(1, 4), (32, 4), (256, 1)]:
        ds = []
        for s in range(SEEDS):
            m = M.init_model(128, 1, seed=s)
            r = M.measure(m, "pre", seed=s, batch=B, n=n)
            ds.append(r["sq_in"][1] - r["sq_in"][0])
        ext[f"n={n}"] = dict(layer1_increment_mean=float(np.mean(ds)), std=float(np.std(ds, ddof=1)), predicted=0.5 + 1.0 / n)
    e1["layer1_increment_vs_n"] = ext
    out["lemma2"] = e1

    # ---- E2 정리 1: 깊이 L 의존
    Ls = [2, 4, 6, 8, 12, 16, 24, 32, 48]
    e2 = {"Ls": Ls}
    for arch in ("post", "pre"):
        G, SQ = [], []
        for L in Ls:
            rs = per_seed(128, L, arch)
            G.append(last_w2(rs)); SQ.append([r["sq_final"] for r in rs])
        G, SQ = np.array(G), np.array(SQ)
        e2[arch] = dict(mean=G.mean(1).tolist(), std=G.std(1, ddof=1).tolist(), sq_final_mean=SQ.mean(1).tolist())
        for name, lo in [("all", 0), ("L>=8", 3), ("L>=16", 5)]:
            e2[arch][f"slope_{name}"] = slope_with_ci(np.array(Ls[lo:]), G[lo:], rng)
        if arch == "pre":
            prod = G * np.sqrt(SQ)                                   # 기울기 x ||x_final||/sqrt(d)
            e2[arch]["grad_x_norm_mean"] = prod.mean(1).tolist()
            e2[arch]["grad_x_norm_cv_over_L"] = float(prod.mean(1).std() / prod.mean(1).mean())
    out["theorem1_depth"] = e2

    # ---- 그림 3(c,d) 구성: L = 6, 8, 10, 12, 14
    fig3 = {}
    for arch in ("post", "pre"):
        fig3[arch] = {L: float(last_w2(per_seed(128, L, arch)).mean()) for L in (6, 8, 10, 12, 14)}
    out["fig3cd_analog"] = fig3

    # ---- E3 폭 d 의존
    ds_ = [32, 64, 128, 256]
    e3 = {"ds": ds_}
    for arch in ("post", "pre"):
        G = np.array([last_w2(per_seed(d, 12, arch)) for d in ds_])
        e3[arch] = dict(mean=G.mean(1).tolist(), std=G.std(1, ddof=1).tolist(), **slope_with_ci(np.array(ds_), G, rng))
    e3["bound_local_slope_d_sqrt_ln_d"] = float(M.loglog_slope(ds_, [d * np.log(d) ** 0.5 for d in ds_])[0])
    out["theorem1_width"] = e3

    # ---- E4 층별 기울기 (그림 3a,b 구성): L=12, d=128
    e4 = {}
    for arch in ("post", "pre"):
        rs = per_seed(128, 12, arch, params=("w1", "w2"))
        for p in ("w1", "w2"):
            G = np.stack([r["grad"][p] for r in rs])         # (seeds, L)
            e4[f"{arch}_{p}"] = dict(mean=G.mean(0).tolist(), std=G.std(0, ddof=1).tolist(),
                                     top_over_bottom=float(G.mean(0)[-1] / G.mean(0)[0]),
                                     per_layer_factor=float(np.exp(np.polyfit(np.arange(12), np.log(G.mean(0)), 1)[0])))
    out["layerwise_L12"] = e4

    # ---- E4b 층별 기울기, 원문 그림 3(a,b) 구성(L=6)과 "expected gradient"(K=16 미니배치 평균)
    e4b = {}
    for arch in ("post", "pre"):
        rs = per_seed(128, 6, arch, params=("w1", "w2"))
        ex = [M.expected_grad_profile(M.init_model(128, 6, seed=s), arch, K=16, seed=s) for s in range(4)]
        for p in ("w1", "w2"):
            G = np.stack([r["grad"][p] for r in rs]); E = np.stack([e[p] for e in ex])
            e4b[f"{arch}_{p}"] = dict(per_batch_mean=G.mean(0).tolist(), expected_mean=E.mean(0).tolist(),
                                      per_batch_top_over_bottom=float(G.mean(0)[-1] / G.mean(0)[0]),
                                      expected_top_over_bottom=float(E.mean(0)[-1] / E.mean(0)[0]))
    out["layerwise_L6_expected"] = e4b

    # ---- E5 realistic 설정
    e5 = {"Ls": [4, 8, 16, 24]}
    for arch in ("post", "pre"):
        G = np.array([last_w2(per_seed(128, L, arch, paper=False)) for L in e5["Ls"]])
        e5[arch] = dict(mean=G.mean(1).tolist(), std=G.std(1, ddof=1).tolist(), **slope_with_ci(np.array(e5["Ls"]), G, rng))
    rs = per_seed(128, 12, "post", paper=False); rp = per_seed(128, 12, "pre", paper=False)
    for arch, rr in (("post", rs), ("pre", rp)):
        G = np.stack([r["grad"]["w2"] for r in rr])
        e5[f"layerwise_{arch}_top_over_bottom"] = float(G.mean(0)[-1] / G.mean(0)[0])
    out["realistic"] = e5

    # ---- E8 마지막 LN 제거 (Pre)
    Gn = np.array([last_w2(per_seed(128, L, "pre", final_ln=False)) for L in Ls])
    out["pre_without_final_ln"] = dict(Ls=Ls, mean=Gn.mean(1).tolist(), std=Gn.std(1, ddof=1).tolist(),
                                       **{"slope_L>=8": slope_with_ci(np.array(Ls[3:]), Gn[3:], rng)})

    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("saved results.json")


if __name__ == "__main__":
    main()
