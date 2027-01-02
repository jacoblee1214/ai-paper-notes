"""R3: 식 4의 비례 상수 rho = ||t^ x R x~_r|| * Z_r / Z_t 를 실제 Sintel 정답 자세·깊이로 계산한다.
  s = ||t^ x R x~_r||  (t^ = t/||t||, 카메라만으로 정해짐), q = Z_r/Z_t, rho = s*q  (정적 점 가정의 Z_t = Z_r*(R x~_r)_z + t_z)
공식 SDK는 import하지 않고 .cam/.dpt 형식만 참고해 직접 읽는다. 학습·모델 추론·난수 없음.
입력(gitignore): ../data/sintel/training/camdata_left/<seq>/frame_XXXX.cam, ../data/sintel_depth/training/depth/<seq>/frame_000[12].dpt
출력: sintel_ratio_results.json (집계값만; 원자료·경로 없음)"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAM = HERE.parent / "data/sintel/training/camdata_left"
DEP = HERE.parent / "data/sintel_depth/training/depth"
OUT = HERE / "sintel_ratio_results.json"
# 공개 평가 코드(eval/relpose/metadata.py)의 Sintel 14개 시퀀스
EVAL14 = ["alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4", "market_2", "market_5", "market_6",
          "shaman_3", "sleeping_1", "sleeping_2", "temple_2", "temple_3"]
W, H = 1024, 436
SKY = 1e8  # 이보다 큰 깊이(1e11)는 하늘로 보고 제외
BINS = np.linspace(-3, 3, 121)  # log10 히스토그램
THR = dict(weak=0.3, strong=2.0, near_epipole=0.1)


def cam_read(f):
    with open(f, "rb") as fh:
        assert np.fromfile(fh, np.float32, 1)[0] == 202021.25
        K = np.fromfile(fh, "<f8", 9).reshape(3, 3)
        N = np.fromfile(fh, "<f8", 12).reshape(3, 4)
    return K, N


def depth_read(f):
    with open(f, "rb") as fh:
        assert np.fromfile(fh, np.float32, 1)[0] == 202021.25
        w = int(np.fromfile(fh, np.int32, 1)[0]); h = int(np.fromfile(fh, np.int32, 1)[0])
        return np.fromfile(fh, np.float32, -1).reshape(h, w).astype(np.float64)


def rel(Nr, Nt):
    """X_t = R X_r + t (둘 다 world->cam 외부 행렬 [R|t])."""
    R = Nt[:, :3] @ Nr[:, :3].T
    t = Nt[:, 3] - R @ Nr[:, 3]
    return R, t


def grid(K, step):
    u, v = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
    xr = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], 0).reshape(3, -1)
    return u, v, xr


def s_of(R, t, xr):
    th = t / np.linalg.norm(t)
    Rx = R @ xr
    return np.linalg.norm(np.cross(th[:, None], Rx, axis=0), axis=0), Rx


def epipole_in_image(R, t, K):
    C = -R.T @ t  # 대상 카메라 중심(기준 카메라 좌표)
    if abs(C[2]) < 1e-12:
        return False
    e = K @ (C / C[2])
    return bool(0 <= e[0] < W and 0 <= e[1] < H)


def hist(x):
    return np.histogram(np.clip(np.log10(np.maximum(x, 1e-12)), BINS[0], BINS[-1] - 1e-9), bins=BINS)[0]


def quant(h, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    c = np.cumsum(h)
    if c[-1] == 0:
        return [None] * len(qs)
    return [float(10 ** (BINS[np.searchsorted(c, q * c[-1])] )) for q in qs]  # 빈 오른쪽 경계(해상도 약 12%)


def main():
    seqs = sorted(os.listdir(CAM))
    cams = {}
    for s in seqs:
        fs = sorted(x for x in os.listdir(CAM / s) if x.endswith(".cam"))
        ks, ns = zip(*[cam_read(CAM / s / f) for f in fs])
        cams[s] = (np.array(ks), np.array(ns))
    res = {"n_sequences": len(seqs), "n_frames": int(sum(len(v[0]) for v in cams.values())), "thresholds": THR,
           "sky_cutoff": SKY}

    # ---- 1. 깊이 규약 확인(z-깊이 대 반경 거리): 프레임 1과 2의 깊이가 모두 있는 세 시퀀스
    conv = {}
    for s in ("sleeping_1", "temple_3", "market_5"):
        K, N = cams[s][0][0], cams[s][1]
        d1, d2 = depth_read(DEP / s / "frame_0001.dpt"), depth_read(DEP / s / "frame_0002.dpt")
        R, t = rel(N[0], N[1])
        u, v, xr = grid(K, 2)
        Z = d1[::2, ::2].reshape(-1)
        ok = Z < SKY
        out = {}
        for name, Zr in (("z_depth", Z), ("radial", Z / np.linalg.norm(xr, axis=0))):
            X = (R @ (xr * Zr)) + t[:, None]
            zt = X[2]
            ut = K[0, 0] * X[0] / zt + K[0, 2]; vt = K[1, 1] * X[1] / zt + K[1, 2]
            m = ok & (zt > 0) & (ut >= 0) & (ut <= W - 1) & (vt >= 0) & (vt <= H - 1)
            meas = d2[np.rint(vt[m]).astype(int), np.rint(ut[m]).astype(int)]
            pred = zt[m] if name == "z_depth" else np.linalg.norm(X[:, m], axis=0)
            good = meas < SKY
            e = np.abs(meas[good] - pred[good]) / pred[good]
            out[name] = {"n": int(good.sum()), "median_rel_err": float(np.median(e)), "p90_rel_err": float(np.percentile(e, 90))}
        conv[s] = out
    res["depth_convention_check"] = conv
    zbetter = sum(conv[s]["z_depth"]["median_rel_err"] < conv[s]["radial"]["median_rel_err"] for s in conv)
    res["depth_is_z_in_n_of_3"] = int(zbetter)

    # ---- 2. 카메라만: 모든 프레임 참조, 간격 g의 쌍에서 s 분포 (격자 4화소 간격)
    gaps = (1, 2, 5, 10)
    cam_only = {}
    per_seq_cam = {}
    for g in gaps:
        h_all = np.zeros(len(BINS) - 1); n_pairs = 0; epi = 0; near_frac = []; ratio_b = []
        for s in seqs:
            Ks, Ns = cams[s]
            u, v, xr = grid(Ks[0], 4)
            for r in range(len(Ns) - g):
                R, t = rel(Ns[r], Ns[r + g])
                if np.linalg.norm(t) < 1e-9:
                    continue
                sv, _ = s_of(R, t, xr)
                h_all += hist(sv)
                near_frac.append(float(np.mean(sv < THR["near_epipole"])))
                epi += epipole_in_image(R, t, Ks[r]); n_pairs += 1
                if g == 1:
                    per_seq_cam.setdefault(s, []).append((float(np.mean(sv < THR["near_epipole"])), float(np.linalg.norm(t)),
                                                          bool(epipole_in_image(R, t, Ks[r])), float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))))
        cam_only[f"gap{g}"] = {"n_pairs": n_pairs, "s_quantiles_5_25_50_75_95": quant(h_all), "s_max_bin_upper": float(10 ** BINS[np.nonzero(h_all)[0].max() + 1]),
                               "mean_fraction_s_lt_0.1": float(np.mean(near_frac)), "epipole_in_image_fraction": epi / n_pairs}
    res["camera_only_s"] = cam_only
    res["camera_only_gap1_per_sequence"] = {s: {"n_pairs": len(x), "mean_fraction_s_lt_0.1": float(np.mean([a[0] for a in x])),
                                                 "epipole_in_image_fraction": float(np.mean([a[2] for a in x])),
                                                 "median_baseline": float(np.median([a[1] for a in x])),
                                                 "median_rotation_deg": float(np.median([a[3] for a in x]))} for s, x in per_seq_cam.items()}

    # ---- 3. 깊이 포함: 기준 = 각 시퀀스의 첫 프레임(VGGT의 기준 프레임), 대상 = 이후 모든 프레임 (격자 2화소 간격)
    gap_bins = [(1, 1), (2, 4), (5, 9), (10, 19), (20, 49)]
    hs = {k: {b: np.zeros(len(BINS) - 1) for b in ("s", "q", "rho")} for k in ("all", "eval14")}
    hs_gap = {gb: {b: np.zeros(len(BINS) - 1) for b in ("s", "q", "rho")} for gb in gap_bins}
    cnt_gap = {gb: dict(valid=0, weak=0, strong=0, pairs=0, base=[]) for gb in gap_bins}
    per_seq = {}
    seq_h = {}
    weak_cause = dict(weak=0, s_small=0, q_small=0, other=0)
    behind_tot = 0; tot_px = 0; sky_tot = 0; inside_tot = 0
    for s in seqs:
        Ks, Ns = cams[s]
        Zfull = depth_read(DEP / s / "frame_0001.dpt")
        Z = Zfull[::2, ::2].reshape(-1)
        sky = Z >= SKY
        medZ = float(np.median(Z[~sky]))
        u, v, xr = grid(Ks[0], 2)
        hh = {b: np.zeros(len(BINS) - 1) for b in ("s", "q", "rho")}
        nv = nw = nst = 0; pair_medians = []; bases = []
        for t_i in range(1, len(Ns)):
            R, t = rel(Ns[0], Ns[t_i])
            if np.linalg.norm(t) < 1e-9:
                continue
            sv, Rx = s_of(R, t, xr)
            Zt = Z * Rx[2] + t[2]
            ut = Ks[0][0, 0] * (Rx[0] * Z + t[0]) / Zt + Ks[0][0, 2]; vt = Ks[0][1, 1] * (Rx[1] * Z + t[1]) / Zt + Ks[0][1, 2]
            front = Zt > 1e-6
            inside = front & (ut >= 0) & (ut <= W - 1) & (vt >= 0) & (vt <= H - 1)
            m = inside & ~sky
            tot_px += Z.size; sky_tot += int(sky.sum()); behind_tot += int((~front & ~sky).sum()); inside_tot += int(m.sum())
            if m.sum() == 0:
                continue
            q = Z[m] / Zt[m]; rho = sv[m] * q
            for key, arr in (("s", sv[m]), ("q", q), ("rho", rho)):
                h = hist(arr); hh[key] += h; hs["all"][key] += h
                if s in EVAL14:
                    hs["eval14"][key] += h
                for gb in gap_bins:
                    if gb[0] <= t_i <= gb[1]:
                        hs_gap[gb][key] += h
            nv += rho.size; nw += int((rho < THR["weak"]).sum()); nst += int((rho > THR["strong"]).sum())
            pair_medians.append(float(np.median(rho))); bases.append(float(np.linalg.norm(t) / medZ))
            wk = rho < THR["weak"]
            weak_cause["weak"] += int(wk.sum())
            weak_cause["s_small"] += int((wk & (sv[m] < THR["weak"])).sum())
            weak_cause["q_small"] += int((wk & (sv[m] >= THR["weak"])).sum())
            for gb in gap_bins:
                if gb[0] <= t_i <= gb[1]:
                    c = cnt_gap[gb]; c["valid"] += rho.size; c["weak"] += int(wk.sum()); c["strong"] += int((rho > THR["strong"]).sum()); c["pairs"] += 1
                    c["base"].append(float(np.linalg.norm(t) / medZ))
        seq_h[s] = hh
        per_seq[s] = {"frames": len(Ns), "focal_px": float(Ks[0][0, 0]), "eval14": s in EVAL14, "sky_fraction_ref": float(sky.mean()),
                      "median_ref_depth": medZ, "rho_q05_q25_q50_q75_q95": quant(hh["rho"]), "s_median": quant(hh["s"], (0.5,))[0],
                      "q_q05_q50_q95": quant(hh["q"], (0.05, 0.5, 0.95)), "weak_fraction": nw / max(nv, 1), "strong_fraction": nst / max(nv, 1),
                      "median_baseline_over_depth": float(np.median(bases)) if bases else None, "n_pairs": len(pair_medians)}
    for d in per_seq.values():
        d["near_zero_baseline"] = bool(d["median_baseline_over_depth"] is None or d["median_baseline_over_depth"] < 1e-3)
    res["per_sequence_first_frame_ref"] = per_seq
    hs["nondegenerate"] = {b: sum(seq_h[x][b] for x in seqs if not per_seq[x]["near_zero_baseline"]) for b in ("s", "q", "rho")}
    res["near_zero_baseline_sequences"] = [x for x in seqs if per_seq[x]["near_zero_baseline"]]
    res["pooled_first_frame_ref"] = {k: {b: {"quantiles_5_25_50_75_95": quant(h[b]), "n": int(h[b].sum()),
                                             "min_bin_lower": float(10 ** BINS[np.nonzero(h[b])[0].min()]), "max_bin_upper": float(10 ** BINS[np.nonzero(h[b])[0].max() + 1])}
                                         for b in h} for k, h in hs.items()}
    for k in res["pooled_first_frame_ref"]:
        h = hs[k]["rho"]; n = h.sum()
        res["pooled_first_frame_ref"][k]["rho_fraction_weak_lt_0.3"] = float(h[BINS[1:] <= np.log10(THR["weak"]) + 1e-9].sum() / n)
        res["pooled_first_frame_ref"][k]["rho_fraction_strong_gt_2"] = float(h[BINS[:-1] >= np.log10(THR["strong"]) - 1e-9].sum() / n)
        res["pooled_first_frame_ref"][k]["rho_fraction_within_0.031_2.85"] = float(h[(BINS[:-1] >= np.log10(0.031) - 0.026) & (BINS[1:] <= np.log10(2.85) + 0.026)].sum() / n)
    res["weak_cause"] = {**weak_cause, "share_s_small": weak_cause["s_small"] / weak_cause["weak"], "share_q_small": weak_cause["q_small"] / weak_cause["weak"]}
    res["pixel_accounting_first_frame_ref"] = {"grid_pixels_x_pairs": tot_px, "sky_share": sky_tot / tot_px, "behind_target_share": behind_tot / tot_px,
                                               "used_share": inside_tot / tot_px}
    res["by_gap_first_frame_ref"] = {f"{a}-{b}": {"pairs": c["pairs"], "weak_fraction": c["weak"] / max(c["valid"], 1), "strong_fraction": c["strong"] / max(c["valid"], 1),
                                                   "rho_q05_q25_q50_q75_q95": quant(hs_gap[(a, b)]["rho"]), "s_median": quant(hs_gap[(a, b)]["s"], (0.5,))[0],
                                                   "q_q05_q50_q95": quant(hs_gap[(a, b)]["q"], (0.05, 0.5, 0.95)),
                                                   "median_baseline_over_depth": float(np.median(c["base"])) if c["base"] else None}
                                     for (a, b), c in cnt_gap.items()}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("depth_convention_check", "depth_is_z_in_n_of_3", "camera_only_s", "weak_cause", "pixel_accounting_first_frame_ref", "by_gap_first_frame_ref")}, indent=0)[:6000])
    print(json.dumps(res["pooled_first_frame_ref"], indent=0)[:3500])
    for s, d in per_seq.items():
        print(s, d["frames"], [round(x, 2) for x in d["rho_q05_q25_q50_q75_q95"]], round(d["weak_fraction"], 3), round(d["strong_fraction"], 3), d["median_baseline_over_depth"] and round(d["median_baseline_over_depth"], 3))


main()
