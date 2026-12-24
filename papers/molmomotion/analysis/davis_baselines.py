"""PointMotionBench DAVIS(90 시퀀스) 공개 3D 궤적으로 표 1의 Static·Extrapolate 행을 다시 계산한다.

입력: data/davis/<seq>_3d.npz (allenai/PointMotionBench에서 받은 DAVIS 3D 트랙 90개, 합계 15.5 MB, gitignore).
  받는 법은 README 참조. 모델 추론 없음. 결과: analysis/davis_baselines_results.json
프로토콜은 논문 C.4와 공식 코드(eval_pointmotionbench.py, trajectory_3d_dataset.py)에서 읽은 대로:
  - 시퀀스마다 정렬된 첫 객체만 평가(코드 _build_davis_bench_entries), 가시성은 isfinite
  - t0 = H-1, 미래는 t0+1부터 최대 F프레임
  - ADE는 (점, 프레임) 전체를 한꺼번에 평균, FDE는 마지막 유효 프레임의 점별 평균
  - PWT는 {1,2,5,10,20} cm 문턱 적중률의 평균
어느 프로토콜(프레임 수 상한, 시간 간격)이 인쇄된 Static 2.281/4.360/0.085를 재현하는지 비교한다.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TH = (0.01, 0.02, 0.05, 0.10, 0.20)
PAPER = {"Static": (2.281, 4.360, 0.085), "Extrapolate": (2.683, 5.741, 0.104)}


def load():
    seqs = {}
    for p in sorted(glob.glob(str(ROOT / "data/davis/*_3d.npz"))):
        name = os.path.basename(p)[:-7]
        d = np.load(p, allow_pickle=True)["points_3d"].item()
        k = sorted(d.keys())[0]
        seqs[name] = (d[k].astype(np.float64), len(d))
    return seqs


def clip_metrics(P, H, F, stride, method):
    """P: (N,T,3). 한 시퀀스의 (오차 배열, 마지막 프레임 오차 배열)을 돌려준다."""
    t0 = (H - 1) * stride
    fut = np.arange(t0 + stride, P.shape[1], stride)[:F]
    if len(fut) == 0:
        return None
    vis0 = np.isfinite(P[:, t0]).all(-1)
    if vis0.sum() == 0:
        return None
    if method == "static":
        pred = np.repeat(P[:, t0][:, None], len(fut), 1)
    elif method == "extrap_last2":  # 마지막 두 입력 프레임의 속도
        v = (P[:, t0] - P[:, t0 - stride]) / stride
        pred = P[:, t0][:, None] + v[:, None] * (fut - t0)[None, :, None]
    else:  # 가장 오래된 입력 프레임과 t0 사이 등속
        t_old = t0 - (H - 1) * stride
        v = (P[:, t0] - P[:, t_old]) / ((H - 1) * stride) if H > 1 else np.zeros_like(P[:, t0])
        pred = P[:, t0][:, None] + v[:, None] * (fut - t0)[None, :, None]
    gt = P[:, fut]
    ok = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1) & vis0[:, None]
    err = np.linalg.norm(pred - gt, axis=-1)
    return err[ok], err[:, -1][ok[:, -1]], len(fut)


def agg(parts):
    e = np.concatenate([p[0] for p in parts])
    f = np.concatenate([p[1] for p in parts])
    pwt = float(np.mean([(e < t).mean() for t in TH]))
    return float(e.mean()), float(f.mean()), pwt


def main():
    seqs = load()
    out = {"n_sequences": len(seqs), "n_multi_object_sequences": sum(n > 1 for _, n in seqs.values()), "variants": {}}
    variants = {
        "native frames, F=30 (공식 코드 기본)": dict(F=30, stride=1),
        "native frames, 가능한 전부": dict(F=10**6, stride=1),
        "24->15 fps 간격(stride 1.6 ~ 2), F=30": dict(F=30, stride=2),
    }
    for vname, vp in variants.items():
        out["variants"][vname] = {}
        for method, H in (("static", 1), ("static", 3), ("extrap", 3), ("extrap_last2", 3)):
            parts = [clip_metrics(P, H, vp["F"], vp["stride"], method) for P, _ in seqs.values()]
            parts = [p for p in parts if p]
            a = agg(parts)
            out["variants"][vname][f"{method}_H{H}"] = {"ADE": round(a[0], 3), "FDE": round(a[1], 3), "PWT": round(a[2], 3), "n_clips": len(parts)}
    # 클립 단위 평균(점 가중이 아닌)과 상위 클립 기여
    dropped = [n for n, (P, _) in seqs.items() if clip_metrics(P, 1, 30, 1, "static") is None]
    out["dropped_sequences_static_H1"] = dropped
    parts = {n: clip_metrics(P, 1, 30, 1, "static") for n, (P, _) in seqs.items()}
    parts = {n: p for n, p in parts.items() if p}
    per_clip_ade = {n: float(p[0].mean()) for n, p in parts.items()}
    vals = np.array(list(per_clip_ade.values()))
    names = list(per_clip_ade)
    order = np.argsort(-vals)
    out["static_H1"] = {
        "pooled_ADE": round(agg(list(parts.values()))[0], 3),
        "clip_mean_ADE": round(float(vals.mean()), 3),
        "clip_median_ADE": round(float(np.median(vals)), 3),
        "top5_clips": [(names[i], round(float(vals[i]), 2)) for i in order[:5]],
        "share_of_pooled_error_top5_clips": round(float(sum(parts[names[i]][0].sum() for i in order[:5]) / sum(p[0].sum() for p in parts.values())), 3),
        "n_clips_ADE_over_5m": int((vals > 5).sum()),
    }
    out["per_clip_static_H1_ADE"] = {n: round(v, 3) for n, v in sorted(per_clip_ade.items(), key=lambda kv: -kv[1])}
    rng = np.random.default_rng(0)
    boots = []
    keys = list(parts)
    for _ in range(2000):
        idx = rng.integers(0, len(keys), len(keys))
        boots.append(agg([parts[keys[i]] for i in idx])[0])
    out["static_H1"]["pooled_ADE_bootstrap_95ci_by_clip"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
    # 깊이 규모: 시퀀스 중앙 깊이
    z = np.array([np.nanmedian(np.abs(P[..., 2])) for P, _ in seqs.values()])
    out["depth_median_m"] = {"p25": round(float(np.percentile(z, 25)), 2), "p50": round(float(np.percentile(z, 50)), 2), "p75": round(float(np.percentile(z, 75)), 2), "max": round(float(z.max()), 1), "n_over_30m": int((z > 30).sum())}
    # 다중 객체 시퀀스: 평가는 정렬된 첫 객체만, 캡션은 시퀀스 전체를 묘사
    ex = []
    for n in sorted(seqs):
        d = np.load(ROOT / f"data/davis/{n}_3d.npz", allow_pickle=True)["points_3d"].item()
        if len(d) > 1:
            ex.append({"seq": n, "evaluated_object": sorted(d)[0], "objects": sorted(d)})
    out["multi_object_examples"] = ex[:8]
    out["paper_table1_printed"] = PAPER
    (ROOT / "analysis/davis_baselines_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
