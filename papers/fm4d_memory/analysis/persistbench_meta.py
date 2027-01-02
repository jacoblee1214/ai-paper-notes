"""R4: PersistBench HF 데이터셋의 사례별 메타데이터(data.db, sqlite3 읽기 전용)에서 범주별 사례 수, 정적/동적,
가시 구간 표집 모수, FOV, use_stationary 분포를 계산한다. 모델 추론·학습·난수 없음(닫힌 식과 집계뿐).
입력: ../data/hf/data.db, ../data/leaderboard/{scores.csv,benchmark_cases.json} (gitignore). 출력: persistbench_meta_results.json
(파생 통계만. 경로·영상 ID·uid는 저장하지 않는다)."""
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
DB = HERE.parent / "data/hf/data.db"
LB = HERE.parent / "data/leaderboard"
OUT = HERE / "persistbench_meta_results.json"
Z = 1.96


def q(c, s):
    return c.execute(s).fetchall()


def main():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cols = [r[1] for r in q(c, "pragma table_info(data)")]
    rows = [dict(zip(cols, r)) for r in q(c, "select * from data")]
    res = {"columns": cols, "n_rows": len(rows)}
    res["n_success"] = sum(r["success"] for r in rows)
    res["n_error_msg"] = sum(1 for r in rows if r["error_msg"])
    res["uid_unique_per_subset"] = len({(r["subset"], r["uid"]) for r in rows}) == len(rows)
    res["overlap_mode"] = dict(Counter(r["overlap_mode"] for r in rows))
    res["use_stationary_by_subset"] = {s: dict(Counter(r["use_stationary"] for r in rows if r["subset"] == s)) for s in ("dynamic", "static")}
    cases = json.load(open(LB / "benchmark_cases.json"))["cases"]
    ids = {f"{r['subset']}__{r['uid']}": r["subset"] for r in rows}
    res["cases_json_match"] = {"same_keys": set(ids) == set(cases), "same_subset_label": all(cases[k] == v for k, v in ids.items() if k in cases)}

    # 범주
    sub = {s: [r for r in rows if r["subset"] == s] for s in ("dynamic", "static")}
    cat = {}
    for s, rs in sub.items():
        cnt = Counter(r["category"] for r in rs)
        cat[s] = {}
        for k, n in cnt.most_common():
            vids = {r["youtube_id"] for r in rs if r["category"] == k}
            clips = {r["uid"].rsplit("_obj_", 1)[0] for r in rs if r["category"] == k}
            cat[s][k] = {"n": n, "share": n / len(rs), "n_videos": len(vids), "n_clips": len(clips),
                         "half_width_pp_sd0.5": 100 * Z * 0.5 / math.sqrt(n)}
    res["category"] = cat
    names = {k for s in cat for k in cat[s]}
    res["n_category_names"] = len(names)
    res["n_category_cells"] = sum(len(cat[s]) for s in cat)
    res["category_names"] = sorted(names)
    res["category_source"] = dict(Counter(r["category_source"] for r in rows))
    # 같은 이름이 두 부분집합에 있는 범주
    res["shared_names"] = sorted(set(cat["dynamic"]) & set(cat["static"]))
    # 범주 간 최소 검출 차이(사례 수준 SD 상한 0.5, 독립 가정)
    mdd = {}
    for s in cat:
        ks = list(cat[s])
        mdd[s] = {f"{a} vs {b}": 100 * Z * 0.5 * math.sqrt(1 / cat[s][a]["n"] + 1 / cat[s][b]["n"]) for i, a in enumerate(ks) for b in ks[i + 1:]}
    res["min_detectable_gap_pp"] = mdd

    # 군집 (03 §8 대조)
    vid_n = Counter(r["youtube_id"] for r in rows)
    clip_of = [r["uid"].rsplit("_obj_", 1)[0] for r in rows]
    vs = {s: {r["youtube_id"] for r in rs} for s, rs in sub.items()}
    res["clusters"] = {"n_videos": len(vid_n), "n_clips": len(set(clip_of)), "mean_cases_per_video": len(rows) / len(vid_n),
                       "max_cases_per_video": max(vid_n.values()), "max_share": max(vid_n.values()) / len(rows),
                       "top10_share": sum(v for _, v in vid_n.most_common(10)) / len(rows),
                       "videos_static": len(vs["static"]), "videos_dynamic": len(vs["dynamic"]), "videos_both": len(vs["static"] & vs["dynamic"]),
                       "size_weighted_mean_cluster_m": sum(v * v for v in vid_n.values()) / len(rows)}
    res["clips_with_more_than_one_object"] = sum(1 for _, v in Counter(clip_of).items() if v > 1)
    # YouTube 주제 범주(uid 접두)
    yt = Counter(r["uid"].split("_" + r["youtube_id"])[0] for r in rows)
    res["source_topic_counts"] = dict(yt.most_common())

    # 프레임 수, FOV, use_stationary
    res["frame_count"] = {s: dict(sorted(Counter(r["frame_count"] for r in rs).items())) for s, rs in sub.items()}
    fov = {}
    for s, rs in sub.items():
        a = np.array([r["fov"] for r in rs])
        se = (40 / math.sqrt(12)) / math.sqrt(len(a))
        fov[s] = {"min": a.min(), "max": a.max(), "mean": a.mean(), "sd": a.std(ddof=1), "median": float(np.median(a)),
                  "expected_mean_uniform_50_90": 70.0, "z_of_mean": (a.mean() - 70) / se,
                  "ks_p_uniform": float(stats.kstest((a - 50) / 40, "uniform").pvalue),
                  "deciles": [float(x) for x in np.percentile(a, range(10, 100, 10))]}
    res["fov"] = fov
    allf = np.array([r["fov"] for r in rows]); wr = np.array([r["window_ratio"] for r in rows]); wm = np.array([r["window_move_ratio"] for r in rows])
    res["fov_vs_window_ratio_spearman"] = {"rho": float(stats.spearmanr(allf, wr)[0]), "p": float(stats.spearmanr(allf, wr)[1])}
    res["fov_vs_window_move_spearman"] = {"rho": float(stats.spearmanr(allf, wm)[0]), "p": float(stats.spearmanr(allf, wm)[1])}
    res["fov_by_category_mean"] = {f"{s}/{k}": float(np.mean([r["fov"] for r in sub[s] if r["category"] == k])) for s in cat for k in cat[s]}

    # 가시 구간 표집 모수: 코드 기본값 period_min 0.2, period_max 0.8, max_ratio 0.6, 시작 가시 창 = period_min + move
    vis = {}
    for s, rs in sub.items():
        w = np.array([r["window_ratio"] for r in rs]); m = np.array([r["window_move_ratio"] for r in rs])
        tail = 0.8 - m - w  # 마지막 안 보이는 구간의 정규화 길이(window_ratio, move 모수에서 역산한 표집 계획값)
        pre = 0.2 + m        # 첫 가시 프레임(표집 계획) 이전 정규화 위치
        vis[s] = {"window_ratio": {"min": w.min(), "median": float(np.median(w)), "mean": w.mean(), "max": w.max(), "frac_at_0.1_floor": float(np.mean(w <= 0.1 + 1e-12))},
                  "window_move_ratio": {"min": m.min(), "median": float(np.median(m)), "mean": m.mean(), "max": m.max()},
                  "planned_tail_invisible_fraction": {"min": tail.min(), "median": float(np.median(tail)), "mean": tail.mean(), "max": tail.max()},
                  "planned_visible_start_fraction": {"median": float(np.median(pre)), "mean": pre.mean()},
                  "planned_seconds_if_T10": {"visible_median": float(np.median(w)) * 10, "tail_median": float(np.median(tail)) * 10},
                  "visible_share_of_scored_frames_mean": float(np.mean(w / (w + tail)))}
    res["visibility_plan"] = vis
    # 표집기 기본값(max_ratio 0.6, 하한 0.1)이 그대로라는 가정에서 window_ratio = clip(0.6 U, 0.1, 0.6)의 닫힌 식 기대값과 대조
    a, b = 0.1, 0.6
    p_floor = a / b
    mean_w = p_floor * a + (b * b - a * a) / (2 * b)
    ex2 = p_floor * a * a + (b ** 3 - a ** 3) / (3 * b)
    sd_w = math.sqrt(ex2 - mean_w ** 2)
    n = len(rows)
    floor_obs = float(np.mean(wr <= a + 1e-12))
    res["window_ratio_vs_sampler_default"] = {
        "floor_fraction_expected": p_floor, "floor_fraction_observed": floor_obs,
        "floor_z": (floor_obs - p_floor) / math.sqrt(p_floor * (1 - p_floor) / n),
        "mean_expected": mean_w, "mean_observed": float(wr.mean()), "mean_z": (float(wr.mean()) - mean_w) / (sd_w / math.sqrt(n)),
        "floor_observed_by_subset": {s: float(np.mean(np.array([r["window_ratio"] for r in rs]) <= a + 1e-12)) for s, rs in sub.items()}}
    res["paper_A5_medians_s"] = {"visible_both": 2.62, "invisible_dynamic": 2.50, "invisible_static": 2.62}
    res["sam3_confidence"] = {s: {"mean": float(np.mean([r["sam3_object_confidence"] for r in rs])), "min": float(min(r["sam3_object_confidence"] for r in rs))} for s, rs in sub.items()}
    res["dynamic_motion_standing_like"] = sum(1 for r in sub["dynamic"] if r["sam3_object_motion"] in ("static", "standing", "standing and slightly shifting position", "standing still (minor shifts)"))
    res["dynamic_motion_top"] = Counter(r["sam3_object_motion"] for r in sub["dynamic"]).most_common(5)

    # 리더보드 유효 사례 수와 범주 크기를 곱한 기대 유효 사례 수(유효 여부가 범주와 독립이라는 가정. 낙관적 상한에 가깝다)
    lb = list(csv.DictReader(open(LB / "scores.csv")))
    exp = {}
    for r in lb:
        if r["subset"] not in ("dynamic", "static"):
            continue
        v = int(r["motion_continuity_invisible_valid_cases"])
        for k, d in cat[r["subset"]].items():
            exp.setdefault(f"{r['subset']}/{k}", {})[r["model"]] = d["n"] * v / 1000
    res["expected_valid_cont_cases_per_category"] = {k: {"min_model": min(v, key=v.get), "min": min(v.values()), "max": max(v.values())} for k, v in exp.items()}
    # 그 기대 유효 사례 수로 본 95% 반폭(분산 상한 0.25): 가장 작은 범주들만
    res["smallest_cells_half_width_pp_at_min_valid"] = {k: 100 * Z * 0.5 / math.sqrt(max(v["min"], 1e-9)) for k, v in res["expected_valid_cont_cases_per_category"].items() if v["min"] < 30}
    json.dump(res, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: res[k] for k in ("n_rows", "n_success", "cases_json_match", "n_category_names", "n_category_cells", "shared_names", "clusters", "clips_with_more_than_one_object", "use_stationary_by_subset", "overlap_mode")}, indent=1))
    print(json.dumps(res["category"], indent=0)[:3000])
    print(json.dumps(res["fov"], indent=0)[:1500]); print(res["fov_vs_window_ratio_spearman"], res["fov_vs_window_move_spearman"])
    print(res["window_ratio_vs_sampler_default"]); print(res["expected_valid_cont_cases_per_category"]); print(res["smallest_cells_half_width_pp_at_min_valid"]); print(res["source_topic_counts"]); print(res["fov_by_category_mean"])


main()
