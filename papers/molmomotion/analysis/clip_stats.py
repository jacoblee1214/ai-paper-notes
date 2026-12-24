"""MolmoMotion-1M 공개 주석(clips.json)으로 표 3의 클립 수와 클립 길이 분포를 다시 센다.

입력: data/m1m/<corpus>_clips.json (allenai/molmo-motion-1m의 annotations/에서 받은 6개, 합계 85 MB, gitignore).
  molmospaces는 59 MB라 받지 않았다. 모델 추론 없음. 결과: analysis/clip_stats_results.json
구간은 양끝 포함 프레임 번호이고 fps는 항목마다 적혀 있다(코드 clip_segments.py 설명).
단계 1은 H=3 입력 + F=8 미래 = 11프레임, 단계 2는 H=3 + F=30(공개 체크포인트) = 33프레임 이상이 있어야 목표를 다 채운다.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_T3 = {"egodex": 160_000, "hdepic": 21_000, "xperience": 500_000, "droid": 27_000, "ytvis": 2_000, "stereo4d": 70_000}
out = {}
for name in ["egodex", "hdepic", "xperience", "stereo4d", "ytvis", "droid"]:
    d = json.loads((ROOT / f"data/m1m/{name}_clips.json").read_text())
    lens_frames, lens_sec = [], []
    for e in d:
        fps = e.get("fps") or 15
        for segs in e["clips_by_object"].values():
            for s, t in segs:
                n = t - s + 1
                lens_frames.append(n)
                lens_sec.append(n / fps)
    n = len(lens_frames)
    fps_set = sorted({e.get("fps") for e in d}, key=lambda x: (x is None, x))
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    out[name] = {
        "n_video_entries": len(d),
        "n_object_clips": n,
        "paper_table3_clips": PAPER_T3[name],
        "ratio_released_over_paper": round(n / PAPER_T3[name], 2),
        "fps_values": fps_set[:5],
        "median_len_sec": round(statistics.median(lens_sec), 2),
        "p10_p90_len_sec": [round(q(lens_sec, 0.1), 2), round(q(lens_sec, 0.9), 2)],
        "frac_ge_11_frames": round(sum(x >= 11 for x in lens_frames) / n, 3),
        "frac_ge_33_frames": round(sum(x >= 33 for x in lens_frames) / n, 3),
        "frac_ge_35_frames": round(sum(x >= 35 for x in lens_frames) / n, 3),
        "has_caption": round(sum(bool(e.get("caption")) for e in d) / len(d), 3),
    }
tot5 = sum(out[k]["n_object_clips"] for k in ["egodex", "hdepic", "xperience", "stereo4d", "ytvis"])
out["five_corpus_total_object_clips"] = tot5
out["five_corpus_total_paper_table3"] = sum(PAPER_T3[k] for k in ["egodex", "hdepic", "xperience", "stereo4d", "ytvis"])
out["paper_table3_total_with_molmospaces_185k"] = sum(PAPER_T3.values()) + 185_000
# 단계 2 가중 평균: 제곱근 가중 혼합(논문 D.3)으로 본 길이 33 이상 비율
w = {k: out[k]["n_object_clips"] ** 0.5 for k in ["egodex", "hdepic", "xperience", "stereo4d", "ytvis"]}
sw = sum(w.values())
out["sqrt_mix_frac_ge_33_frames"] = round(sum(w[k] / sw * out[k]["frac_ge_33_frames"] for k in w), 3)
out["sqrt_mix_weights"] = {k: round(v / sw, 3) for k, v in w.items()}
(ROOT / "analysis/clip_stats_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
