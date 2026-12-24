"""공개 저장소의 PointMotionBench 주석(HOT3D 2,475개, DAVIS 90개)만으로 캡션과 클립 길이를 점검한다.

실행: python3 -I analysis/caption_audit.py repo      (repo = allenai/molmo-motion 얕은 clone 경로)
읽는 파일: <repo>/pointmotionbench/hot3d/hot3d_annotations.json, <repo>/pointmotionbench/davis/davis_captions.json
모델 추론, 다운로드 없음. 결과: analysis/caption_audit_results.json
"""
import collections
import json
import re
import statistics
import sys
from pathlib import Path

repo = Path(sys.argv[1])
hot = json.loads((repo / "pointmotionbench/hot3d/hot3d_annotations.json").read_text())
dav = json.loads((repo / "pointmotionbench/davis/davis_captions.json").read_text())

# 결과(어디로, 어느 방향으로 갔는가)를 이미 말하는 표현: 도착 전치사구와 방향어
DEST = re.compile(r"\b(into|onto|to the|toward|towards|on the|in the|inside|from the|back|away|up|down|left|right|forward|backward|next to|beside|under|over|across|around)\b", re.I)
DIR = re.compile(r"\b(left|right|forward|backward|up|down|toward|towards|away|back)\b", re.I)
GOAL = re.compile(r"\b(into|onto|to the|toward|towards|in the|on the|inside|next to|beside|under|over|across)\b", re.I)

def verb(c):
    return c.strip().lower().split()[0] if c.strip() else ""

out = {}
caps = [v["caption"] for v in hot.values()]
nfr = [v["n_frames"] for v in hot.values()]
src = collections.Counter(v["source_clip"] for v in hot.values())
out["hot3d"] = {
    "n_entries": len(hot),
    "n_source_clips": len(src),
    "entries_per_source_clip_median": statistics.median(src.values()),
    "n_unique_captions": len(set(caps)),
    "top_verbs": collections.Counter(verb(c) for c in caps).most_common(10),
    "n_distinct_first_verbs": len({verb(c) for c in caps}),
    "frac_caption_with_destination_or_direction": round(sum(bool(DEST.search(c)) for c in caps) / len(caps), 3),
    "frac_caption_with_goal_phrase": round(sum(bool(GOAL.search(c)) for c in caps) / len(caps), 3),
    "frac_caption_with_direction_word": round(sum(bool(DIR.search(c)) for c in caps) / len(caps), 3),
    "n_frames_30fps": {
        "min": min(nfr), "median": statistics.median(nfr), "max": max(nfr),
        "p10": sorted(nfr)[len(nfr) // 10], "p90": sorted(nfr)[9 * len(nfr) // 10],
        "frac_le_17": round(sum(n <= 17 for n in nfr) / len(nfr), 3),
    },
}
# 미래 길이: 입력 H(1 또는 3)프레임 뒤. 30 fps 프레임 수 기준으로 2초(60프레임)까지 못 채우는 비율
for H in (1, 3):
    fut = [max(n - H, 0) / 30.0 for n in nfr]
    out["hot3d"][f"future_sec_H{H}_median"] = round(statistics.median(fut), 3)
    out["hot3d"][f"frac_future_ge_2s_H{H}"] = round(sum(f >= 2.0 for f in fut) / len(fut), 3)
dcaps = {k: v["description"] for k, v in dav.items()}
dv = list(dcaps.values())
out["davis"] = {
    "n": len(dv),
    "frac_caption_with_direction_word": round(sum(bool(DIR.search(c)) for c in dv) / len(dv), 3),
    "frac_caption_with_left_or_right": round(sum(bool(re.search(r"\b(left|right)\b", c, re.I)) for c in dv) / len(dv), 3),
    "frac_caption_with_goal_phrase": round(sum(bool(GOAL.search(c)) for c in dv) / len(dv), 3),
    "top_verbs": collections.Counter(c.split()[2] if len(c.split()) > 2 else "" for c in dv).most_common(8),
}
# 논문과 공개 자료의 클립 수 차이
out["paper_vs_release"] = {
    "paper_table4": {"HOT3D": 497, "WorldTrack": 155, "DAVIS": 90, "total": 742},
    "released_hf_readme": {"HOT3D": 2475, "WorldTrack": 155, "DAVIS": 90, "total": 2475 + 155 + 90},
    "hot3d_ratio": round(2475 / 497, 3),
    "paper_C1_subclips_2534_over_5": round(2534 / 5, 1),
    "released_over_5": 2475 / 5,
}
Path(__file__).with_name("caption_audit_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
