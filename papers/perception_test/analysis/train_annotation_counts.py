"""R4: 학습 주석(train_annotations.zip, 26.2 MB, 압축 해제 132 MB)의 주석 수와 분류 수를 논문 표 3과 대조한다.
영상 ID와 문항 원문은 출력하지 않고 집계만 낸다. 큰 JSON을 영상 하나씩 raw_decode로 읽어 메모리를 줄인다.
입력: data/train_annotations/all_train.json (공개 zip을 bsdtar로 풀어 둔 것: deflate64라 unzip 불가). 출력: train_annotation_counts_results.json
"""
import collections, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, "..", "data", "train_annotations", "all_train.json"), encoding="utf-8").read()
dec = json.JSONDecoder()
i = s.index("{") + 1
KEYS = ["object_tracking", "point_tracking", "action_localisation", "sound_localisation", "mc_question", "grounded_question"]
nvid = 0
ann = collections.Counter(); vids = collections.Counter()
labels = {k: collections.Counter() for k in ("object_tracking", "action_localisation", "sound_localisation")}
mcq = collections.Counter(); gq = collections.Counter()
cup = cam = 0
step = collections.Counter()  # 물체 궤적 프레임 간격 / 영상 fps
occl = occl_tot = 0
sound_vis = sound_tot = 0
frames = []
while True:
    while s[i] in " \n\t,":
        i += 1
    if s[i] == "}":
        break
    _, i = dec.raw_decode(s, i)
    while s[i] in " \n\t:":
        i += 1
    v, i = dec.raw_decode(s, i)
    nvid += 1
    m = v["metadata"]
    cup += m.get("is_cup_game", 0); cam += m.get("is_camera_moving", 0)
    frames.append(m["num_frames"] / m["frame_rate"])
    for k in KEYS:
        lst = v.get(k) or []
        if lst:
            vids[k] += 1
            ann[k] += len(lst)
        if k in labels:
            for a in lst:
                labels[k][a["label"]] += 1
    for t in v.get("object_tracking") or []:
        occl_tot += 1; occl += t.get("is_occluder", 0)
        f = t["frame_ids"]
        if len(f) > 1:
            step[round((f[1] - f[0]) / m["frame_rate"], 2)] += 1
    for a in v.get("sound_localisation") or []:
        sound_tot += 1; sound_vis += a.get("is_visible", 0)
    for q in v.get("mc_question") or []:
        mcq[q["question"]] += 1
    for q in v.get("grounded_question") or []:
        gq[q["question"]] += 1
PAPER = {"object_tracking": (5101, 189940, 11609), "point_tracking": (None, 8647, 145), "action_localisation": (63, 73503, 11353),
         "sound_localisation": (16, 137128, 11433), "mc_question": (132, 38060, 10361), "grounded_question": (34, 6086, 3063)}
uniq = {"object_tracking": len(labels["object_tracking"]), "action_localisation": len(labels["action_localisation"]),
        "sound_localisation": len(labels["sound_localisation"]), "mc_question": len(mcq), "grounded_question": len(gq), "point_tracking": None}
res = {"n_train_videos": nvid, "cup_game_share": cup / nvid, "camera_moving_share": cam / nvid, "mean_video_len_s": sum(frames) / nvid,
       "table": {}}
for k, (pc, pa, pv) in PAPER.items():
    res["table"][k] = {"train_annotations": ann[k], "train_videos": vids[k], "train_unique_classes": uniq[k],
                       "paper_all_classes": pc, "paper_all_annotations": pa, "paper_all_videos": pv,
                       "annotations_per_video_train": ann[k] / max(1, vids[k]), "annotations_per_video_paper_all": pa / pv,
                       "train_share_of_paper_annotations": ann[k] / pa, "train_share_of_paper_videos": vids[k] / pv}
res["object_track_frame_step_sec_counts"] = {str(k): v for k, v in step.most_common(5)}
res["occluder_share_of_object_tracks"] = occl / occl_tot
res["sound_segment_visible_share"] = sound_vis / sound_tot
res["note"] = "논문 표 3은 전 분할(학습·검증·시험) 합계로 읽힌다. 학습 분할만으로는 합계와 직접 같을 수 없고, 영상당 평균과 분류 수(학습 분할에 모두 나타나는지)로 대조한다."
json.dump(res, open(os.path.join(HERE, "train_annotation_counts_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
