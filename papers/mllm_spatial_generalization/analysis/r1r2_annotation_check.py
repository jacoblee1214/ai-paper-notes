"""R1·R2: 공개 평가 주석(HF Vegetebird/CA-MLLM, evaluation/threedod)의 리사이즈 처리와 클래스별 정답 수.

데이터는 폴더 `data/`(gitignore)에 받아 둔 JSON(s1_*.json = 단일 프레임 mini val, s4_*.json = 4프레임 val)을 읽는다.
  R1a. cam2img가 저장소 save_scannet_resize.py의 변환(f*s, 주점 s*c + 패딩/-크롭 오프셋)과 맞는가
  R1b. 확대(s>1)에서 시야 밖으로 나간 정답 상자가 제거되는가 (상자 수·중심의 영상 안 비율)
  R1c. 정답 레이블 "towel"과 평가 코드 cate31의 "towl"
  R2.  클래스별 정답 상자 수·영상 수와 그림 6(20개 클래스)의 클래스 평균 F1 표준 오차
실행: OMP_NUM_THREADS=1 python3 r1r2_annotation_check.py   (analysis/ 폴더에서, numpy만)
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
W, H = 1296, 968  # ScanNet 영상 크기(cam2img 주점 647.75, 483.75와 일치)
CATE20 = ["chair", "pillow", "cabinet", "table", "lamp", "couch", "desk", "stand", "bed", "backpack",
          "bathtub", "ottoman", "dresser", "bin", "toilet", "refrigerator", "stove", "microwave", "monitor", "computer"]
CATE31_EXTRA = ["window", "shelf", "curtain", "plant", "stairs", "picture", "book", "bottle", "lamp", "towl", "sink"]


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def size_of(k0):
    """영상 크기. fx < 700이면 640x480(ScanNet 저해상도 영상 일부), 아니면 1296x968."""
    return (640, 480) if k0[0][0] < 700 else (W, H)


def expected_k(k0, s):
    """save_scannet_resize.py의 augment_image_and_intrinsics와 같은 기하(영상마다 자기 크기로)."""
    w, h = size_of(k0)
    nh, nw = int(round(h * s)), int(round(w * s))
    if nh >= h and nw >= w:
        top, left = (nh - h) // 2, (nw - w) // 2
        return s * k0[0][0], s * k0[1][1], s * k0[0][2] - left, s * k0[1][2] - top
    pt, pl = (h - nh) // 2, (w - nw) // 2
    return s * k0[0][0], s * k0[1][1], s * k0[0][2] + pl, s * k0[1][2] + pt


def r1(prefix, scales):
    base = load(f"{prefix}_val")
    out = {"n_docs": len(base), "n_boxes": sum(len(x["boxes"]) for x in base), "scales": {}}
    for s in scales:
        d = load(f"{prefix}_{s}")
        err = 0.0
        for a, b in zip(base, d):
            exp = expected_k(a["cam2img"], s)
            got = (b["cam2img"][0][0], b["cam2img"][1][1], b["cam2img"][0][2], b["cam2img"][1][2])
            err = max(err, max(abs(e - g) for e, g in zip(exp, got)))
        same_boxes = all(a["boxes"] == b["boxes"] for a, b in zip(base, d))
        same_conv = all(a["conversations"] == b["conversations"] for a, b in zip(base, d))
        # 중심의 영상 안 비율. 상자 좌표는 카메라 좌표(x 오른쪽, y 아래, z 앞)로 보이는 열 순서이고, z>0 비율이 99.8%라 그렇게 읽는다.
        inside = tot = 0
        for a, b in zip(base, d):
            k = b["cam2img"]
            for bx in b["boxes"]:
                X, Y, Z = bx["bbox_3d"][:3]
                tot += 1
                if Z > 0:
                    u, v = k[0][0] * X / Z + k[0][2], k[1][1] * Y / Z + k[1][2]
                    w_, h_ = size_of(a["cam2img"])  # 크기는 원본 영상 기준(리사이즈 뒤에도 같은 크기)
                    inside += int(0 <= u < w_ and 0 <= v < h_)
        out["scales"][str(s)] = {"cam2img_max_abs_err_vs_script": err, "boxes_identical_to_val": same_boxes,
                                 "prompt_identical_to_val": same_conv, "n_boxes": sum(len(x["boxes"]) for x in d),
                                 "center_in_image_frac": inside / tot}
    # s=1.0도 같은 식으로
    inside = tot = 0
    for b in base:
        k = b["cam2img"]
        for bx in b["boxes"]:
            X, Y, Z = bx["bbox_3d"][:3]
            tot += 1
            if Z > 0:
                u, v = k[0][0] * X / Z + k[0][2], k[1][1] * Y / Z + k[1][2]
                w_, h_ = size_of(k)
                inside += int(0 <= u < w_ and 0 <= v < h_)
    out["scales"]["1.0"] = {"center_in_image_frac": inside / tot}
    return out


def counts(prefix):
    d = load(f"{prefix}_val")
    nbox, ndoc = Counter(), Counter()
    for x in d:
        labs = [b["label"] for b in x["boxes"]]
        nbox.update(labs)
        ndoc.update(set(labs))
    return d, nbox, ndoc


def se_table(nbox, classes, F=0.4):
    n = np.array([nbox.get(c, 0) for c in classes], dtype=float)
    # 정답이 없는 클래스는 F1 = 0(분산 0)이라 SE에 기여하지 않고 평균 분모에는 들어간다.
    var = np.where(n > 0, F * (1 - F) / np.maximum(n, 1), 0.0)
    return 100 * float(np.sqrt(var.sum()) / len(classes))


def main():
    res = {"R1": {"single_frame": r1("s1", [0.8, 1.2, 0.5, 1.5]), "four_frames": r1("s4", [0.8, 1.2])}}
    for key, prefix in (("single_frame", "s1"), ("four_frames", "s4")):
        d, nbox, ndoc = counts(prefix)
        r2 = {"n_docs": len(d), "n_boxes": sum(nbox.values()), "n_labels": len(nbox)}
        r2["per_class_cate20"] = {c: [nbox.get(c, 0), ndoc.get(c, 0)] for c in CATE20}
        r2["cate20_boxes_min_median_max"] = [int(min(nbox.get(c, 0) for c in CATE20)),
                                              float(np.median([nbox.get(c, 0) for c in CATE20])),
                                              int(max(nbox.get(c, 0) for c in CATE20))]
        r2["cate31_extra_counts"] = {c: nbox.get(c, 0) for c in CATE31_EXTRA}
        r2["label_towel_vs_towl"] = {"towel": nbox.get("towel", 0), "towl": nbox.get("towl", 0)}
        r2["se_class_mean_F1_points"] = {f"F={F}": {"cate20": se_table(nbox, CATE20, F),
                                                    "cate31_as_coded": se_table(nbox, CATE20 + CATE31_EXTRA, F)}
                                          for F in (0.2, 0.4, 0.6)}
        r2["se_assumed_N30_cate20_F0.4"] = 100 * float(np.sqrt(0.4 * 0.6 / 30 / 20))
        res.setdefault("R2", {})[key] = r2
    (HERE / "r1r2_annotation_check_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
