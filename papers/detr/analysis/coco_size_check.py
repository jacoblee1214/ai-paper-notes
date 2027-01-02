"""R2: COCO val2017 주석(영상 크기만)으로 DETR 평가 변환 후 크기와 FLOPs(G-MAC, 03의 닫힌 식 모형)를 계산한다.
학습·모델 실행 없음. 입력: ../data/coco/annotations/instances_val2017.json (gitignore). 결과: coco_size_results.json."""
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I는 스크립트 폴더를 경로에 넣지 않는다

from arith_checks import R50, R101, detr_macs

HERE = Path(__file__).parent
ANN = HERE.parent / "data/coco/annotations/instances_val2017.json"
OUT = HERE / "coco_size_results.json"


def resized(w, h, size=800, max_size=1333):
    """repo/datasets/transforms.py의 get_size_with_aspect_ratio를 그대로 옮긴 것. (oh, ow) 반환."""
    mn, mx = float(min(w, h)), float(max(w, h))
    if mx / mn * size > max_size:
        size = int(round(max_size * mn / mx))
    if (w <= h and w == size) or (h <= w and h == size):
        return h, w
    if w < h:
        return int(size * h / w), size
    return size, int(size * w / h)


def summarize(name, imgs, cache):
    sizes = [resized(i["width"], i["height"]) for i in imgs]
    n = len(sizes)
    mh, mw = sum(s[0] for s in sizes) / n, sum(s[1] for s in sizes) / n
    row = {"n": n, "mean_h": mh, "mean_w": mw, "mean_area": sum(h * w for h, w in sizes) / n,
           "mean_sqrt_area": sum((h * w) ** 0.5 for h, w in sizes) / n,
           "frac_max_clipped": sum(1 for i in imgs if max(i["width"], i["height"]) / min(i["width"], i["height"]) * 800 > 1333) / n,
           "frac_short_side_800": sum(1 for s in sizes if min(s) == 800) / n,
           "n_landscape": sum(1 for s in sizes if s[1] >= s[0])}
    for tag, blk, dc5 in (("R50", R50, False), ("DC5", R50, True), ("R101", R101, False)):
        per = []
        for s in sizes:
            key = (s, tag)
            if key not in cache:
                cache[key] = detr_macs(s[0], s[1], blk, dc5)["total"] / 1e9
            per.append(cache[key])
        at_mean = detr_macs(round(mh), round(mw), blk, dc5)["total"] / 1e9
        row[tag] = {"mean_of_flops_G": sum(per) / n, "flops_at_mean_size_G": at_mean,
                    "ratio_mean_over_atmean": sum(per) / n / at_mean, "min_G": min(per), "max_G": max(per),
                    "stdev_G": st.pstdev(per)}
    return row


def main():
    d = json.load(open(ANN))
    imgs = d["images"]
    by_json = imgs[:100]
    by_id = sorted(imgs, key=lambda i: i["id"])[:100]
    cache = {}
    res = {"n_images": len(imgs),
           "first100_json_order": summarize("json", by_json, cache),
           "first100_sorted_id": summarize("id", by_id, cache),
           "all5000": summarize("all", imgs, cache),
           "same_set_100": len({i["id"] for i in by_json} & {i["id"] for i in by_id})}
    # 100장 부분집합의 표본 변동: 5000장을 id순으로 50개 연속 블록(각 100장)으로 나눈 평균 G-MAC(R50)의 분포(결정적, 무작위 없음)
    ids = sorted(imgs, key=lambda i: i["id"])
    blocks = []
    for b in range(50):
        part = ids[b * 100:(b + 1) * 100]
        sz = [resized(i["width"], i["height"]) for i in part]
        blocks.append(sum(cache.get((s, "R50")) or detr_macs(s[0], s[1])["total"] / 1e9 for s in sz) / 100)
    res["block100_R50_mean_G"] = {"min": min(blocks), "max": max(blocks), "mean": sum(blocks) / 50, "stdev": st.pstdev(blocks)}
    # 부록 이름 목록: 입력 크기(원본) 분포 요약
    from collections import Counter
    c = Counter((i["width"], i["height"]) for i in imgs)
    res["top_orig_sizes"] = [[list(k), v] for k, v in c.most_common(6)]
    res["paper_target_G"] = {"R50": 86, "DC5": 187, "R101": 152}
    res["fit_size_03"] = [817, 1089]
    json.dump(res, open(OUT, "w"), indent=1)
    for k in ("first100_json_order", "first100_sorted_id", "all5000"):
        r = res[k]
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in r.items() if not isinstance(b, dict)})
        for t in ("R50", "DC5", "R101"):
            print("  ", t, {a: round(b, 3) for a, b in r[t].items()})
    print(res["same_set_100"], res["block100_R50_mean_G"], res["top_orig_sizes"])


main()
