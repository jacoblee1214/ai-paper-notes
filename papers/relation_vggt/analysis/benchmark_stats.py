"""RelationVGGT 벤치마크 주석(HF 공개 zip, 2.7 MB)에서 구성 통계를 계산한다. 모델 추론 없음, 이미지 없음.

입력: data/ann.zip  (huggingface.co/datasets/minsu1206/RelationVGGT-benchmark 의 relationvggt_benchmark_annotations.zip)
출력: analysis/benchmark_stats_results.json
계산: 데이터셋·장면별 질의 수, 관계(동사) 분포와 의미 가족, 주체=대상 범주 질의, 대상 마스크 면적 비율(전체 영상을 칠하는 상수 예측기의 IoU), 주체-대상 면적 비.
zip 안의 npy를 하나씩 읽고 바로 버린다(메모리 수십 MB).
"""
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "ann.zip"
OUT = Path(__file__).resolve().parent / "benchmark_stats_results.json"

FAMILY = {
    "support/contact": ["standing on", "on", "lying on", "resting on", "hanging on", "leaning against", "draped over",
                         "stacked on", "mounted on", "attached to", "supported by", "supporting", "support", "holding",
                         "inserted into", "integrated into"],
    "containment/enclosure": ["inside", "contains", "contain", "surrounded by", "covered by"],
    "composition": ["part of"],
    "vertical": ["above", "below", "under"],
    "proximity": ["close to", "adjacent to", "standing near", "next to"],
    "similarity": ["same type as", "same type", "similar type", "same material"],
}
VERB2FAM = {v: f for f, vs in FAMILY.items() for v in vs}


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def main():
    z = zipfile.ZipFile(ZIP)
    metas = [n for n in z.namelist() if n.endswith("meta_easy.json")]
    rows = []
    for n in sorted(metas):
        parts = n.split("/")
        ds, scene_dir, pair = parts[0], parts[1], parts[2]
        d = json.loads(z.read(n))
        base = "/".join(parts[:3])
        src = np.load(io.BytesIO(z.read(f"{base}/src_mask/image.npy")))
        src_area = float((src > 0).mean())
        fr = []
        for t in d["targets"]:
            m = np.load(io.BytesIO(z.read(f"{base}/{t['mask']}")))
            fr.append(float((m > 0).mean()))
        rows.append(dict(ds=ds, scene=scene_dir, pair=pair, verb=d["verb"], src=norm(d["src_object"]), tgt=norm(d["tgt_object"]),
                         n_views=len(d["targets"]), src_area=src_area, tgt_area_mean=float(np.mean(fr)),
                         tgt_area_min=float(np.min(fr)), tgt_area_max=float(np.max(fr)), empty_views=int(sum(f == 0 for f in fr))))
    res = {"n_queries": len(rows), "n_views": int(sum(r["n_views"] for r in rows))}
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["ds"]].append(r)
    res["per_dataset"] = {}
    for ds, rs in by_ds.items():
        sc = Counter(r["scene"] for r in rs)
        res["per_dataset"][ds] = dict(
            n_queries=len(rs), n_scenes=len(sc), queries_per_scene=dict(sc),
            const_all_pixels_mIoU=float(np.mean([r["tgt_area_mean"] for r in rs])),
            tgt_area_median=float(np.median([r["tgt_area_mean"] for r in rs])),
            tgt_area_p10=float(np.percentile([r["tgt_area_mean"] for r in rs], 10)),
            tgt_area_p90=float(np.percentile([r["tgt_area_mean"] for r in rs], 90)),
            src_area_mean=float(np.mean([r["src_area"] for r in rs])),
            n_same_category=int(sum(r["src"] == r["tgt"] for r in rs)),
        )
    macro = float(np.mean([v["const_all_pixels_mIoU"] for v in res["per_dataset"].values()]))
    res["const_all_pixels_mIoU_macro"] = macro
    res["const_all_pixels_mIoU_micro"] = float(np.mean([r["tgt_area_mean"] for r in rows]))
    res["empty_target_views"] = int(sum(r["empty_views"] for r in rows))
    verbs = Counter(r["verb"] for r in rows)
    res["n_distinct_verbs"] = len(verbs)
    res["verbs"] = dict(verbs.most_common())
    unmapped = [v for v in verbs if v not in VERB2FAM]
    res["unmapped_verbs"] = unmapped
    fam = Counter(VERB2FAM.get(r["verb"], "other") for r in rows)
    res["family_counts"] = dict(fam)
    res["family_by_dataset"] = {ds: dict(Counter(VERB2FAM.get(r["verb"], "other") for r in rs)) for ds, rs in by_ds.items()}
    res["same_category_queries"] = [f"{r['ds']}/{r['scene']}/{r['pair']}: {r['verb']} ({r['src']} -> {r['tgt']})" for r in rows if r["src"] == r["tgt"]]
    res["similarity_family_n"] = fam.get("similarity", 0)
    # 대상 범주 빈도(범주 이름이 주어지지 않아도 사전 확률로 맞히기 쉬운 정도)
    tg = Counter(r["tgt"] for r in rows)
    res["target_category_top"] = tg.most_common(10)
    res["target_category_top5_share"] = float(sum(c for _, c in tg.most_common(5)) / len(rows))
    big = [r for r in rows if r["tgt"] in ("wall", "table", "floor", "counter", "shelf", "sideboard", "drawer", "sofa", "bench", "bed", "sink", "refrigerator", "door", "cabinet")]
    res["large_furniture_target_share"] = float(len(big) / len(rows))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "verbs"}, ensure_ascii=False, indent=1)[:5000])


if __name__ == "__main__":
    main()
