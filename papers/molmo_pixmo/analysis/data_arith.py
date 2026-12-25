"""PixMo 데이터 수량·학습량 산술과 공개 PixMo-Count, PixMo-Points-Eval 점검. numpy + scipy (+ pyarrow는 data/가 있을 때만).

실행: OMP_NUM_THREADS=1 python3 -I analysis/data_arith.py  -> analysis/data_results.json

data/ 에 아래 파일이 있으면 공개 데이터 점검을 더한다(없으면 그 부분만 건너뜀. 주석 파일만이고 이미지는 URL이다. ODC-BY).
  curl -sL https://huggingface.co/datasets/allenai/pixmo-count/resolve/main/data/test-00000-of-00001.parquet -o data/count_test.parquet
  (validation-…, train-… 도 같은 방식으로 count_val.parquet, count_train.parquet)
  curl -sL https://huggingface.co/datasets/allenai/pixmo-points-eval/resolve/main/data/test-00000-of-00001.parquet -o data/peval_test.parquet
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tables import T7, T7_SUBTOTAL, T8  # noqa: E402

DATA = os.path.join(HERE, "..", "data")
res = {}

# ---------------------------------------------------------------- 표 7: 표집률 합과 소계
sub = {}
for name, grp, rate, *_ in T7:
    sub[grp] = sub.get(grp, 0) + rate
res["t7_rate_subtotals"] = {k: round(v, 1) for k, v in sub.items()}
res["t7_rate_subtotals_printed"] = T7_SUBTOTAL
res["t7_rate_total"] = round(sum(sub.values()), 1)

# 제곱근 규칙: 학술 데이터셋(수동 감량된 4개 제외)에서 log 표집률 대 log 크기의 기울기
down = {"PlotQA", "FigureQA", "DVQA"}  # 본문: 아주 큰 합성 데이터는 수동 감량(PixMo-Clocks 포함)
acad = [r for r in T7 if r[1] == "acad" and r[0] not in down]
for unit, idx in (("annotations", 4), ("images", 3)):
    x = np.log([r[idx] for r in acad])
    y = np.log([r[2] for r in acad])
    sl, ic, rr, p, se = stats.linregress(x, y)
    res[f"sqrt_rule_exponent_{unit}"] = {"n": len(acad), "slope": round(sl, 3), "se": round(se, 3), "r": round(rr, 3)}
# 본문 규칙대로면 표집률 비는 sqrt(크기) 비. 몇 개 대표 쌍
pairs = [("VQA v2.0", "DocVQA"), ("TallyQA", "ST-VQA"), ("VQA v2.0", "OK-VQA")]
by = {r[0]: r for r in T7}
res["sqrt_rule_pairs"] = [
    {"a": a, "b": b, "rate_ratio": round(by[a][2] / by[b][2], 2),
     "sqrt_annotations_ratio": round(math.sqrt(by[a][4] / by[b][4]), 2),
     "sqrt_images_ratio": round(math.sqrt(by[a][3] / by[b][3]), 2)} for a, b in pairs]

# 학습 노출: 30k 스텝 x 256 = 7.68M 예시(7B-D). 예시가 이미지(주석 묶음)인지 주석 하나인지는 논문에 없다.
ex = 30_000 * 256
res["finetune_examples_7bD"] = ex
res["exposure_passes_if_unit_is_image_or_annotation"] = {
    r[0]: {"samples": round(ex * r[2] / 100), "passes_if_image": round(ex * r[2] / 100 / r[3], 2),
           "passes_if_annotation": round(ex * r[2] / 100 / r[4], 3)}
    for r in T7 if r[0] in ("Points", "Cap", "AskModelAnything", "PointQA", "Count", "Clocks", "Docs-Charts", "VQA v2.0", "DocVQA")}

# ---------------------------------------------------------------- 표 8 GPU-시간
t8 = []
for m, g1, h1, gh1, g2, h2, gh2 in T8:
    t8.append({"model": m, "pre_gpuh_calc": round(g1 * h1), "pre_gpuh_printed": gh1,
               "ft_gpuh_calc": round(g2 * h2), "ft_gpuh_printed": gh2,
               "total_calc": round(g1 * h1 + g2 * h2)})
res["t8"] = t8

# ---------------------------------------------------------------- PixMo-Cap 산술
cap = {"images": 712_000, "transcripts": 1_300_000, "avg_caption_words": 196}
# 처음 단계는 이미지당 3명, 나중 단계는 1명. 이미지 a장이 3개, 나머지가 1개라면: 3a + (712k - a) = 1.3M
a = (cap["transcripts"] - cap["images"]) / 2
cap["images_with_3_transcripts_implied"] = round(a)
cap["share_of_images_with_3"] = round(a / cap["images"], 3)
cap["transcripts_per_image"] = round(cap["transcripts"] / cap["images"], 3)
cap["tokens_per_cap_example_t7"] = round(160e6 / 712e3, 1)
cap["speech_hours_min"] = round(cap["transcripts"] * 60 / 3600)  # 전사당 최소 60초
cap["speech_hours_if_75s"] = round(cap["transcripts"] * 75 / 3600)
cap["words_per_minute_if_196_in_60s"] = 196
res["pixmo_cap"] = cap

# ---------------------------------------------------------------- PixMo-Points 산술
pts = {"images_main": 223_000, "images_appendix_F": 229_000, "images_table7": 220_000,
       "qa_pairs_main": 2_300_000, "expressions_F": 1_980_000, "no_target_F": 359_000,
       "expr_per_image_F": 8.7, "points_per_expr_F": 5.5, "points_per_image_F": 47.7,
       "released_rows_hf": 2_376_222}
pts["expressions_plus_no_target"] = pts["expressions_F"] + pts["no_target_F"]
pts["no_target_share"] = round(pts["no_target_F"] / pts["expressions_plus_no_target"], 3)
pts["expr_per_image_check"] = round(pts["expressions_F"] / pts["images_appendix_F"], 2)
pts["points_per_image_check"] = round(pts["expr_per_image_F"] * pts["points_per_expr_F"], 1)
pts["total_points_calc"] = round(pts["expressions_F"] * pts["points_per_expr_F"])
pts["released_vs_expr_plus_no_target"] = pts["released_rows_hf"] - pts["expressions_plus_no_target"]
pts["main_vs_t7_pointqa"] = {"main_79k_on_14k": 79_000, "table7_76k_on_14k": 76_000}
res["pixmo_points"] = pts

# ---------------------------------------------------------------- 공개 릴리스 수량 대조 (datasets-server /size, 2026-12-26)
rel = {"pixmo-cap rows": 717_042, "paper_cap_images": 712_000,
       "pixmo-ask-model-anything rows": 161_737, "paper_ama": 162_000,
       "pixmo-cap-qa rows": 271_714, "paper_capqa_pairs": 214_000,
       "pixmo-count train/val/test": [36_916, 540, 540], "paper_count": "train 36k, val/test 540",
       "pixmo-clocks train+val": 800_269 + 25_600, "paper_clocks": 826_000,
       "pixmo-points-eval test rows": 436, "paper_points_eval": 493}
res["release_vs_paper"] = rel
res["capqa_release_over_paper"] = round(271_714 / 214_000, 3)
res["points_eval_release_over_paper"] = round(436 / 493, 3)

# ---------------------------------------------------------------- 공개 주석 점검
try:
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover
    pq = None
count_files = {n: os.path.join(DATA, f"count_{n}.parquet") for n in ("val", "test", "train")}
if pq and all(os.path.exists(p) for p in count_files.values()):
    d = {n: pq.read_table(p).to_pandas() for n, p in count_files.items()}
    out = {}
    for n in ("val", "test"):
        t = d[n]
        top = t["label"].value_counts()
        out[n] = {"rows": len(t), "count_hist": {int(k): int(v) for k, v in t["count"].value_counts().sort_index().items()},
                  "unique_labels": int(t["label"].nunique()), "top_labels": {k: int(v) for k, v in top.head(4).items()},
                  "share_people": round(float((t["label"] == "people").mean()), 3),
                  "share_top2": round(float(top.head(2).sum() / len(t)), 3),
                  "points_given": bool(t["points"].apply(lambda p: len(p["x"]) > 0).any())}
    tr = d["train"]
    out["train"] = {"rows": len(tr), "share_people": round(float((tr["label"] == "people").mean()), 3),
                    "count_hist_0_to_10": {int(k): int(v) for k, v in tr["count"].value_counts().sort_index().items() if k <= 10},
                    "rows_count_gt_10": int((tr["count"] > 10).sum()), "max_count": int(tr["count"].max()),
                    "dup_sha_rows": int(tr["image_sha256"].duplicated().sum())}
    # 누출 점검: 같은 URL 또는 같은 이미지 바이트(sha256)가 훈련 세트에도 있는지
    leak = {}
    for n in ("val", "test"):
        t = d[n]
        leak[n] = {"url_overlap_train": len(set(t.image_url) & set(tr.image_url)),
                   "sha_overlap_train": len(set(t.image_sha256) & set(tr.image_sha256))}
    m = d["test"].merge(tr[["image_sha256", "count", "label"]], on="image_sha256", suffixes=("_te", "_tr"))
    leak["test_sha_overlap_detail"] = {"rows": len(m), "same_count": int((m["count_te"] == m["count_tr"]).sum()),
                                       "same_label": int((m["label_te"] == m["label_tr"]).sum()),
                                       "people_rows": int((m["label_te"] == "people").sum())}
    leak["val_test_sha_overlap"] = len(set(d["val"].image_sha256) & set(d["test"].image_sha256))
    out["leak"] = leak
    # 누출이 최대로 영향을 줄 때의 정확도 상한(15장이 모두 누출 덕에 맞았다고 가정)
    n_leak = leak["test_sha_overlap_detail"]["rows"]
    acc = 0.852
    out["leak_upper_bound_pp"] = round(100 * n_leak / 540 * (1 - (acc * 540 - n_leak) / (540 - n_leak)), 2)
    res["pixmo_count_release"] = out
pe_path = os.path.join(DATA, "peval_test.parquet")
if pq and os.path.exists(pe_path):
    t = pq.read_table(pe_path, columns=["image_url", "image_sha256", "label", "points"]).to_pandas()
    npt = t["points"].apply(len)
    res["pixmo_points_eval_release"] = {
        "rows": len(t), "unique_urls": int(t["image_url"].nunique()), "unique_labels": int(t["label"].nunique()),
        "no_target_rows": int((npt == 0).sum()), "no_target_share": round(float((npt == 0).mean()), 3),
        "single_point_share": round(float((npt == 1).mean()), 3), "mean_points": round(float(npt.mean()), 3),
        "max_points": int(npt.max()), "rows_ge_4_points": int((npt >= 4).sum()),
        "points_hist": {int(k): int(v) for k, v in npt.value_counts().sort_index().items()},
    }
with open(os.path.join(HERE, "data_results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in res if k not in ("exposure_passes_if_unit_is_image_or_annotation",)}, ensure_ascii=False, indent=1))
