"""데이터 단계 산술 검산 (표준 라이브러리만, 수 초). 논문 표 1, 표 16·17, 그림 4·5와 공개 학습 설정을 맞춰 본다.

- 표 16(단일 이미지 81개 데이터셋)의 표본 수는 `paper/paper.txt`에서 옮겼다(범주별 소계가 표 머리말과 맞는지 확인).
- 그림 4·5 오른쪽 범례의 'K' 수량은 그림 안 글자에서 옮겼다(범주 소계와 원그래프 비율을 비교).
- 공개 학습 설정은 `repo/LLaVA-NeXT/scripts/train/{single_image,onevision}.yaml`의 `sampling_strategy`(first:p%)와
  파일 이름 끝의 표본 수(예: ..._738590.json)로 추정한다. 이름에 수가 없는 파일은 공개 데이터 `lmms-lab/LLaVA-OneVision-Data`
  (Hugging Face datasets-server `size` API, 2026-12-25)의 구성별 행 수나 표 16으로 채웠고, 채우지 못한 것은 `unknown`으로 둔다.
  (공개 데이터는 단일 이미지 3,938,627행. 논문의 3.2M보다 크다.)

실행: python3 analysis/data_arith.py   (결과: analysis/data_results.json)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "data_results.json"
R = {}

# ---- 1. 표 16: 범주별 표본 수 소계 ---------------------------------------------------------
T16 = {  # 범주: (표 머리말 값, 옮긴 데이터셋 수, 옮긴 합계)
    "General": (1.14e6, 27, 1137626),
    "Doc/Chart/Screen": (647e3, 22, 647138),
    "Math/Reasoning": (632e3, 19, 631575),
    "General OCR": (281e3, 10, 280991),
    "Pure Language": (450e3, 3, 449995),
}
tot = sum(v[2] for v in T16.values())
R["table16"] = {"categories": {k: {"header": v[0], "n_datasets": v[1], "sum": v[2], "share_pct": 100 * v[2] / tot,
                                    "header_diff_pct": 100 * (v[2] - v[0]) / v[0]} for k, v in T16.items()},
                "total": tot, "paper_text_total": 3.2e6, "total_vs_text_pct": 100 * (tot - 3.2e6) / 3.2e6,
                "paper_pie_pct": {"General": 36.1, "Doc/Chart/Screen": 20.6, "Math/Reasoning": 20.1, "General OCR": 8.9, "Pure Language": 14.3},
                "header_typo": "표 16의 'Pure Language (450K) (14.3%, 647K)'의 647K는 Doc/Chart/Screen 값이다. 450K 대 14.3%는 맞다"}

# ---- 2. 그림 5(OneVision 1.6M)와 본문 ---------------------------------------------------------
fig5 = {"single_image_listed": 425.8e3, "multi_image_listed": 560.4e3, "video_listed": 337.3e3}
fig5_total = sum(fig5.values())
pie = {"single_image": 31.2, "multi_image": 43.0, "video": 25.9}
text = {"single_image": 800e3, "multi_image": 560e3, "video": 350e3}
R["fig5_vs_text"] = {
    "listed": fig5, "listed_total": fig5_total, "text_total": 1.6e6, "listed_over_text_pct": 100 * fig5_total / 1.6e6,
    "pie_pct": pie, "listed_share_pct": {"single_image": 100 * fig5["single_image_listed"] / fig5_total,
                                         "multi_image": 100 * fig5["multi_image_listed"] / fig5_total,
                                         "video": 100 * fig5["video_listed"] / fig5_total},
    "text_share_pct": {k: 100 * v / 1.6e6 for k, v in text.items()},
    "implied_total_from_multi_pie": 560.4e3 / 0.430,
    "implied_total_from_video_pie": 337.3e3 / 0.259,
    "implied_single_from_pie_and_multi": 0.312 * 560.4e3 / 0.430,
    "note": "원그래프 비율(31.2/43.0/25.9)과 범례 합(425.8K/560.4K/337.3K)은 서로 맞고 총 약 1.30–1.32M이다. 본문과 표 1의 800K/560K/350K, 1.6M과는 단일 이미지 약 375K, 총 약 0.28M 어긋난다",
}

# ---- 3. 공개 학습 설정으로 추정한 표본 수 ----------------------------------------------------
# 파일 이름에 표본 수가 없는 항목의 보충값 (표 16 또는 공개 데이터 구성별 행 수)
OVERRIDE = {
    "ureader_qa_sft.json": 252954, "ureader_cap_sft.json": 91439, "ureader_ie_sft.json": 17327, "ureader_kg_sft.json": 37550,
    "sharegpt4v-coco-50k.json": 50017, "sharegpt4v-knowledge-2k.json": 1988, "sharegpt4v-llava-30k.json": 29990, "sharegpt4v-sam-20k.json": 8990,
    "Evol-Instruct-GPT4-Turbo-143000.json": 142985, "image_textualization_dataset_filtered.json": 99573,
    "cambrian_filtered_gpt4vo_sp_token_fltd_max10k.json": 83131, "cambrian_filtered_gpt4vo_sp_token_fltd_max10k_checked.json": 83131,
    "sharegpt4o_dataset.jsonl": 57284,
}


def parse_yaml(fn):
    ent, cur = [], None
    for line in open(fn):
        if line.strip().startswith("#"):
            continue
        m = re.search(r"json_path:\s*(\S+)", line)
        if m:
            cur = {"p": m.group(1)}
            ent.append(cur)
        m = re.search(r'sampling_strategy:\s*"?([^"\s#]+)"?', line)
        if m and cur is not None:
            cur["s"] = m.group(1)
    return ent


def group_of(base):
    b = base.lower()
    if "demon" in b or "mantis" in b:
        return "multi_image"
    if "sharegpt4video" in b or "academic_source_30s" in b or "academic_mc" in b:
        return "video"
    return "single_image"


def estimate(fn):
    ent = parse_yaml(fn)
    tot, known, unk = 0.0, 0, []
    by_group = {"single_image": 0.0, "multi_image": 0.0, "video": 0.0}
    for e in ent:
        s = e["s"]
        frac = 1.0
        if s != "all":
            mm = re.match(r"(first|end):(\d+)%", s)
            frac = int(mm.group(2)) / 100
        base = e["p"].split("/")[-1]
        n = OVERRIDE.get(base)
        if n is None:
            c = re.findall(r"_(\d+)(k|K)?(?:_llava_format|_checked)?\.json$", base)
            if c:
                n = int(c[0][0]) * (1000 if c[0][1] else 1)
        if n is None:
            unk.append(base)
            continue
        tot += n * frac
        by_group[group_of(base)] += n * frac
        known += 1
    return {"n_entries": len(ent), "n_with_count": known, "estimated_samples": round(tot), "unknown": unk,
            "by_group_known_only": {k: round(v) for k, v in by_group.items()}}


REPO = HERE.parent / "repo" / "LLaVA-NeXT" / "scripts" / "train"
if REPO.exists():
    R["yaml_single_image"] = estimate(REPO / "single_image.yaml")
    R["yaml_onevision"] = estimate(REPO / "onevision.yaml")
    R["yaml_onevision"]["unknown_groups"] = {u: group_of(u) for u in R["yaml_onevision"]["unknown"]}
    R["yaml_onevision"]["paper_text"] = {"single_image": 800e3, "multi_image": 560e3, "video": 350e3, "total": 1.6e6}
    R["yaml_onevision"]["note"] = ("이름에 수가 없는 4개(visual_chat_en 26,048는 단일 이미지, mantis-instruct는 다중 이미지, 영상 2개)는 합계에서 빠졌다. "
                                   "알려진 부분만으로 이미 논문 1.6M보다 크다. 이 yaml이 논문 실험의 yaml(`next_ov_stage_july21.yaml`)과 같은지는 확인할 수 없다")
    R["yaml_mid_stage_note"] = "mid_stage.yaml은 8개 데이터셋, 이름에 수가 없어 합계를 추정하지 않음(논문 표 1은 4M, 데이터 절 4.1은 3.5M + 1.1M + 92K + 143K)"
else:
    R["yaml_note"] = "repo/가 없어 yaml 추정을 건너뜀 (공개본에는 공식 코드가 없다)"

# ---- 4. 4.1절(고품질 지식 학습 데이터)의 합 -------------------------------------------------
k41 = {"recaption": 3.5e6, "doc_ocr": 1.1e6, "chinese": 92e3, "language_evol": 143e3}
R["stage15_data"] = {"parts": k41, "sum": sum(k41.values()), "table1_stage15": 4e6,
                     "note": "4.1절 합계는 약 4.84M, 표 1의 단계 1.5 표본 수는 4M. 4.1절의 3.5M은 'COCO118K, BLIP558K, CC3M'의 재캡션 합이고 "
                             "표 1과 4.1절의 표본 수 정의(중복, 필터)는 논문에 없다"}

# ---- 5. 학습 계산량 감각 (표 1) -------------------------------------------------------------
st = {"stage1": 558e3, "stage1_5": 4e6, "stage2_single": 3.2e6, "stage2_onevision": 1.6e6}
bs = {"stage1": 512, "other_7B_72B": 256}
R["steps"] = {"stage1_steps_bs512": st["stage1"] / 512, "stage15_steps_bs256": st["stage1_5"] / 256,
              "single_steps_bs256": st["stage2_single"] / 256, "onevision_steps_bs256": st["stage2_onevision"] / 256,
              "samples_total": sum(st.values()), "onevision_share_of_stage2_pct": 100 * 1.6e6 / (3.2e6 + 1.6e6),
              "note": "표 1의 배치 크기는 0.5B는 512, 7B와 72B는 256. 스텝 수는 표본 수/배치 크기 (패킹 없음 가정)"}

# ---- 6. 공개 데이터(LLaVA-OneVision-Data)와 논문 3.2M ---------------------------------------
R["released_data"] = {"configs": 89, "rows": 3938627, "paper_single_image": 3.2e6, "released_over_paper_pct": 100 * (3938627 / 3.2e6 - 1),
                      "note": "공개된 구성 89개의 행 수 합(2026-12-25 HF datasets-server). 일부(예: k12_printing 256,636행, 표 16은 12.8K)는 전체 풀이고 "
                              "학습 yaml이 first:p%로 줄여 쓴다. 'LLaVA-OneVision-Data'는 단일 이미지 3.9M이고 다중 이미지·영상은 별도 공개"}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps({k: R[k] for k in R if k not in ("table16",)}, ensure_ascii=False, indent=1)[:3500])
print(json.dumps(R["table16"], ensure_ascii=False)[:900])
