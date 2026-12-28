"""R10: 표 2의 DINO(Swin-T) 46.2 대 Grounding DINO T(O365) 46.7의 +0.5가 O365 -> COCO 범주 근사 대응 규칙에 얼마나 민감한지 산술로 한정한다.
논문 표 2 각주 4: "It is not an exact mapping between O365 and COCO categories. We made some approximations during evaluation."
대응표 자체는 논문·공식 저장소(grep)·이슈 검색에서 찾지 못했다. COCO box AP는 80개 범주 AP의 단순 평균이므로, k개 범주의 AP가 평균적으로 d점 달라지면 전체는 k*d/80 달라진다.
결과: dino_baseline_bound_results.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
gap = 46.7 - 46.2
rows = {}
for k in (1, 3, 5, 10, 20, 40):
    rows[f"k={k}"] = {"per_category_ap_shift_needed_to_flip_gap_(points)": round(gap * 80 / k, 1),
                      "overall_shift_if_each_of_k_shifts_by_5_points": round(k * 5 / 80, 3)}
res = {"gap_points": round(gap, 2), "n_coco_categories": 80, "mean_over_categories": "COCO AP = 80개 범주 AP의 평균",
       "by_number_of_mismapped_categories": rows,
       "reading": "+0.5를 0으로 만들려면 예를 들어 5개 범주가 평균 8점, 10개 범주가 평균 4점 달라져야 한다. 대응 규칙이 영향을 주는 범주 수가 적으면(O365가 COCO 범주를 거의 덮음) 영향이 작다. 다만 범주 수와 이동 폭을 모르므로 +0.5가 대응 규칙에서 자유롭다고는 할 수 없다.",
       "search_done": {"paper_footnote": "표 2 각주 4에 문장 하나(대응표 없음)", "official_repo_grep": "obj365 / objects365 / o365 문자열이 있는 파일 없음(추론 코드 저장소)",
                       "github_issue_search_hits": "IDEA-Research/GroundingDINO에서 objects365 검색 2건, 둘 다 무관(라이선스, 다중 범주 프롬프트)", "github_code_search": "결과 0건(검색 제한 가능성)"},
       "comparable_scale": {"setting_variation_in_03_section_2.2_points": 0.4, "note": "같은 크기의 설정 변동(0.4)과 비교하면 +0.5는 단일 실행의 잡음 안일 수 있다."}}
(HERE / "dino_baseline_bound_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False)[:900])
