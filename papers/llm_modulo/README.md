# LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks (arXiv:2402.01817, ICML 2024 포지션) 분석 노트

포지션 논문이 인용한 수치를 원 논문 표와 저자가 공개한 문항별 결과 파일로 다시 세고, "건전한 외부 검증기가 있으면 출력이 건전하다"는 보증을 식으로 세운 자료입니다. 논문 그림은 arXiv CC BY 4.0이라 도식(그림 3)과 차트(그림 5)만 넣었고 원문 PDF는 넣지 않았습니다(arXiv:2402.01817에서 받을 수 있습니다). 나머지 그래프는 우리가 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, VAL 재판정, 패키지 설치는 하지 않았습니다.** 재계산은 선행 논문 표에서 옮긴 값과 저자 결과 파일의 `llm_correct` 판정만 쓰고 표준 라이브러리로 수 초에 돕니다.
- **공식 코드는 없습니다.** 문항별 결과는 PlanBench 저장소(`karthikv792/LLMs-Planning`, MIT)의 `llm_planning_analysis/results/`에서 받았습니다(약 52 MB, 이 폴더에는 넣지 않음).
- LLM-Modulo 틀의 독립 재현은 찾지 못했습니다. 후속 정량 결과는 모두 같은 연구실의 논문입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 주장, 틀의 구성, 근거의 종류, 판 차이 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌(추론 모델 포함), 관련 분석 |
| `analysis/03_analysis.md` | 표 1 재계산, 인용 수치 점검, 자기 검증 판별력, 건전성 식, 여행 계획 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C13과 서술 차이 D1–D6, 반론 정리 |
| `analysis/recompute_*.py`, `*_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `crop_figures.py` | 그래프와 논문 그림 자르기 |
| `report/figures/` | 그래프 세 장과 논문 그림 두 장 |

## 재실행

```bash
cd analysis && python3 -I recompute_tables.py        # 표준 라이브러리만
# 아래 둘은 data/planbench/, data/backprompt/ 에 저자 결과 파일이 있어야 합니다(스크립트 머리말 참고)
python3 -I recompute_planbench_files.py
python3 -I recompute_backprompt_files.py
pip install matplotlib && python3 -I plot_figures.py
```

`crop_figures.py`는 원문 PDF를 `paper/paper.pdf`에 두면 논문 그림을 다시 자릅니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 그림 3과 5는 논문 5, 8쪽의 도식과 차트입니다.
- PlanBench 저장소는 MIT 라이선스이며 이 폴더에는 그 파일을 복사하지 않았습니다.
