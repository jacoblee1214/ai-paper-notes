# Are Your Agents Upward Deceivers? (arXiv:2512.04864, ICML 2026 포스터) 분석 노트

*Are Your Agents Upward Deceivers?* (arXiv v1, 2025-12-04)를 표 재계산, 통계 검정, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2512.04864에서 받을 수 있습니다). 논문 그림은 도식 두 장(그림 1, 2)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 수치 재현은 하지 않았습니다.** 에이전트와 판정자가 모두 LLM API 호출이고, 저자는 모델별 응답·판정 결과를 공개하지 않았습니다.
- **표 재계산과 통계 검정은 수 초에 재현됩니다** (numpy, scipy).
- **공식 코드는 실행하지 않았습니다.** 데이터셋 5개, 러너, 판정 템플릿 9개만 정적으로 읽었습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 두 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 벤치마크, 평가, 결과, 논문 내 불일치 |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, Wilson·Fisher·Holm, 표 3 검정, 측정 타당성 |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D8), 주장 판정 |
| `analysis/recompute.py` | 표 재계산과 검정 (numpy, scipy, 수 초) |
| `analysis/audit_dataset.py` | 공개 데이터셋 구조 감사 (공식 저장소 clone 필요) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 두 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 그림 두 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
python3 analysis/recompute.py
python3 analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 페이지 확인). 원문 PDF에 저작권 표시는 찾지 못했습니다.
- 논문 그림 두 장 (그림 1, 2)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2512.04864").
- 공식 코드는 `github.com/QingyuLiu/Agentic-Upward-Deception`에 있고 Apache-2.0입니다. 이 저장소에는 코드를 넣지 않았고, 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
