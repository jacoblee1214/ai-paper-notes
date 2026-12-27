# Reward Hacking Benchmark (arXiv:2605.02964, ICML 2026 포스터) 분석 노트

*Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use* (arXiv v1, 2026-05-03)를 논문에 인쇄된 표와 그림의 재계산과 통계 검정으로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2605.02964에서 받을 수 있습니다). 논문 그림은 차트(그림 1, 2, 3)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 수치 재현은 하지 않았습니다.** 저자가 코드와 궤적을 공개하지 않았고(2026-12-04 확인, "출판 시 공개" 약속), 재현에는 13개 모델의 에이전트 실행과 API 호출이 필요합니다.
- **인쇄 표의 재계산과 검정은 수 초에 재현됩니다** (numpy, scipy). 모델당 에피소드 수는 논문에 없고 인쇄 신뢰구간으로 복원한 값(274)입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 세 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장과 근거, 논문이 적지 않은 것 |
| `analysis/02_prior_work.md` | 계보, 관련 벤치마크와의 설계 비교, 자료 표 |
| `analysis/03_analysis.md` | 표와 그림의 정합, 구간·순위 검정, 형제 비교, 사슬 길이, 복잡도 문턱, 환경 강화, 악용 판정의 타당성 |
| `analysis/04_claim_verification.md` | 공개 자료 확인, 주장 판정 C1–C8, 코드 공개 시 점검 목록 |
| `analysis/recompute.py` | 표 재계산, Clopper–Pearson·Wilson 구간, Fisher·Holm, 부트스트랩 (`paper/paper.txt` 불필요, 인쇄값을 코드에 옮겨 둠) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 세 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 그림 세 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
mkdir -p paper
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2605.02964v1
python3 analysis/recompute.py
python3 analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 페이지 확인). 원문 PDF의 저작권 표기는 ICML 양식의 "Copyright 2026 by the author(s)"뿐입니다.
- 논문 그림 세 장 (그림 1, 2, 3)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2605.02964").
- 공식 코드와 데이터는 확인 시점에 공개되지 않았습니다. 가중치와 데이터는 받지 않았고 코드는 실행하거나 설치하지 않았습니다.
