# self_distilled_reasoner (arXiv:2601.18734) 분석 노트

*Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models*(Zhao 외, ICML 2026 포스터, 분석 판 arXiv v4)의 표 2·5 재계산과 잡음 기준, 그림 3–5의 점 판독, 토큰 효율 가로축 산술, 점별 KL 클리핑의 기울기 검산, 판본 v1–v4와 제3자 재평가 비교, 공식 코드 정적 대조(D1–D12), 주장 검증(C1–C8)입니다. 학습, 모델 추론, 시뮬레이션, 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 잡음 기준, 토큰 효율, 목적 비교, 클리핑 검산, 판본·재평가 |
| `analysis/04_code_verification.md` | 논문 대 코드 D1-D12, 주장 검증 C1-C8 |
| `analysis/digitize_figures.py`, `digitize_results.json` | PDF 벡터 그림에서 점 읽기 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프(자체 4장, 논문 그림 4장) |

## 재실행

원문 PDF를 `paper/paper.pdf`에 받아 둡니다(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2601.18734`).

```bash
python3 -I analysis/digitize_figures.py                     # pymupdf, numpy
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy
python3 -I analysis/plot_figures.py                         # matplotlib
```

곡선 값은 PDF 벡터 마커의 중심을 축 눈금 글자로 보정해 읽은 것이라 인쇄된 수치가 아닙니다. 표의 인쇄값은 `recompute.py`의 상수입니다. 제3자 재평가의 수치는 해당 저장소 README의 인쇄값입니다.

## 출처와 라이선스

논문은 CC BY 4.0이며 차트·도식 네 장(그림 1, 3, 4, 5)을 넣었습니다. 원문 PDF와 공식 코드는 넣지 않았습니다.
