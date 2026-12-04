# Self-Consistency (arXiv:2203.11171, ICLR 2023 포스터) 분석 노트

*Self-Consistency Improves Chain of Thought Reasoning in Language Models* (arXiv v4, 2023-03-07)를 모델 추론 없이 검증한 자료입니다. 표 산술과 문항 수 대비 표본 오차, 그림 2·8의 표본 수 곡선(PDF 벡터에서 읽음), 그리고 답 분포가 주어졌을 때 표본 m개 다수결의 정답 확률을 다항분포로 정확히 계산하는 최소 구현(`analysis/minimal_impl.py`)을 담았습니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2203.11171에서 받을 수 있습니다). 논문 그림은 차트 두 장(그림 2, 8)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **공식 코드와 문항별 결과가 공개되지 않았습니다.** 모델 추론은 하지 않았습니다.
- **최소 구현과 시험은 CPU에서 수 초에 돕니다** (numpy, pytest 113개).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1), 실험 설정, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 산술과 표본 오차, 정확식 유도, 그림 곡선 읽기와 맞춤, 집계 규칙 토이 |
| `analysis/04_claim_verification.md` | 주장 검증 (C1-C10) |
| `analysis/minimal_impl.py` | 다수결, 가중 투표, 정확식, 열거 대조, 혼합 곡선 |
| `analysis/test_minimal_impl.py` | pytest 113개 |
| `analysis/read_fig_curves.py`, `fig_curves.json` | 그림 2·8 곡선 읽기 |
| `analysis/recompute_results.py`, `recompute_results.json` | 표 검정, 곡선 맞춤, 시연 |
| `analysis/plot_figures.py`, `crop_figures.py`, `extract_vectors.py` | 그래프, 논문 그림 자르기, 벡터 추출 |
| `report/figures/` | 우리가 그린 그래프 두 장과 논문 그림 두 장, © 저자, CC BY 4.0 |

## 재실행

```bash
pip install numpy matplotlib pymupdf pillow pytest
mkdir -p paper .scratch
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2203.11171v4
python3 -I analysis/read_fig_curves.py        # analysis/fig_curves.json
python3 -I analysis/recompute_results.py      # analysis/recompute_results.json
python3 -I analysis/plot_figures.py
python3 -I analysis/crop_figures.py
python3 -m pytest analysis -q
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv abs 페이지 확인). 원문 PDF에 회사 저작권 고지는 없습니다.
- 논문 그림 두 장 (그림 2, 8)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2203.11171").
- 공식 코드는 없습니다. 모델 가중치는 받지 않았습니다.
