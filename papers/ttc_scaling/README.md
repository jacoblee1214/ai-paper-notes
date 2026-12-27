# Scaling LLM Test-Time Compute Optimally (arXiv:2408.03314, ICLR 2025 구두) 분석 노트

*Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters* (arXiv v1, 2024-08-06)를 논문 그림의 점(PDF 벡터)에서 수치를 복원하고 FLOPs 대응식을 검산하고 구간별 비교를 표본 오차와 대조해 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2408.03314에서 받을 수 있습니다). 논문 그림은 도식과 차트(그림 2, 3, 4, 8, 9)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **공식 코드, 문항별 결과, 모델 가중치가 공개되지 않았습니다** (PaLM 2-S\* 기반). 모델 추론과 학습은 하지 않았습니다.
- **그림 점 복원, 식 검산, 정규근사 검정은 수 초에 재현됩니다** (numpy, pymupdf).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 다섯 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | FLOPs 대응식, 14배 비교, 4배 지점, 구간별 빔, PRM 집계, 수정 모델, 오라클 대 예측 |
| `analysis/04_claim_verification.md` | 주장 검증 (C1-C10) |
| `analysis/extract_vectors.py` | 원문 PDF 벡터에서 선, 점, 막대 좌표 추출 |
| `analysis/recompute_figures.py` | 좌표 보정, 식 검산, 효율 배수, 구간별 검정 (`recompute_figures_results.json`) |
| `analysis/plot_figures.py`, `report/crop_figures.py` | 그래프 세 장, 논문 그림 다섯 장 자르기 |
| `report/figures/` | 우리가 그린 그래프 세 장과 논문 그림 다섯 장, © 저자, CC BY 4.0 |

## 재실행

```bash
pip install numpy matplotlib pymupdf pillow
mkdir -p paper .scratch
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2408.03314v1
python3 -I analysis/extract_vectors.py paper/paper.pdf 2 9 10 12 13 15 22 23 24 25 27 28
python3 -I analysis/recompute_figures.py
python3 -I analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv abs 페이지 확인). 원문 PDF에 회사 저작권 고지는 없습니다.
- 논문 그림 다섯 장 (그림 2, 3, 4, 8, 9)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2408.03314"). 그림 1은 넣지 않았습니다.
- 공식 코드는 없습니다. 모델 가중치는 받지 않았습니다.
