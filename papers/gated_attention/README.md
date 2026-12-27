# Gated Attention for LLMs (arXiv:2505.06708, NeurIPS 2025) 분석 노트

*Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* (arXiv v1, 2025-05-10)를 논문 표 재계산, 통계 검정, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF, 논문 그림, 공식 코드는 넣지 않았습니다(arXiv:2505.06708, github.com/qiuzh20/gated_attention). 학습, 모델 추론, 가중치 다운로드는 하지 않았습니다.

## 요약

- 방향은 일관되고(표 2의 24개 비교 중 23개 양수) 크기는 시드 1개입니다. 56개 비교 중 Holm 보정 후 유의한 것은 MMLU 1개이고, 같은 추가 파라미터의 대안(q 헤드 48개) 대비 MMLU +2.37점(z 4.05)이 가장 강한 증거입니다.
- 변형 간 순위(headwise, SiLU, 덧셈, head 공유)는 잡음과 구분되지 않습니다.
- sink가 남은 변형도 PPL 이득의 절반 안팎을 얻으므로 sink 소멸을 성능 향상의 원인으로 볼 증거는 없습니다. sink 수치는 400B 토큰 MoE 한 모델의 것입니다.
- "지연 2% 미만"은 근거가 없고 MoE elementwise gate의 FLOPs는 계산상 약 +6.8%입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법과 식, 실험 설정, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 이후 채택과 후속 문헌, 자료 표 |
| `analysis/03_analysis.md` | 구조 역산, 파라미터·FLOPs, 표본 오차와 검정, 원인 주장의 증거 구조 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조 (D1–D8) |
| `analysis/recompute.py` | 모든 재계산 (표준 라이브러리, 수 초) |
| `analysis/plot_figures.py` | 그래프 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 |

## 재실행

```bash
pip install matplotlib
python3 analysis/recompute.py      # analysis/recompute_results.json
python3 analysis/plot_figures.py   # report/figures/own_*.png
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스로 공개되어 있어 논문 그림은 넣지 않았습니다. 그래프는 모두 논문 표의 값으로 우리가 그렸습니다.
- 공식 코드는 MIT이지만 복사하지 않았고 읽기만 했습니다.
