# Bridging Compute- and Data-Optimal Pretraining (arXiv:2607.25271, NeurIPS 2026 구두) 분석 노트

Qin, Hamidieh, Alvarez-Melis의 Compute-Data(CD) 스케일링 법칙(파생 토큰의 가치 η, 포화 한계 R*가 모델 크기와 토큰/파라미터에 따라 줄어듦)을 검증했습니다. 저자가 356개 실행의 원자료와 코드를 공개하지 않아, 논문에 인쇄된 표 1, 2, 5와 그림 8의 수치끼리의 일치와 식의 함의를 계산하고, 공개된 다른 점(C4 182개 실행)에서 같은 식을 상수 R* 식(Muennighoff)과 같은 점에서 부트스트랩, 교차검증, N 외삽으로 비교했습니다. 학습, 모델 추론, 합성 자료 시뮬레이션, 설치는 하지 않았습니다. 논문은 `https://arxiv.org/abs/2607.25271`에서 받을 수 있습니다.

## 요약

- R*가 (D/N, N)에 의존하는 식은 공개 C4 점에서도 상수 R* 식보다 교차검증 RMSE가 작고(182점 0.048 대 0.063) σ<0이 부트스트랩 100%입니다. 그러나 σ의 크기는 -0.80~-1.13으로 논문의 -0.41과 다르고 TPP 지수 ρ는 표본에 따라 부호가 바뀝니다. log K와 σ의 상관은 -0.997입니다.
- 표 1의 패러프레이즈 log K 30.50 [30.4, 30.8]은 같은 논문의 표 2(31.02)와 그림 8 재적합(30.98)과 다릅니다. 본문의 "β가 전체 값과 0.03 이내"는 표 5(차 0.055-0.085)와 맞지 않습니다.
- 3B, 7B 권고의 예측 이득(패러프레이즈 0.6%, 0.15%)은 홀드아웃 RMSE(5-8%)보다 작고 그림 8은 적합 모델의 출력입니다. 논문 자체의 1에폭 적합에서 계산 최적 TPP는 600M 56, 3B 32, 7B 24라 TPP 20은 자체 최적이 아닙니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, data_constrained와의 대조, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 검증 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C8, 논문 내부 차이 D1-D6 |
| `analysis/recompute.py`, `recompute_results.json`, `points_dc182.csv` | 재계산과 결과, 입력 182점 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 3장 |

## 재실행

```bash
# numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py      # 약 30초. 같은 폴더의 points_dc182.csv(182점)만으로 dc182_only 표본을 계산
python3 -I analysis/plot_figures.py   # 결과 JSON에 있는 표본만 그린다
```

`data/chinchilla_{1e19,1e20,6e20,1e21}_c4.csv`(Hugging Face `datablations/scripts`의 chinchilladata, 라이선스 표기가 없어 이 저장소에 넣지 않음)를 `data/`에 두면 236점과 에폭 16 이하 표본까지 계산합니다. 없으면 182점 표본만 계산하므로 `recompute_results.json`이 게시된 것과 달라집니다. `recompute.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(논문은 arXiv에서 CC BY 4.0). 182점은 `huggingface/datablations` 저장소(Apache-2.0)의 공개 노트북에서 추출한 값입니다. 결과 JSON은 우리가 계산한 집계입니다.
