# BYOL (arXiv:2006.07733) 분석 노트

Grill et al.(NeurIPS 2020 구두)의 Bootstrap Your Own Latent를 구현 모드로 분석한 노트입니다. 정규화 MSE 손실, 대칭화, stop-gradient, EMA 타깃 갱신, 예측기를 PyTorch로 짜서(CPU, float64, pytest 38개) 학습 없이 확인했습니다. 가중치 갱신은 많아야 10스텝이고 이미지 데이터, 증강, ImageNet 학습은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(`deepmind-research/byol`, Apache-2.0)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 예측기가 없고 타깃이 온라인의 복사(ξ = θ)이면 stop-gradient 손실의 기울기는 전체 기울기의 정확히 절반이라 방향을 바꾸지 못하고 붕괴가 전역 최소입니다. 예측기가 있으면 방향이 달라집니다(20개 시드에서 코사인 0.70–0.93, 토이).
- 붕괴 상태는 예측기가 있어도 정류점이 될 수 있습니다(논문 3.2절도 인정). 안정성은 학습 없이 판정할 수 없습니다.
- 3.2절의 조건부 분산 논거는 5개 점의 모든 분할 52개에서 기댓값으로 성립하고 점별로는 반례가 있습니다. 포락선 정리는 닫힌 식 최적 선형 예측기에서 2.5e-10으로 맞습니다.
- EMA 식과 코사인 일정, 평균 길이 1/(1−τ)를 확인했고, 배치 512(τ 0.9995)와 4096(τ 0.996)은 평균 이미지 수가 같습니다.
- 논문 표 재계산: R200 2× top-5 94.8 대 94.9, SimCLR 기준선 67.9 / 69.2 / 69.4, 표 5a 0.3 대 표 19 5.5 등 불일치. 공식 코드는 BN 통계를 장치 간 동기화(논문에 없음).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석(판 간 차이 포함), 계보, 식 유도·열거 결과, 이후 문헌 C1-C11과 공식 코드 정적 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 38개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 기울기 구조 20시드, 분할 열거, 포락선, 야코비안, 표 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2006.07733v3, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
