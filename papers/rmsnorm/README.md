# RMSNorm (arXiv:1910.07467) 분석 노트

Zhang & Sennrich(NeurIPS 2019 포스터)의 Root Mean Square Layer Normalization을 구현 모드로 분석한 노트입니다. RMSNorm, pRMSNorm, LayerNorm을 PyTorch로 짜서(CPU, float64, pytest 52개) 학습 없이 불변성, 기울기, 부분 RMS의 통계를 확인하고, 논문의 시간 표를 옮겨 다시 계산했습니다. 속도는 측정하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(`bzhangGo/rmsnorm`, BSD-3-Clause)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 논문 표 1의 불변성 여섯 칸(LayerNorm, RMSNorm, pRMSNorm)을 모두 수치로 재현했습니다. LN(a) = RMSNorm(a - mean(a))이고 두 정규화의 차이는 합산 입력의 평균 대 표준편차 비로만 정해집니다.
- 기울기는 가중치 배율에 정확히 반비례하고 가중치와 직교하며(논문에 없음) 한 스텝 상대 크기가 1/δ²로 변합니다. 논문 실험은 모두 Adam이라 "암묵적 학습률 조정"의 효과는 확인되지 않았습니다.
- 초록의 "7%~64% 빠르다"는 낮은 끝이 RMSNorm(Transformer 6.9%), 높은 끝이 pRMSNorm(order-embedding 63.9%)이고 RMSNorm만 보면 6.9-40.8%입니다. 정규화가 더한 시간 중 RMSNorm이 없앤 비율은 구현마다 22-86%(연산 수 산술 33%).
- pRMSNorm은 가우시안 가정에서 k >= 16이면 안전하지만 앞 k개 밖의 큰 값에는 |출력| <= sqrt(n) 경계가 없고, 공식 PyTorch 코드는 k를 내림하며 eps 위치가 세 구현에서 모두 다릅니다.
- L2-Norm은 gain을 1/sqrt(n)으로 둔 RMSNorm과 같은 함수족이라 논문 표 2의 L2-Norm 실패는 매개변수화 문제일 수 있습니다(학습 필요).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 유도·불변성·속도 표 재계산, 이후 문헌 C1-C11과 공식 코드 정적 대조 D1-D6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 52개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 불변성 표, 기울기, 가우시안 통계, 연산 수, 시간 표 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 1910.07467v1, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
