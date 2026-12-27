# CPC / InfoNCE (arXiv:1807.03748) 분석 노트

van den Oord et al.의 Representation Learning with Contrastive Predictive Coding을 구현 모드로 분석한 노트입니다. InfoNCE 손실(식 4)과 상호정보 하한 I ≥ log N − L_N을 **작은 이산 결합분포에서 모든 경우를 열거한 정확한 기댓값**으로 확인하고(표본 추출 없음), 식 (3)의 log-bilinear 예측을 쓰는 작은 모듈을 PyTorch로 짰습니다(CPU, float64, pytest 32개). 학습은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서).

## 결과 요약

- 하한 log N − L_N은 임의의 결합분포·비판자·N에서 성립하고, 최적 비판자에서는 N과 함께 늘어 I에 수렴합니다(K=3 채널, N = 128에서 격차 < 0.005 nat).
- 하한은 log N을 넘을 수 없어 I > log N이면 포화합니다(I = 13.86 nat 채널에서 N = 64의 하한 4.16).
- 최적 비판자는 N과 무관합니다. 허용되는 임의성은 문맥별 상수이고 후보별 상수가 아닙니다.
- 부록 유도: 식 (8)의 "≈"는 Jensen에 의해 상한을 주고, 식 (9)→(10)은 점별로 깨지며, 식 (15)의 부호는 틀렸습니다. 결론은 맞습니다.
- W = I/τ와 L2 정규화에서 식 (3)은 SimCLR·CLIP 한 방향의 코사인/τ 교차 엔트로피와 같습니다.
- 논문의 정확도 표(표 1–5)와 그림 6은 학습이 필요해 재현하지 않았고, 단일 실행이라 분산이 없습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 유도·표 산술, 이후 문헌 C1-C10과 서술 소견 E1-E5 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 32개 |
| `analysis/run_checks.py`, `results.json` | 정확한 하한 표, 포화, 부록 유도 단계값, 식 (15) 부호 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
cd analysis
python3 run_checks.py       # results.json (수 초)
python3 plot_figures.py     # figures/own_*.png
```

## 출처와 라이선스

- 논문: arXiv 1807.03748v2, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 공개되지 않았습니다. 이 폴더의 구현은 논문 설명으로 직접 짰고 다른 구현을 복사하지 않았습니다.
