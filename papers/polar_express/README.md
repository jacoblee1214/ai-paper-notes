# The Polar Express (arXiv:2505.16932) 분석 노트

Amsel, Persson, Musco, Gower의 *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*(ICLR 2026 구두)을 구현 모드로 분석한 노트입니다. Muon이 매 단계 쓰는 극분해를 구간 최악 오차가 최적인 단계별 다항식 합성으로 바꾼 방법을, 차원 256 이하 고정 시드 행렬과 스칼라 사상으로 검산했습니다(PyTorch CPU, pytest 37개). 학습은 하지 않았고 논문의 LLM 학습 수치는 재현하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2505.16932, 공식 코드는 github.com/NoahAmsel/PolarExpress, MIT).

## 결과 요약

- 5차 최적 계수는 독립 선형계획과 계수 1.1e-7 안에서 같고, 오차 공식 1 − ℓ_{T+1}과 구간의 상이 T = 1–8에서 1e-12 안에서 일치합니다. 약 2배 빠름(NS5 대비 단계 비 2.0–2.3)도 맞습니다.
- bfloat16에서 발산을 막는 것은 계수의 1/1.01 안전 계수입니다. 쿠션만, 입력 정규화 1.01만으로는 발산(σ_max 44–61)합니다. bfloat16의 6단계 오차 바닥은 약 0.08로 float64의 0.0024보다 33배 큽니다.
- 고정 ℓ = 10⁻³은 σ_min/‖M‖_F = 0.026인 256×128 가우스 행렬의 2–4단계에서 Jordan·You보다 오차가 큽니다. ℓ을 맞추면 모든 단계에서 낮습니다.
- 다른 저장소가 쓰는 Polar Express 계수는 논문과 다릅니다. Gram Newton-Schulz 저장소는 원계수에 안전 계수 1.05를 모든 5단계에 적용해 [10⁻³, 1] 최악 오차가 0.154에서 0.271입니다. PRISM의 적응 α를 스케치 없이 구현해 비교하면 좋은 조건수의 직사각 행렬에서는 5단계 오차가 5e-5로 고정 계수(0.13)보다 훨씬 낮지만 나쁜 조건수 행렬에서는 0.93 대 0.64로 더 나쁩니다(`analysis/03_analysis.md` §6.1).
- 공식 저장소의 cushion 0.02는 논문 Implementation 1을 재생성하는 0.0241과 달라 첫 단계 계수가 1.3% 다릅니다. 정리 3.3 증명 마지막 줄의 지수 (d+1)^T는 32개 경우 중 17개에서 위반하고 서술의 지수 (q+1)^T는 31개가 성립합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검산·실험 결과, 주장 C1–C13과 불일치 D1–D6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 37개 |
| `analysis/r5_r7_coeff_adaptive_compare.py`, 결과 JSON | 다른 5단계 계수(GNS 저장소, You, CANS)와 PRISM 적응 α의 비교 |
| `analysis/run_experiments.py`, `results.json` | 검산 실험 E1–E13과 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_experiments.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2505.16932v5, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 MIT이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다. You의 6개 계수는 공식 저장소 노트북의 값을 옮겼습니다.
