# EDM (arXiv:2206.00364) 분석 노트

Karras, Aittala, Aila, Laine의 *Elucidating the Design Space of Diffusion-Based Generative Models*(NeurIPS 2022 Outstanding Paper Award)를 구현 모드로 분석한 노트입니다. 신경망 대신 1차원 가우시안 혼합의 닫힌 식 잡음 제거기로 전처리 식(표 1)과 샘플러(오일러, 헌, 확률적 churn)를 검산했고(PyTorch CPU float64, 분위수 격자와 구적법, 몬테카를로 없음, pytest 60개) 논문 표를 다시 계산했습니다. 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, FID 재현은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2206.00364, 공식 코드는 github.com/NVlabs/edm, CC BY-NC-SA 4.0).

## 결과 요약

- c_in, c_out, c_skip, λ의 유도는 25개 σ에서 1e-14 안에서 성립하지만 "분산"은 2차 모멘트이고, F = 0의 초기 손실 1과 목표 분산 1은 옛 VP/VE 전처리도 가집니다. 실제 차이는 입력 정규화와 F 오차 증폭 계수(σ 대 c_out ≤ σdata, σ = 80에서 157배)입니다.
- 헌과 오일러의 전역 오차 기울기는 −2.0과 −1.0(국소 O(h³), O(h²))이고 방향은 재현되지만, 논문의 300배와 "ρ = 3이 국소 오차를 평탄화한다"는 1차원 토이에서 재현되지 않았습니다(오차 0.02에 닿는 NFE: VE 오일러 154, EDM 헌 31).
- 초기 표준편차가 10% 틀릴 때 확률적 표집(S_churn = 10, N = 128)이 출력 분산 오차를 +21.2%에서 +0.49%로 줄이고, 정확한 모델에서는 churn이 오차를 키웁니다.
- FID를 세 번 중 최솟값으로 보고하면 0.85σ의 낙관 편향이 있어, CIFAR-10 1.79 대 1.85의 격차(3.2%)는 ±2% 변동과 같은 크기이고, 1.97 대 2.10과 1.36 대 1.48이 변동보다 큰 정도는 σ 가정(상대 1%인지, 문헌의 절대 0.04–0.06인지)에 따라 1.2–8σ로 갈립니다. 표 2의 E(손실·잡음 분포)와 F(증강)는 8칸 모두 개선이고 D(전처리)는 8칸 중 5칸이 악화합니다.
- 공식 코드는 식과 표 5·7의 값과 일치하고, 논문에 없는 Adam과 EMA 램프업이 코드에 있습니다. 논문 v2는 v1에 ImageNet-64 재학습 결과 1.36을 더했습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(EDM2는 본문, 나머지는 초록 수준), 검산·표 재계산, 주장 C1–C17과 코드 대조 D1–D11 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 60개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 전처리, 손실 여유, 샘플러 오차, 분산 추적, 표 산술 검산과 결과 |
| `analysis/r5_powerlaw_lte.py`, `r8_fid_variation.py`와 결과 json | 멱법칙 스펙트럼의 국소 절단 오차 프로필, FID 변동 σ의 문헌값 환산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install torch matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2206.00364v2, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 계산해 그렸습니다.
- 공식 코드(NVlabs/edm)는 CC BY-NC-SA 4.0이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식으로 직접 짰습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
