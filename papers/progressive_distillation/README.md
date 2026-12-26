# Progressive Distillation (arXiv:2202.00512) 분석 노트

Salimans, Ho, *Progressive Distillation for Fast Sampling of Diffusion Models* (Google Research, Brain team, ICLR 2022 스포트라이트)를 구현 모드로 분석한 노트입니다. 무작위 초기화한 작은 잡음 예측기(PyTorch, float64, CPU, 학습·사전학습 가중치·데이터셋·표본 평균 없음)에 증류 목표 x̃(식 43), 매개화 변환, 손실 가중, 시간 격자와 갱신 수 산술을 구현해 pytest 82개로 결정적 항등식을 확인했고, 가우스 데이터의 닫힌 식과 sympy 기호 검산(15개)을 더했습니다. 논문 표 1, 2와 비용 서술을 재계산했고, 공식 코드는 정적으로만 읽었습니다(실행 안 함). 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(원문은 arXiv:2202.00512).

## 검증 결과 (요약)

- 학생 한 스텝이 교사 DDIM 두 스텝과 같아지는 목표 x̃는 교사의 매개화(x, eps, v, (x, eps))와 무관한 항등식입니다. 최대 차이 7.3e-12. 가우스 데이터에서 선형 학생의 증류 사다리(8192 -> 1)는 매 반복 상대 오차 1e-12 이하로 정확하고 1스텝 학생이 8192스텝 교사의 사상과 같습니다.
- 정확한 교사로도 1스텝 DDIM은 평균 하나로 붕괴합니다(출력 분산이 데이터의 5e-10배). 2스텝은 s^2/(1+s^2)^2배(최대 1/4). 1스텝 학생의 목표는 s^2/(1+s^2) z 이고 사후 평균 0과 다릅니다.
- 초록의 "전체 절차가 원 모델 학습보다 더 걸리지 않는다"는 CIFAR-10의 갱신 수 기준에서만 성립합니다(1스텝까지 0.94배, ImageNet 1.09배, LSUN 1.50배). 4스텝까지는 0.69, 0.73, 1.00배입니다.
- 표 1의 확률 표집기 열은 55쌍 중 0.2를 넘는 차이가 0쌍이라 저자의 +-0.1 잡음 안이고, "x 예측이 약간 낫다"는 DDIM 열에서만 성립합니다.
- 공식 코드: 로그 SNR 일정 +-20 절단(alpha_1^2 = 2e-9, 논문은 0), 마지막 스텝 목표 분기, 증류 목표는 클리핑 없는 교사와 평가는 클리핑 있음, 교사는 EMA, config 학습률이 부록 E와 다름.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 한계, 판본·학회 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 계보, 후속 연구(arXiv 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 최소 구현이 확인한 성질, 가우스 닫힌 식, 표·비용 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 공식 코드 대조 D1-D11 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 82개 (약 3초) |
| `analysis/derive_check.py` | sympy 기호 검산 15개 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (scipy 필요) |
| `analysis/plot_figs.py`, `figures/pd_toy_closed_forms.png` | 차트 (우리가 그림) |

## 재실행

```bash
pip install torch numpy scipy sympy pytest matplotlib
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 82 passed
python3 minimal_impl.py                        # minimal_impl_results.json
python3 recompute.py                           # recompute_results.json
python3 derive_check.py                        # PASS 15줄
python3 plot_figs.py                           # ../figures/pd_toy_closed_forms.png
```

## 출처와 라이선스

- 논문: arXiv 2202.00512, arXiv 비독점 배포 라이선스(abs 페이지 확인, CC BY 아님). 이 노트에는 논문 그림을 넣지 않았고 차트는 직접 그렸습니다.
- 학회: ICLR 2022 스포트라이트(iclr.cc 공식 목록에서 확인).
- 공식 코드(google-research/diffusion_distillation)는 Apache-2.0 라이선스이며 이 노트에는 포함하지 않았습니다.
