# Consistency Models (arXiv:2303.01469) 분석 노트

Song, Dhariwal, Chen, Sutskever의 *Consistency Models*(ICML 2023 포스터)를 구현 모드로 분석한 노트입니다. 데이터를 1차원 가우시안 혼합으로 두면 1차원 PF ODE의 흐름이 단조 사상이라 정확한 일관성 함수가 분위수 사상으로 닫히므로, 이 함수와 교사 고정점으로 경계 조건, 자기 일관성, 일관성 증류(CD)·학습(CT) 손실, 정리 1·2, 다단계 표집을 검산했습니다(PyTorch CPU float64, 분위수 격자와 구적법, 몬테카를로 없음, pytest 52개). 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, FID 재현은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2303.01469, 공식 코드는 github.com/openai/consistency_models, MIT).

## 결과 요약

- 정리 1: CD 고정점의 한 번 평가 오차가 오일러 N^-1, 헌 N^-2로 줄고(가우시안 기울기 -0.99, -2.05) 증명의 걸음 부등식이 모든 n에서 성립합니다(위반 <= 1.8e-15). 다만 참 일관성 함수의 립시츠 상수가 두 봉우리 데이터에서 2.35e4(t = 1)입니다.
- 정확한 f*는 이산 CD 손실의 영점이 아닙니다(손실 = 솔버 국소 오차의 제곱, 오일러 N^-4, 헌 N^-6). 경계 조건을 만족하는 손실의 유일한 영점은 교사 표집기의 롤아웃입니다.
- 정리 2는 target 네트워크가 온라인 네트워크와 다를 때 옳고, 같을 때는 2차 항 Dt^2 E[(df/dx)^2 Var(z|x_t)]에 정보가 있습니다(예측 대비 1.001-1.005). CT의 고정점은 CD 오일러의 고정점에서 사후 평균을 사후 표본으로 바꾼 것이라 두 봉우리에서 N = 256의 오차가 CD의 25배입니다.
- 식 5의 매개화는 경계 조건과 미분 가능성을 보장하지만 EDM의 목표 분산 1은 물려받지 않습니다(F* 2차 모멘트 6e-4 ~ 1.0).
- 다단계 표집은 불완전한 모델에서만 이득이고(W2 32-44% 감소), 헌 N = 12에서 2번 평가가 22번 평가의 교사 표집기보다 낮은 W2를 냅니다. 표 1·2의 CD 대 PD 비교는 거리 함수가 다릅니다(PD l2, CD LPIPS).
- 후속 본문 정독과 계산(2027-01-02): iCT가 고친 CT의 결함은 정리 2의 논거(theta^- != theta에서 동치를 학습의 정당화로 쓰는 추론)이고 유한 N의 옌센 간극과는 다른 문제입니다. ECT의 r/t = 1 - 2^-a 사슬에서도 CT 고정점 오차는 사슬 길이 K^-0.34로만 줄어 같은 K의 rho = 7 격자와 같고, N^-0.33은 모드 간격 gap = 2m/s >= 10의 값입니다(gap 4 -0.73, gap 12 -0.32, 가우시안 -0.99). CD 고정점 오차는 L*가 5e7배 커져도 2배 이내로만 변합니다.
- 공식 코드는 식과 일치하고 EMA 일정(mu(0) = mu_0^s_0), 실행 스크립트의 학습률·배치(표 3과 6건 다름), 출력 클램프가 다릅니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(iCT·ECT·sCM은 본문, 나머지는 초록 수준), 검산, 주장 C1-C17과 코드 대조 D1-D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 52개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 정확한 일관성 함수, 정리 1·2, 고정점, 다단계 표집, 산술 검산과 결과 |
| `analysis/r2_ect_curriculum.py`, `r3_mode_gap_sweep.py`와 결과 json | 후속: ECT 사슬의 CT 고정점 오차와 iCT 명제 1 토이, 모드 간격 스윕 |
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

- 논문: arXiv 2303.01469v2, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 계산해 그렸습니다.
- 공식 코드(openai/consistency_models는 MIT, openai/consistency_models_cifar10은 Apache-2.0)는 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식으로 직접 짰습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
