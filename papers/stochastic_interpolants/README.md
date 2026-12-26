# Stochastic Interpolants (arXiv:2303.08797) 분석 노트

Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions* (NYU, JMLR 26(209):1-80, 2025)를 구현 모드로 분석한 노트입니다. 끝점이 가우스이면 보간의 밀도, 속도장, 점수, 잡음 예측기가 닫힌 식이라 신경망·학습·표본 평균 없이 논문의 식과 정리를 확인했습니다(PyTorch, float64, CPU, 차원 3, pytest 106개). 확률 흐름 ODE와 SDE의 끝 분포는 평균·공분산 상미분방정식을 RK4로 풀어 확인했습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다(원문은 arXiv:2303.08797).

## 검증 결과 (요약)

- 연속 방정식, 정방향·역방향 FPE, ODE와 SDE의 끝 분포, 순간 변수 변환 우도, 정류(정리 47), 확산 보간(정리 31)은 닫힌 식에서 1e-6 이하의 오차로 맞습니다.
- flow matching, rectified flow, SD3형 한쪽 선형, DDPM의 ε-예측, SBDM(VP)의 확률 흐름, DDIM 갱신이 모두 같은 틀의 계수 선택임을 닫힌 식 항등식으로 확인했습니다(1e-11 이하).
- **정리 23의 인쇄된 상계 (2.45)는 틀립니다.** (B.44)에서 나오는 `KL <= (1/eps)(dL_b + eps^2 dL_s)`가 54개 설정에서 모두 성립하고, 인쇄식은 15개에서 깨집니다(최대 KL/상계 3.56). (2.49)의 eps*는 유도식과 맞습니다.
- 표기 정오표: 식 (4.9)의 alpha, beta 순서, (4.11)이 (4.8)을 만족한다는 서술, (3.9) 아래 `u - s = b`(정답은 `u - a s = b`), 그림 15 캡션과 표 3의 gamma.
- 식 (5.14)의 잡음 제거 스킴은 일관되지만 전역 1차 수렴입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 확률 보간, 정리 6–8, 우도 제어, 보간 종류, 다른 틀과의 연결, 실험, 판본 차이(v1 대 v4) |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구(초록 수준), 자료 |
| `analysis/03_analysis.md` | 식 유도 검산, 최소 구현이 확인한 성질, 정리 23 수치, 표기 정오표, 대응표, 통계 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 저자 코드 대조 D1-D6 |
| `analysis/minimal_impl.py` | 최소 구현 (가우스 닫힌 식, RK4 모멘트 ODE, KL·손실 구적) |
| `analysis/test_minimal_impl.py` | pytest 106개 (약 46초, 메모리 약 320 MB) |
| `analysis/theory_check.py`, `theory_results.json` | 정리 23 수치와 SBDM 절단 편향 등 (약 1분) |
| `analysis/plot_theory.py`, `figures/theory_checks.png` | 차트 (우리가 그림) |

## 재실행

```bash
pip install torch pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 106 passed
python3 theory_check.py                       # theory_results.json
python3 plot_theory.py                        # ../figures/theory_checks.png
```

## 출처와 라이선스

- 논문: arXiv 2303.08797 (v4가 JMLR 판), arXiv abs 페이지의 라이선스는 arXiv 비독점 배포 라이선스입니다(JMLR PDF 첫 쪽에는 CC-BY 4.0 표기가 있으나 abs 기준으로 판단해 논문 그림은 넣지 않았고 차트는 직접 그렸습니다).
- 학회: JMLR 2025(jmlr.org/papers/v26/23-1605.html에서 제목, 저자, 권호, 쪽수 확인).
- 저자 코드 `malbergo/stochastic-interpolants`는 LICENSE 파일이 없어 이 노트에 포함하지 않았습니다.
