# Rectified Flow (arXiv:2209.03003) 분석 노트

Liu, Gong, Liu의 *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*(ICLR 2023 구두 발표)를 구현 모드로 분석한 노트입니다. 신경망 대신 1차원 가우시안 혼합과 다차원 가우시안 결합의 닫힌 식 속도장으로 정리와 식, 보간 곡선 비교를 검산했습니다(PyTorch CPU float64, 분위수 격자와 구적법, 몬테카를로 없음, pytest 59개). 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, FID 재현은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2209.03003, 공식 코드는 github.com/gnobitab/RectifiedFlow, 라이선스 명시 없음).

## 결과 요약

- 정확한 속도장에서 주변분포 보존(정리 3.3, cdf 편차 ≤ 3.5e-8), 여섯 볼록 비용의 비증가(정리 3.5), 식 (13)(가우시안에서 2.4e-10)이 성립하고, 1차원과 가우시안에서는 reflow 한 번이 고정점입니다(1차원 종점 사상이 단조 사상과 ≤ 1.5e-6).
- 직선 결합이 최적은 아닙니다. 비가환 공분산의 2차원, 3차원 가우시안에서 고정점의 이차 비용이 W2² 최적보다 21.4%, 10.8% 큽니다. 가환이면 최적입니다.
- 독립 결합에서 t = 0의 오일러 한 스텝은 E[X1] 한 점이고, 경로는 결합이 최적(비용 0)이어도 곧지 않을 수 있습니다(π0 = π1 = N(0,1)에서 S = 0.429).
- "VP, sub-VP는 reflow로 직선화되지 않는다"는 같은 비선형 보간으로 reflow할 때만 맞습니다(sub-VP S: 1단계 0.863, 2단계 0.487, 선형 보간이면 0). VP는 t = 0.5까지 변위가 0.22%로 초반이 느립니다.
- 후속 계산(2027-01-02): 2차원 세 봉우리 혼합에서 reflow 한 번이 비용 격차의 99%를 메우지만 교차 정도 V는 1회 뒤에도 잡음 바닥의 5–9배이고, 커널이 넓으면 비용이 최적 배정 아래로 내려가며 주변분포가 깨집니다. 기울기장으로 제한한 정류의 고정점은 가우시안에서 W2-최적(Brenier 사상)입니다.
- 서론의 "FID 4.85, 재현율 0.51"은 표 1(a)의 한 행이 아니고(증류 2-정류 흐름 (4.85, 0.50), 3-정류 흐름 (5.21, 0.51)), 영역 적응(표 2)의 Office-Home 1위는 CORAL과 z = 0.86(± = 표준오차 가정)입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(세 편은 본문, 나머지는 초록 수준), 검산·표 재계산, 주장 C1–C18과 코드 대조 D1–D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 59개 |
| `analysis/r2_nw_reflow.py`, `r3_r4_gaussian.py`, `r6_eps_truncation.py`와 결과 json | 후속 계산: 2차원 혼합의 커널 reflow, 기울기장 제한 정류와 식 (20) 가중 손실, eps 시간 절단 |
| `analysis/run_checks.py`, `run_checks_results.json` | 속도장, 정리, 보간 곡선, 다차원 가우시안 reflow, 표 산술 검산과 결과 |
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

- 논문: arXiv 2209.03003v1, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 계산해 그렸습니다.
- 공식 코드(gnobitab/RectifiedFlow)는 라이선스가 명시되지 않았고 복사하거나 실행하지 않았으며, 이 폴더의 구현은 논문 식으로 직접 짰습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
