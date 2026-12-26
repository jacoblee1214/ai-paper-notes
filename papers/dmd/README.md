# DMD (arXiv:2311.18828) 분석 노트

Yin 등, *One-step Diffusion with Distribution Matching Distillation* (MIT, Adobe Research, CVPR 2024)를 구현 모드로 분석한 노트입니다. 끝점이 가우스이면 확산된 KL의 기울기와 점수 차 식이 닫힌 식이라, 신경망·학습·표본 평균 없이 논문의 식을 확인했습니다(PyTorch, float64, CPU, pytest 53개). 논문 원문 PDF와 논문 그림은 넣지 않았습니다(원문은 arXiv:2311.18828). DMD(1)의 공식 코드는 공개가 확인되지 않았습니다.

## 검증 결과 (요약)

- 식 (7)은 가중 1일 때 확산된 KL `KL(q_t^fake || q_t^real)`의 정확한 기울기입니다(autograd와 닫힌 식 최대 차 4e-16, 식 (7)을 구현한 구적 대리 손실과 1e-16). 두 분포가 같으면 기울기는 0입니다.
- 가중 `sigma^p/alpha`의 기울기는 날카로운 진짜 분포에서 sigma -> 0일 때 `sigma^(p-2)`로 변합니다. 식 (8)의 p = 2만 상수입니다. 폭이 있는 진짜 분포에서는 평평하지 않습니다.
- 양봉 진짜 분포에서 분포 일치만으로는 각 모드 위에 정지점이 있습니다(KL = ln 2). 회귀 손실이 이를 해결한다는 것은 이 노트에서 확인하지 못했습니다(학습 필요).
- 지연된 가짜 점수는 `-a^2 S_old^-1 (mu - mu_old)`의 편향을 만듭니다.
- 부록 알고리즘 2의 의사코드는 식 (7)(8)의 1/alpha 배입니다.
- 표는 모두 단일 실행이고, 표 4의 수치는 학습 중 12번 조정한 끝의 값이며, 무조건 CIFAR-10(표 6)에서는 Consistency Model(3.55)이 DMD(3.77)보다 낮습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 한계 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 후속 연구(초록 수준), 자료 |
| `analysis/03_analysis.md` | 식 유도 검산, 최소 구현이 확인한 성질, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 논문 내부 대조 D1 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 최소 구현과 pytest 53개 (약 3초) |
| `analysis/theory_check.py`, `theory_results.json`, `plot_theory.py`, `figures/dm_checks.png` | 한 번에 도는 점검과 차트 (우리가 그림) |

## 재실행

```bash
pip install torch pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 53 passed
python3 theory_check.py                       # theory_results.json
python3 plot_theory.py                        # ../figures/dm_checks.png
```

## 출처와 라이선스

- 논문: arXiv 2311.18828 (v4), arXiv abs 라이선스는 CC BY 4.0입니다. 논문 그림은 생성 이미지 샘플이라 넣지 않았고 차트는 직접 그렸습니다.
- 학회: CVPR 2024(Crossref의 IEEE/CVF 논문집 DOI 10.1109/CVPR52733.2024.00632에서 제목 확인).
