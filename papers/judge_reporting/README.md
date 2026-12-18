# How to Correctly Report LLM-as-a-Judge Evaluations (arXiv:2511.21140) 분석 노트

Lee, Zeng, Jeong, Sohn, Lee, *How to Correctly Report LLM-as-a-Judge Evaluations* (ICML 2026)를 구현 모드로 분석한 노트입니다. LLM 판정자의 민감도·특이도로 원시 통과율을 보정하고(Rogan–Gladen) 시험 표본과 보정 표본의 불확실성을 넣은 구간을 내는 식(식 4–10, 명제 5.1, 5.2, 6.1, 표 2, 부록 B)을 유도해 검산하고, numpy 최소 구현과 pytest 56개로 결정적 성질을 확인했습니다. 논문의 몬테카를로 포함률은 이항 분포의 모든 결과를 확률로 더하는 정확 열거로 다시 구했고(난수 없음) 두 시스템 차이 구간과 후속 문헌(Chen 외 2026)과의 분산 비교를 더했습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다 (원문은 arXiv:2511.21140, 저자 코드는 github.com/UW-Madison-Lee-Lab/LLM-judge-reporting). numpy를 쓴 이유: 통계 방법이라 신경망이 필요 없습니다.

## 검증 결과 (요약)

- 식(4), (9), (10)은 유도와 sympy로 맞고, 구간(6)의 정확 포함률은 논문 8개 설계 × 21개 θ에서 0.950–0.972로 명목 수준 이상(양끝은 보수적)입니다.
- 본문 예시 "p-hat = 0.3일 때 길이 0.1 미만에 m ≈ 200"은 같은 식으로 총 m ≈ 370입니다(v1의 "m0 = m1 ≈ 200"이 v2에서 총 m으로 바뀐 단위 오기).
- 알고리즘 1은 q → 1의 근사로 정확한 최적 배분 (1−θ)√(q0(1−q0)) : θ√(q1(1−q1))과 다르고 동일 배분보다 나쁜 곳이 있습니다.
- 보정이 제곱오차에서 이기는 최소 보정 표본은 판정자가 좋을수록 큽니다(q = 0.9, 0.95, 0.99에서 54, 90, 390개).
- 점근 분산은 PPI가 더 작고(표준오차 비 q = 0.9에서 1.19, 0.6에서 3.9) 이 논문의 선택 근거는 분포 이동 강건성입니다. 시스템마다 판정자 오류율이 다르면 공통 q 보정은 거짓 차이를 만듭니다.
- 공식 코드는 부록 F와 같고 p-hat ≈ 0에서 배분이 반대로 가는 가장자리 분기가 있습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표·그림 번호), 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 유도, 정확 열거, 그림 3 재계산, 배분, 영역, 두 시스템 차이, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C13, 공식 코드 대조 D1–D5 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy) |
| `analysis/test_minimal_impl.py` | pytest 56개 (0.9초) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 (13.6초) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install numpy sympy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2511.21140, CC BY-SA 4.0(arXiv abs 페이지 확인). 이 저장소의 규칙(CC BY 또는 CC0만)에 따라 논문 그림은 싣지 않았고 그래프 한 장은 모두 우리가 그렸습니다.
- 학회: ICML 2026 포스터(icml.cc/virtual/2026/poster/63607).
