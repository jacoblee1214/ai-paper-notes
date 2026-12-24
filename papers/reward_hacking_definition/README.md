# Defining and Characterizing Reward Hacking (arXiv:2209.13085) 분석 노트

Skalse, Howe, Krasheninnikov, Krueger, *Defining and Characterizing Reward Hacking* (NeurIPS 2022 포스터, 공식 제목은 "Defining and Characterizing Reward Gaming")을 구현 모드로 분석한 노트입니다. 해킹 불가능(정의 1)과 단순화(정의 2), 열린 정책 집합에서는 자명하지 않은 쌍이 동치일 때만 해킹 불가능하다는 정리 1, 유한 정책 집합의 정리 2, 3과 따름정리 3을 유도해 검산하고, 작은 유한 MDP에서 점유 측도로 J를 계산해 두 보상의 해킹 불가능을 판정하는 최소 구현(numpy, scipy)을 pytest 32개로 확인했습니다. 학습, 모델 추론, 합성 자료의 반복 표집은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다 (원문은 arXiv:2209.13085v2, 공식 코드는 github.com/nikihowe/reward-hacking-paper).

## 검증 결과 (요약)

- 두 상태 MDP 부록 D.1의 순서 개수(24개 강순서 중 12개, 동점 순서 12개)와 목록, 부록 E·F 그림의 간선 수(30개, 24개)는 전수 열거와 정확히 일치합니다.
- **정리 3은 dim을 아핀 차원으로 읽을 때만 맞습니다.** 일차독립 벡터 수로 읽으면 4,964건 중 1,016건이 틀립니다.
- **정리 2와 따름정리 3은 정책이 둘이거나 점유 측도가 한 직선 위에 있으면 반례입니다.** 필요한 조건은 아핀 차원 ≥ 2입니다. 이 정정은 저자 확인 전입니다.
- 정책 집합을 격자로 넓히면 결정적 정책에서 해킹 불가능했던 R2가 해킹 가능해지고, 3팔 밴딧에서는 닫힌 식 m ≥ N + 1이 전수와 일치합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(정의·정리 번호), 한계, 판본과 제목 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 식 유도, 최소 구현과 테스트, 부록 D·E·F 재현 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C10, 논문 내부·코드 대조 D1–D7 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy, scipy) |
| `analysis/test_minimal_impl.py` | pytest 32개 (1.7초) |
| `analysis/derivation_checks.py`, `derivation_results.json` | sympy 정확 산술 검산과 전수 열거 수치 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그림 한 장 |

## 재실행

```bash
pip install numpy scipy sympy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/minimal_impl.py
python3 analysis/derivation_checks.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2209.13085, arXiv 비독점 배포 라이선스(CC BY가 아님). 이 게시본은 논문 그림을 싣지 않고 그림 한 장은 우리가 그렸습니다.
- 논문의 정리·예제 수치는 인용 범위에서 옮긴 것입니다.
