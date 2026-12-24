# Semantic Uncertainty (arXiv:2302.09664) 분석 노트

Kuhn, Gal, Farquhar, *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation* (ICLR 2023 스포트라이트)를 구현 모드로 분석한 노트입니다. 식 유도 검산, 고정된 함의 행렬과 로그 확률을 입력으로 받는 numpy 최소 구현(NLI 모델 없음)과 pytest 36개, 논문 표 2, 5-7과 부록 B.2의 재계산, 이후 Nature 2024 판과의 차이 정리를 담았습니다. 학습, 모델 추론, 합성 자료의 반복 표집, API 호출은 하지 않았습니다. 논문 원문 PDF, 논문 그림, 공식 코드, 데이터셋 문항 예시는 넣지 않았습니다 (원문은 arXiv:2302.09664v3, 공식 코드는 github.com/lorenzkuhn/semantic_uncertainty).

## 검증 결과 (요약)

- 식 4(서로 다른 군집 균등 평균)는 "식 3의 불편 추정량"이 아닙니다. 참 군집 확률을 주고 정확히 열거하면 M이 2 이하일 때만 불편이고, p=(0.8, 0.2), M=10에서 기댓값 0.842 대 참값 0.500입니다.
- 정규화한 정의에서는 모든 표본이 같은 뜻이면 엔트로피 0이고 군집을 합치면 줄거나 같습니다(표본 6개의 분할 203개 전수). 식 4와 공식 코드에서는 둘 다 성립하지 않습니다.
- 군집 규칙이 논문(양방향 함의), 공식 코드(모순이 아니면 같음, 쌍별 덮어쓰기), Nature 판(첫 구성원 비교)에서 다르고, Algorithm 1은 인쇄본대로 읽으면 분할이 아닙니다. 비추이 함의에서 순서에 따라 군집이 달라지는 예를 시험으로 고정했습니다.
- 표 재계산: TriviaQA의 AUROC 우위는 표본 오차 위(근사 z 3.8 이상), CoQA는 약함(z 1.3-2.8). 부록 B.2의 95.5%는 300개 라벨로는 불가능합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 주장, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, Nature 2024 판과의 차이, 이후 연구 |
| `analysis/03_analysis.md` | 식 유도, 최소 구현과 테스트, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C8, 논문-코드 대조 D1-D9 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy) |
| `analysis/test_minimal_impl.py` | pytest 36개 |
| `analysis/derivation_checks.py`, `derivation_results.json` | sympy 유도 검산 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (인쇄 수치 입력) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그림 한 장 |

## 재실행

```bash
pip install numpy sympy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/derivation_checks.py
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2302.09664, CC BY 4.0(arXiv abs 페이지 확인). 이 게시본은 논문 그림을 싣지 않고 그림 한 장은 우리가 그렸습니다.
