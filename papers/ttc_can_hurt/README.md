# More Test-Time Compute Can Hurt: Overestimation Bias in LLM Beam Search (arXiv:2603.15377) 분석 노트

Dalal, Hallak, Chechik, Ziser (EMNLP 2026 본회의)를 구현 모드로 분석한 노트입니다. 잡음 있는 점수기로 n개 후보 중 상위 b개를 남길 때의 과대평가 편향(정규 순서통계량, 식 3), 임계 폭(식 8, 9, 11), 칸텔리 탈락 상한(식 7)을 결정적 수치 적분으로 다시 계산하고(numpy, scipy, pytest 142개), 논문의 표 1-6 산술을 점검했습니다. 모델 추론, 빔 탐색 재현, 학습, 몬테카를로는 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다 (원문은 arXiv:2603.15377, 최종본은 aclanthology.org/2026.emnlp-main.165).

## 검증 결과 (요약)

- 인쇄된 B_1 = 1.74σ, B_4 = 0.71σ, 59% 감소는 정확한 적분값 1.7359σ, 0.7149σ, 58.8%와 일치합니다.
- 극값 근사 σ√(2 ln m)은 모든 m에서 과대(m = 15에서 +34%)라 식 (8)의 임계 풀 크기는 정확한 값의 1/1.5-1/4.9입니다. 빔 유지의 식 (11)은 정확식과 6-10% 이내입니다.
- Δ_eff = 0에서 정답의 탈락 확률은 약 50%이고 칸텔리 상한은 거기서 1입니다.
- 두 부류의 점수 표준편차가 같은 가우스 점수기에서는 best-of-N 정확도가 N에 대해 줄지 않습니다. 끝-과제 하락에는 모형 밖 요인이 필요합니다(우리 계산).
- 표 3의 과목 평균이 표 1, 2의 모델 평균 이득과 균등 가중으로 맞지 않고, 표 5는 N 사이 차이가 표본 오차 안입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 자료 표 |
| `analysis/03_analysis.md` | 순서통계량, 근사 오차, 임계값, 탈락 확률, 표 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 코드 대조 D1-D3 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy, scipy) |
| `analysis/test_minimal_impl.py` | pytest 142개 (약 15초) |
| `analysis/derivation_checks.py`, `derivation_results.json` | 검산 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그림 한 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/minimal_impl.py
python3 analysis/derivation_checks.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2603.15377, arXiv 비독점 배포 라이선스(CC BY가 아님), 최종본 PDF에 ACL 저작권 고지. 이 게시본은 논문 그림을 싣지 않고 그림 한 장은 우리가 그렸습니다.
- 논문의 식 번호와 인쇄 수치는 인용 범위에서 옮긴 것입니다.
