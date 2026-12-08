# Which Metrics Save the Most Human Annotation? (arXiv:2608.26638) 분석 노트

Gao, Sicilia, Shi, *Which Metrics Save the Most Human Annotation? Prediction-Powered Evaluation and Meta-Evaluation* (EMNLP 2026)를 구현 모드로 분석한 노트입니다. 예측 기반 추론(PPI)을 시스템 비교에 쓰는 식(식 3–5, Prop. 1–5, 짝짓지 않은 설계, 순열 검정, PPSR)을 유도해 검산하고, numpy 최소 구현과 pytest 42개로 결정적 성질을 확인했으며, 논문 부록 표 8–19로 PPSR의 크기를 다시 계산했습니다. 반복 표집 시뮬레이션은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다 (원문은 arXiv:2608.26638, ACL Anthology 2026.emnlp-main.827에서 받을 수 있고, 저자 코드는 github.com/CHATS-lab/ppi-eval). numpy를 쓴 이유: 통계 방법이라 신경망이 필요 없습니다.

## 검증 결과 (요약)

- 불편성(식 4)과 분산(Prop. 1), 최적 λ(식 5)는 유도가 맞고, 6점 배열의 7,776개 조합 정확 열거로 평균과 분산이 식과 일치합니다.
- 절감 비율은 ρ²·U/(L+U)입니다(U → ∞이면 ρ²). 유한 U의 필요 라벨 수 닫힌 식 L² + (U − n)L − nU(1 − ρ²) = 0을 유도했습니다.
- 논문 표 8–19에서 가장 좋은 지표도 PPSR이 0.093–0.186이라 사람 라벨의 9–19%를 아낍니다. "PPSR 0.4 = 40% 감소"는 가상 예입니다.
- PPSR 순위는 PDP와 Spearman 0.983–0.999로 사실상 같습니다.
- 공식 코드의 z 검정은 논문 Alg. 3과 같고, CI 도우미는 분산 추정량이 다릅니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 유도, 닫힌 식, 표 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C11, 공식 코드 대조 D1–D6 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy) |
| `analysis/test_minimal_impl.py` | pytest 42개 (0.3초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 8–19 재계산 |
| `analysis/table_ppsr.json`, `table_segment.json` | 논문 PDF에서 옮긴 표 8–19 (소수 셋째 자리) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2608.26638, arXiv 비독점 배포 라이선스(arXiv abs 페이지 확인). 분석한 Anthology 판 PDF에 ©2026 ACL 고지가 있어 논문 그림은 싣지 않았고, 그래프 한 장은 모두 우리가 그렸습니다.
- 표 8–19의 값은 논문에서 옮긴 것(인용 범위)이고 원자료(WMT 점수)는 다루지 않았습니다.
