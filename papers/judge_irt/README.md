# Diagnosing the Reliability of LLM-as-a-Judge via Item Response Theory (arXiv:2602.00521) 분석 노트

Choi, Park, Cho, Park, Kim, *Diagnosing the Reliability of LLM-as-a-Judge via Item Response Theory* (ICML 2026)를 구현 모드로 분석한 노트입니다. 프롬프트 변형을 등급 반응 모형(GRM)의 문항으로 보고 판정자를 진단하는 식(식 1, 2-7, 13, 부록 A.1)을 유도해 검산하고, 고정 모수에서만 계산하는 numpy 최소 구현과 pytest 70개로 결정적 성질(정보 함수의 닫힌 식, 척도·위치 불변성, 주변 신뢰도 ρ의 정확값, 식별 능선)을 확인했으며, 논문 표로 본문 주장을 다시 셌습니다. 모수 적합과 반복 표집은 하지 않았고 공식 코드는 정적으로만 읽었습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다 (원문은 arXiv:2602.00521, 저자 코드는 github.com/elu-lab/ICML2026-Diagnosing-the-Reliability-of-LLM-as-a-Judge-via-Item-Response-Theory). numpy를 쓴 이유: 고정 모수의 확률·정보·구적 계산이라 신경망이 필요 없습니다.

## 검증 결과 (요약)

- 식과 정보 함수는 맞습니다. 닫힌 식과 수치 이계 미분이 상대 오차 1e-5 안에서 같고, θ → aθ + c, β → aβ + c, α → α/a에서 확률·가능도가 불변이며 정보는 1/a²만큼 바뀝니다.
- ρ는 N(0,1) 사전에서 Var(E[θ|Y])와 같고 범주 수에 기계적으로 증가합니다. 변형이 하나이면 같은 점수 분포를 내는 (α, β) 능선 위에서 ρ가 0.07-0.69까지 움직여 α의 사전분포가 정합니다.
- 이진 기준(TopicalChat Groundedness)의 표 1 ρ 0.70-0.73은 변형 하나의 GRM 상한 2/π = 0.637을 넘습니다.
- Phase 2의 θ_ratio > 1 해석과 D_W의 위치 이동 해석은 판정자·사람이 각자 N(0,1)로 표준화되어 식별되지 않습니다.
- 140칸 중 15칸만 기준(C_V ≤ 0.10, ρ ≥ 0.70)을 만족하고(모두 NLP), 표 1과 표 10이 38칸에서 다릅니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 판본·제목 확인, 문제, 방법(식 번호), 실험(표 번호), 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 이후 문헌, 코드 표, 이 저장소의 관련 분석 |
| `analysis/03_analysis.md` | 식 유도 검산, 정보 함수, 불변성, ρ와 식별 능선, 표 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C17, 공식 코드 정적 대조 D1-D9 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy) |
| `analysis/test_minimal_impl.py` | pytest 70개 (약 1초) |
| `analysis/tables.json`, `extract_tables.py` | 논문 표 1·2·3·7·8·10·11의 값(인용 범위)과 그것을 PDF 텍스트에서 옮기는 스크립트 (원문 텍스트 필요) |
| `analysis/recompute.py`, `recompute_results.json` | 표 기반 재계산 |
| `analysis/toy_checks.py`, `toy_results.json` | 고정 모수 계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/recompute.py
python3 analysis/toy_checks.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2602.00521, CC BY 4.0(arXiv abs 페이지 확인). 논문 그림은 싣지 않았고 그래프 한 장은 모두 우리가 그렸습니다.
- 표의 값은 논문에서 옮긴 것(인용 범위)이고 판정 결과 등 원자료는 다루지 않았습니다.
