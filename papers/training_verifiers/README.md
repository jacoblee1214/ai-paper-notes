# Training Verifiers (arXiv:2110.14168) 분석 노트

*Training Verifiers to Solve Math Word Problems* (Cobbe 외, OpenAI, arXiv v2, 2021-11-18)를 모델 추론과 학습 없이 검증한 자료입니다. 공식 저장소의 GSM8K 데이터와 저자가 올린 문항별 모델 풀이로 통계와 짝지음 검정을 다시 계산하고, 논문 그림의 점을 PDF 벡터에서 읽고, 검증기 점수 분포가 주어졌을 때 best-of-N과 상위 k 투표의 정확도를 정확히 계산하는 최소 구현(`analysis/minimal_impl.py`)을 담았습니다. 논문 원문 PDF와 논문 그림, GSM8K 데이터 파일은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아닙니다). 그림 세 장은 우리가 새로 그린 그래프입니다.

## 구현 가능성 (요약)

- **학습·검증기 코드와 가중치는 공개되지 않았습니다.** 공개된 것은 GSM8K 데이터, 계산기 코드, 문항별 모델 풀이 파일입니다. 모델 추론은 하지 않았습니다.
- **최소 구현과 시험은 CPU에서 수 초에 돕니다** (numpy, pytest 74개).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌(초록 수준 표시), 자료 표 |
| `analysis/03_analysis.md` | 데이터 통계, 짝지음 검정, 그림 판독, 정확식 유도, 계산량 어림 |
| `analysis/04_claim_verification.md` | 주장 검증 (C1-C12) |
| `analysis/minimal_impl.py` | 풀이 파싱, best-of-N 정확식, 단조 정리, 상위 k 투표, 통과하면 멈추는 재시도 |
| `analysis/test_minimal_impl.py` | pytest 74개 |
| `analysis/gsm8k_stats.py`, `digitize_figures.py`, `recompute_results.py`, `plot_figures.py` | 재계산 스크립트와 결과 JSON |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install numpy matplotlib pymupdf pytest
mkdir -p paper data
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2110.14168v2
B=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
for f in train test example_model_solutions; do curl -sL $B/$f.jsonl -o data/$f.jsonl; done   # 합 7.5 MB, 커밋 3101c7d
python3 -I analysis/digitize_figures.py        # analysis/digitize_results.json
python3 -I analysis/gsm8k_stats.py             # analysis/gsm8k_stats_results.json
python3 -I analysis/recompute_results.py       # analysis/recompute_results.json
python3 -I analysis/plot_figures.py
python3 -m pytest analysis -q                  # data/가 없으면 데이터 시험은 건너뜀
```

## 출처와 라이선스

- 논문은 arXiv에 올라 있습니다(arXiv 비독점 배포 라이선스, CC BY 아님). 원문 PDF와 논문 그림은 넣지 않았습니다.
- GSM8K 데이터와 계산기는 `github.com/openai/grade-school-math`(MIT)에 있습니다. 이 노트는 데이터 파일을 포함하지 않고 받는 명령만 둡니다.
