# The Curse of Recursion (arXiv:2305.17493) / Nature 2024 분석 노트

*The Curse of Recursion: Training on Generated Data Makes Models Forget*(arXiv v3, 2024-04-14)와 제목·내용이 다른 Nature 판 *AI models collapse when trained on recursively generated data*(Nature 631:755-759, 2024, DOI 10.1038/s41586-024-07566-y)를 닫힌 식·정확한 선형대수 검산, PDF 벡터 그림 판독(그림 4, 10, 11), 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 몬테카를로 재표본 시뮬레이션, 모델 학습·추론, 데이터 다운로드, 코드 실행은 하지 않았습니다.

## 결과 요약

- 1차원 가우시안 재귀 적합의 정확식 E[R] = σ²[Σ1/M_i + 2(1 − Πc(M_i))]에 대해 v3 식 4는 선행 차수에서 맞고(0.997–1.04배) v1 식 4는 0.70–0.73배로 틀렸습니다. 식 5(분산)는 정확값 2.5N²σ⁴/M²의 0.5–0.8배입니다.
- 붕괴의 시간 척도는 약 1.4 M세대(σ_n 중앙값 절반 1.386(M−1), 이산 사슬 기대 흡수 1.19–1.33 M). 세대가 M을 넘으면 위험의 발산은 평균의 임의 보행이 전부입니다.
- OPT-125m test 퍼플렉시티는 1세대에서 33.8 → 60.7(원본 0%)로 한 번 뛰고 이후 52.3까지 내려갑니다(세대 2–9 기울기 −0.23/세대, p=0.0015). 원본 10%는 33.8 → 40.8 → 37.0. 오차 막대 반폭은 모두 1.38–1.43으로 시드 SD가 아닙니다.
- LLM 실험은 "실분포의 꼬리 소실"을 직접 재지 않았고(생성 문장 퍼플렉시티의 상위 꼬리는 늘고 중앙값도 오름) 5-빔 탐색 디코딩을 포함한 루프의 결과입니다.
- 공개 코드(Zenodo)는 `plt_model.py`가 없어 재현할 수 없고, repetition_penalty 3.0, `np.std`(ddof=0), 보존 10%의 출처, VAE의 새 표본에서 논문 서술과 어긋날 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C9, 한계 |
| `analysis/02_prior_work.md` | 출처, v1·v3·Nature 판 차이, 이후 문헌(초록 수준) |
| `analysis/03_analysis.md` | 정확식 검산, 그림 4·10·11 재계산과 검정 |
| `analysis/04_code_verification.md` | 논문 ↔ 공개 코드 대조 D1–D7 |
| `analysis/*.py`, `*.json` | 계산·판독·그래프 스크립트와 결과 |
| `figures/` | 그래프 네 장 |

## 재실행

원문 PDF는 이 폴더에 없으므로 받습니다. 스크립트는 이 폴더 루트에서 실행합니다.

```bash
pip install numpy scipy mpmath matplotlib pymupdf     # CPU, 수 초
mkdir -p paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2305.17493v3
python3 -I analysis/theory_check.py paper/paper.pdf analysis/theory_check_results.json
python3 -I analysis/extract_fig10.py paper/paper.pdf analysis/fig10_points.json
python3 -I analysis/extract_fig11.py paper/paper.pdf analysis/fig11_hist.json
python3 -I analysis/recompute_figs.py analysis/fig10_points.json analysis/fig11_hist.json analysis/recompute_figs_results.json
python3 -I analysis/make_figures.py analysis figures
```

## 출처와 라이선스

- arXiv 판은 CC BY-NC-SA 4.0이라 원문과 논문 그림을 넣지 않았습니다. Nature 판은 CC BY 4.0입니다.
- 공개 코드는 Zenodo 10.5281/zenodo.10866595(CC BY 4.0)이고 정적으로만 읽었으며 이 폴더에 넣지 않았습니다.
