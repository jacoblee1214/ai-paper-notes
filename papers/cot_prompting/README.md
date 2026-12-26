# cot_prompting (arXiv:2201.11903) 분석 노트

*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*(Wei 외, NeurIPS 2022 포스터, 분석 판 arXiv v6)의 부록 표 1–7 재계산과 표 사이 정합(MAWPS 열, 본문 대 표), 정확도 격자 검사, 표본 오차와 Holm 보정, 규모·창발 점검(크기 점 수, 우연 수준 아래 칸, 로짓 척도), 길이 일반화, 예시·주석자 민감도, 절제, SOTA 비교, 판본 v1–v6 비교, 주장 검증(C1–C10)입니다. 공식 코드와 문항별 결과가 없어 모든 검정은 인쇄된 정확도와 문항 수로 한 비짝 z입니다. 모델 추론, 시뮬레이션, 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설계, 핵심 결과, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 표본 오차, 창발 점검, 길이 일반화, 민감도, 절제, SOTA |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 표 상수와 재계산 |
| `analysis/digitize_fig7.py`, `digitize_fig7.json` | PDF 벡터에서 그림 7 곡선 읽기 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프(자체 5장, 논문 그림 6장) |

## 재실행

원문 PDF를 `paper/paper.pdf`에 받아 둡니다(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2201.11903v6`).

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   # numpy, scipy
python3 -I analysis/digitize_fig7.py                 # pymupdf
python3 -I analysis/plot_figures.py                  # matplotlib
```

표의 인쇄값은 `recompute.py`의 상수(PDF에서 손으로 옮기고 `pdftotext` 결과와 행별로 대조)이고, 그림 7의 값은 PDF 벡터 좌표에서 읽은 것이라 인쇄된 수치가 아닙니다. 상식·기호 과제의 평가 문항 수는 논문에 없어 유의해지는 최소 N으로 다루었습니다.

## 출처와 라이선스

논문은 CC BY 4.0이며 차트 여섯 장(그림 2, 4, 5, 6, 7, 8)을 넣었습니다. 프롬프트 예시 전문이 든 그림 1·3과 모델 출력이 든 그림 10은 넣지 않았습니다. 원문 PDF는 넣지 않았습니다. 공식 코드는 없습니다.
