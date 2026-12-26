# llm_monkeys (arXiv:2407.21787) 분석 노트

*Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*(Brown 외, 분석 판 arXiv v3, 학회 표기 없음)의 수치를 논문에 인쇄된 값과 닫힌 식으로 다시 계산하고, 공식 코드와 정적으로 대조한 기록입니다(차이 D1-D11, 주장 C1-C12). 저자의 표본 파일(22개, 333 MB-1.27 GB)은 받지 않았고, 모델 추론, 학습, API 호출, 코드 실행, 가중치 다운로드는 하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 판본 차이(v1-v3) |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 정수 복원, 식 1 검산, 식 3 끝점, 문항 수 오차, 베타 이질성, SWE-bench Lite의 오라클·오탐 증폭, FLOPs, 재시도 이득 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 D1-D11, 주장 검증 C1-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산(이항 합과 감마 함수의 정확 계산, 난수 없음) |
| `analysis/plot_figures.py`, `report/crop_figures.py`, `report/figures/` | 그래프(자체 네 장)와 논문 그림 차트 세 장 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2407.21787   # 그림 자르기에 필요
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy
python3 -I analysis/plot_figures.py                         # matplotlib
python3 report/crop_figures.py                              # pymupdf, Pillow (paper/paper.pdf 필요)
```

논문의 인쇄값은 `recompute.py` 안의 상수입니다.

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY 4.0이며 차트 세 장(그림 2, 5, 7)을 출처(Brown 외 2024)와 함께 넣었습니다. 원문 PDF와 공식 코드는 넣지 않았습니다.
