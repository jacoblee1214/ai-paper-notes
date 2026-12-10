# ReSQue (arXiv:2611.41446) 분석 노트

*ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression*(Choi 외, KAIST·NVIDIA, 학회 표기 없음 (arXiv))의 인쇄된 표 산술, 문항 수로 계산한 표본 오차, 질의-목표 거리(KL)와 정확도 상관, 오라클 선택의 식 유도, KV 바이트·파라미터·FLOPs·지연 세기를 논문의 표로 재계산해 검증한 자료입니다. 공식 저장소에는 아직 코드가 없고 영상·문항별 결과도 공개되지 않아 **짝 검정은 하지 못했고, 모델 호출, 시뮬레이션, 학습, 설치, 코드 실행, 데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트(그림 4, 5)만 넣었고 나머지 그래프는 직접 그렸습니다. 원문은 arxiv.org/abs/2611.41446(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험 설정, 주장별 근거 위치, 한계, 학회·판본·라이선스 |
| `analysis/02_prior_work.md` | 계보(질의의 출처별 분류), 구성 요소 출처, 코드·프로젝트 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 군별 문항 수 복원, 표본 오차와 Holm, 식 유도 검산, KL-정확도 관계, 비용 세기 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14(코드가 없어 논문 대 코드 대조는 없음) |
| `analysis/resque_recompute.py`, `resque_recompute_results.json` | 표 재계산, 통계, 유도 검산, 비용 세기 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/resque_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 약 15 MB 이하입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표이고 난수와 재표집은 쓰지 않습니다(표본 오차는 정규 근사, 스피어만 p는 순열 전수 열거).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 저장소(github.com/KAIST-Visual-AI-Group/ReSQue)는 2026-12-10 현재 README와 티저 그림뿐이고 라이선스 표시가 없습니다. 이 폴더의 분석과 스크립트는 논문 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
