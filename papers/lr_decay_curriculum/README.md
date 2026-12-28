# How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining (arXiv:2511.18903) 분석 노트

Luo 외(ICLR 2026 구두)를 검증 모드로 분석한 노트입니다. 품질 오름차순 커리큘럼 사전학습에서 학습률 감쇠가 좋은 데이터의 학습률 몫을 줄여 이득이 상쇄된다는 주장과, 종료 학습률을 올리거나 체크포인트 평균으로 바꾸면 이득이 생긴다는 처방을, 표 재계산, 평가 세트 크기 추정과 표본 오차, 14,305스텝 학습률 산술과 1차원 이차 모형, 모델 평균 가중 검산, 4절 장난감 모형의 정확한 재귀, 그림 5의 벡터 마커에서 읽은 값으로 점검했습니다. 공식 코드와 저자 결과 파일은 공개되어 있지 않습니다. **모델 학습, 추론, 표본 추출, 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY-NC-SA 4.0이라 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다(그림 5에서 읽은 값으로 다시 그린 차트는 캡션에 출처를 적었습니다). 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2511.18903).

## 검증 결과 (요약)

- 표 1·2·6·7·10·11·12의 평균과 증감이 모두 일치합니다(최대 0.01). 감쇠 길이 6/18/37%에서 마지막 20% 데이터의 학습률 합은 균일 몫의 0.84/0.46/0.21배(코사인 0.07배)이고, 그림 2(b)(d)·1(c)에서 읽은 최종 검증 손실 차이(오름차순 − 균일)는 이 몫과 상관 0.96(구성 7개)입니다. 그림 1(b)의 기본 WSD는 학습률 곡선에서 마지막 37%에서 감쇠하는 것으로 읽힙니다. 다만 상수 학습률의 이득은 중요도 가중으로 설명되지 않습니다.
- 시드 반복이 없고 ARC는 개발 세트(299, 570문항)입니다. Avg 8과제의 이항 SE는 0.60%p이고 헤드라인 +0.39는 z 0.46–1.03입니다. 상수 학습률의 +1.57은 ARC 두 과제가 117%입니다.
- 초록의 +1.64는 그림 5(b)의 49.34 − 47.70으로만 재현되고 표 2의 기준선은 47.49입니다. 최고 대 최고는 +1.06이고 그림 5(a)의 +0.46은 격자 최댓값의 기대 편향(+0.38)과 비슷합니다. 표 6에는 균일 행이 없습니다.
- 평균은 마지막 구간 갱신에 EMA 0.2, SMA 0.17, WMA 0.05를 곱하고 EMA 정의가 부록 B와 알고리즘 1에서 다릅니다.
- 장난감 모형은 지수(WSMD −0.657, SWA −0.667)가 맞고, WSD 오름차순은 이미 균일의 1%이며 WSMD·SWA의 우위는 M ≳ 2,000부터입니다. 1-sqrt 감쇠로 다시 풀면 WSMD의 우위는 감쇠 모양에 의존하고, WSD의 감쇠 길이를 최적화하면 SWA와의 차이가 약 5%로 줄어듭니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 표본 오차, 학습률 산술, 평균 가중, 장난감 모형, 그림 5 읽은 값, 보조 표 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C13, 불일치 D1–D9 |
| `analysis/lrdecay_checks.py`, `lrdecay_checks_results.json` | 검증 스크립트(part: tables, splits, lrmass, avgw, toy, fig5)와 결과 |
| `analysis/read_fig5.py`, `fig5_reads.json` | 그림 5 벡터 마커 읽기와 결과 |
| `analysis/read_figs_decay.py`, `figs_decay_reads.json` | 그림 1, 2, 3, 8, 9 벡터 곡선 읽기와 결과 |
| `analysis/lrdecay_r_checks.py`, `lrdecay_r_results.json` | 그림 읽은 값과 학습률 몫의 상관, 곡률 스펙트럼 확장, 1-sqrt WSD·EMA 정확한 재귀 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 4개 |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2511.18903v3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/read_fig5.py   # fig5_reads.json 생성(원문 PDF와 pymupdf 필요)
python3 analysis/read_figs_decay.py   # figs_decay_reads.json 생성(같은 조건)
python3 analysis/lrdecay_r_checks.py all
python3 analysis/lrdecay_checks.py all && python3 analysis/make_figures.py
```

검증은 CPU에서 수 초이고 메모리는 최대 약 13 MB입니다(numpy, scipy, matplotlib 필요). `read_fig5.py`만 원문 PDF가 있어야 돕고, 읽은 값은 `fig5_reads.json`에 들어 있어 나머지는 PDF 없이 돕니다.

## 출처와 라이선스

논문은 CC BY-NC-SA 4.0입니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과이고 논문 그림은 포함하지 않습니다. 표 값은 논문 표를 옮겨 적었습니다.
