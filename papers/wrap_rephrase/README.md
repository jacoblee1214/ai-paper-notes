# Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling (arXiv:2401.16380) 분석 노트

Maini 외(ACL 2024 본회의, Anthology 2024.acl-long.757)를 검증 모드로 분석한 노트입니다. 공식 코드를 찾지 못해 논문의 표·그림·주장을 ACL Anthology 판과 arXiv v1에서 대조했습니다. 계산은 **표 재계산, 문항 표본 오차, 그림 벡터 도형에서 읽은 값, 비용 산술, 반복 유효 데이터 식**이고 **모델 학습, 추론, 재작성 생성, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** ACL Anthology 판이 CC BY 4.0이라 차트인 논문 그림 1의 (b)(c)와 그림 2를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2401.16380, aclanthology.org/2024.acl-long.757).

## 검증 결과 (요약)

- "약 3배 빠름"은 그림 1b 곡선 읽기에서 2.3-3.5배입니다(점선 기준 2.81배, RefinedWeb-300B 기준 2.4배). 실행 하나, 토큰 기준, 생성 비용 제외입니다.
- Pile perplexity "50% 이상"은 읽은 값으로 37.5-44.6%(1.6-1.7배)이고 arXiv v1 초록은 "10% 이상"이었습니다. ArXiv 3.69배 등 일부 영역에서 크고 21개 중 5개는 개선이 없습니다. 같은 모델의 평균이 그림 2(19.75)와 그림 1c(22.51)에서 다릅니다.
- 13개 제로샷 평균 이득은 Half C4 대비 +2.04%p(v1 +2.19)이고 문항 SE 0.52이나 과제 13개 중 3개만 z >= 1.96이며 TruthfulQA가 이득의 24-29%입니다. 두 판의 표 1은 8개 과제 값이 다르나(평가 지표 변경으로 보임) 이득은 같습니다. 학습 시드 분산은 없고 WRAP 행만 3회 평균입니다.
- 1.3B에서 생성을 포함한 총 GPU시간은 WRAP이 2.7-4.9배이고, 논문의 학습 비용 서술(256 GPU일)은 자체 처리량으로 계산한 444 GPU일의 58%입니다. 손익분기는 약 5-14B 매개변수(3배 속도 향상 가정)입니다.
- 기준선 C4-85B(3.5에폭)와 C4-170B(1.76에폭)는 반복 유효 데이터 식으로 283B와 297B라 이미 포화입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 연구, 이 저장소의 다른 분석과의 관계 |
| `analysis/03_analysis.md` | 표 재계산, 속도·perplexity·비용 검산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 불일치 D1-D12 |
| `analysis/wrap_checks.py`, `wrap_checks_results.json` | 재계산 스크립트와 결과 |
| `analysis/read_figs.py`, `fig_reads.json` | 그림 1b, 1c, 2, 3, 4, 12, 13의 벡터 도형에서 값을 읽는 스크립트와 결과 |
| `analysis/wrap_fig_rq.py`, `wrap_fig_rq_results.json` | 읽은 값으로 RQ1, RQ2, RQ5, RQ6 주장을 점검하는 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1(b)(c), 2와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/wrap_checks.py && python3 analysis/plot_figs.py
```

재계산은 CPU에서 1초 안팎이고 메모리는 약 13 MB입니다(numpy, matplotlib 필요). `analysis/read_figs.py`는 ACL Anthology 판 PDF(`paper/anthology.pdf`, aclanthology.org/2024.acl-long.757.pdf)가 있어야 돕니다(pymupdf). 스크립트는 저장소 루트가 아니라 이 폴더 구조(`analysis/`, `report/figures/`) 안에서 경로를 찾습니다.

## 출처와 라이선스

논문은 ACL Anthology에서 CC BY 4.0으로 배포됩니다(arXiv 판은 arXiv 비독점 배포 라이선스라 그림은 Anthology 판에서만 잘랐습니다). 표준 평가셋 크기(ARC-C 1,172 등)는 논문에 적혀 있지 않아 가정한 값입니다. 반복 유효 데이터 식의 R*_D는 Muennighoff 외(arXiv:2305.16264)의 적합값입니다.
