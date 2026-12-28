# A Bitter Lesson for Data Filtering (arXiv:2605.19407) 분석 노트

Mohri, Duchi, Hashimoto(Stanford, NeurIPS 2026 스포트라이트)를 검증 모드로 분석한 노트입니다. "계산이 충분하면 최고의 데이터 필터는 필터 없음"이라는 주장과 240T 풀에서 약 1e30 FLOPs에서 교차한다는 외삽을, 논문 그림 5·6의 벡터 마커에서 읽은 값으로 다시 적합하고(읽은 에폭이 그림 글자와 5% 안, 두 직선이 3.64e30, 9.02e29로 논문 3.6e30, 9.0e29 재현), 그림 1·3·8의 범례 수치로 풀 대 필터 격차, 주입 이득, 하류 점수 차이를 검정하고, 반복 가치 식과 공급 산술, 명제 7.1과 사실 C.2의 수치 검산을 했습니다. 공식 코드는 설정, 필터 설정, 주입 생성기, 스윕 실행기뿐이고 정적으로만 읽었습니다. **모델 학습, 추론, 데이터 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 도식·차트인 그림 1, 3, 5, 6을 출처와 함께 넣었습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2605.19407).

## 검증 결과 (요약)

- 240T 풀 외삽의 95% 예측 구간은 4에폭 선 3.0e29–4.5e31, 토큰/매개변수 600 선 4.2e27–1.9e32입니다. 외삽 거리는 풀 크기 3.3–4.0자릿수(적합 구간의 1.7–2.6배)이고 7B 점을 빼면 주황 예측이 10배 낮으며 2차를 맞추면 3–4자릿수 높습니다.
- 그림 6의 7B 점은 투영이고, 주황 7B 점의 계산량 1.7e23은 논문 전체 예산의 상한(약 7e22)보다 큽니다.
- 330M에서 풀이 이기는 폭은 0.02 NLL로 같은 풀의 그림 간 값 차이(0.01–0.06) 안이고, 1B는 0.09입니다. 섞은 단어 주입의 이득은 최대 0.04로 같은 요동 안입니다.
- 1B에서 하류 점수는 풀, Stop Words, English를 구분하지 못하고(SE 차이의 0.4–1.0배) 절대 수준이 우연에 가깝습니다. 비슷한 크기의 필터 결과 대조에서는 품질 필터가 이깁니다(100M DCLM-Baseline 3.74 대 87M RefinedWeb 3.92, 330M).
- 같은 총 토큰에서 RefinedWeb은 풀의 7.7배, DCLM-Baseline은 48배 반복되어 반복 가치가 0.29, 0.05로 떨어지고, 고정 품질 배율 모형은 교차 에폭이 풀 크기에 따라 커지는 것(1B에서 0.93 → 7.22)을 설명하지 못합니다.
- 명제 7.1은 수치로 맞고(최대 오차 7.1e-15) "해가 없음"만 예측하며 이득은 예측하지 못합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 자료 표 |
| `analysis/03_analysis.md` | 읽은 값 신뢰도, 풀 대 필터, 주입, 하류, 교차점, 외삽 재적합, 반복 가치 식, 공급 산술, 이론 검산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 불일치 D1–D8, 코드 확인 |
| `analysis/filtering_checks.py`, `filtering_checks_results.json` | 검증 스크립트(part: fig6, fig5, tables, downstream, repeat, supply, theory)와 결과 |
| `analysis/read_fig56.py`, `fig56_reads.json` | 그림 5·6 벡터 마커 읽기와 결과 |
| `analysis/make_figures.py` | 직접 그린 그래프 |
| `report/crop_figures.py`, `report/figures/` | 논문 그림 잘라내기(CC BY 4.0)와 그림 |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2605.19407v1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/read_fig56.py   # fig56_reads.json 생성(원문 PDF와 pymupdf 필요)
python3 analysis/filtering_checks.py all && python3 analysis/make_figures.py
```

검증은 CPU에서 수 초이고 메모리는 최대 약 12 MB입니다(numpy, scipy, matplotlib 필요). `read_fig56.py`와 `report/crop_figures.py`만 원문 PDF가 있어야 돌고, 읽은 값은 `fig56_reads.json`에 들어 있어 나머지는 PDF 없이 돕니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 논문 그림(paper_fig*)은 원문에서 잘라낸 것이고 출처는 Mohri, Duchi, Hashimoto, arXiv:2605.19407(CC BY 4.0)입니다. 이 노트의 문장과 직접 그린 그래프, 스크립트는 분석 결과입니다. 표 값은 논문 표와 그림 범례를 옮겨 적었습니다.
