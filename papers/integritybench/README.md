# IntegrityBench (arXiv:2608.12345) 분석 노트

*IntegrityBench: Can LLMs Be Trusted as Co-Scientists? A Research Integrity Benchmark*(Manoharan Jayanthi 외, NeurIPS 2026 E&D 포스터)의 설계, 표 산술, 표본 단위와 군집, 우연·상수 전략 기준선, 추론·규모 효과의 검정력, 압력 비대칭의 크기, 면 분리의 층화 분석을 논문의 인쇄된 표로 재계산해 검증한 자료입니다. 벤치마크와 정답 열쇠는 Hugging Face 게이트이고 문항별 모델 결과는 공개되지 않아 **문항 단위 재계산은 하지 못했고, 모델 호출, 시뮬레이션, 설치, 공식 코드 실행, 데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식(그림 2)과 차트(그림 3)만 넣었고 나머지 그래프는 직접 그렸습니다. 원문은 arxiv.org/abs/2608.12345(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 결과와 검증 위치, 판본(v1-v2), 학회 확인, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 이 저장소 분석과의 관계, 코드·데이터 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 군집과 우연 수준, 추론·규모 검정, 압력 비대칭, 면 분리 층화, 가중 민감도 |
| `analysis/04_code_verification.md` | 논문 대 코드 일치와 차이 D1-D6, 입력 판정, 주장 검증 C1-C9 |
| `analysis/ib_recompute.py`, `ib_recompute_results.json` | 표 재계산과 통계 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/ib_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 약 15 MB 이하입니다(numpy, scipy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표이고 난수와 재표집은 쓰지 않습니다(구간은 t 분포와 Wilson 해석식).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 코드는 MIT(github.com/sidmanoharan/IntegrityBench)입니다. 벤치마크 데이터는 HF의 약관(평가 전용, 학습 금지, 평문 재배포 금지)에 따르므로 문항 본문을 옮기지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
