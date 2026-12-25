# Molmo and PixMo (arXiv:2409.17146, CVPR 2025) 분석 노트

*Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models* (arXiv v2, 2024-12-05)를 표 재계산, 사람 선호 Elo의 해석적 불확실성, 논문 PDF 그림 9의 점 읽기, 공개 PixMo 주석(PixMo-Count, PixMo-Points-Eval) 점검, 학습 혼합 산술, 공식 코드(allenai/molmo) 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다 (arXiv:2409.17146에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **학습, 추론, 대규모 벤치마크 평가의 재현은 하지 않았습니다.** GPU 규모이고 가중치(7B-D 약 32 GB)가 필요합니다.
- **표 재계산, 표준오차 산술, PDF에서의 점 읽기, 공개 주석 점검은 CPU에서 수 초입니다.**
- 공식 코드는 정적으로만 읽었고 실행하지 않았으며 이 저장소에는 코드를 넣지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 네 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험, 판본 차이(v1, v2, CVF) |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 사람 선호 Elo, 표 1·5, 소거 잡음, 그림 9, PixMo 점검, 데이터 산술, 주장 판정 C1–C12 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 (차이 D1–D16) |
| `analysis/tables.py` | 논문 표 값(옮긴 것) |
| `analysis/elo_stats.py`, `elo_results.json` | Elo 규모 산술, 표준오차, 표 5·그림 8 구간, Arena 대조 |
| `analysis/bench_stats.py`, `bench_results.json` | 표 1 열별 검정, 표 4·11·12, 11-avg 잡음 |
| `analysis/fig9_extract.py`, `fig9_points.json` | 논문 PDF 그림 9의 점 22개 읽기와 상관 재계산 |
| `analysis/data_arith.py`, `data_results.json` | 표 7·8, 데이터 수량, 공개 PixMo-Count·Points-Eval 점검 |
| `analysis/mixture_check.py`, `mixture_results.json` | 공식 학습 스크립트의 혼합 규칙으로 표 7 표집률 재계산 |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 네 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pyarrow pandas
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2409.17146v2        # fig9_extract.py가 읽음
mkdir -p data   # data_arith.py의 공개 주석 점검(선택): analysis/data_arith.py 머리말의 curl 명령으로 4개 파일(약 8 MB)
python3 analysis/elo_stats.py
python3 analysis/bench_stats.py
python3 analysis/fig9_extract.py
python3 analysis/data_arith.py
python3 analysis/mixture_check.py
python3 analysis/plot_figures.py
```

`bench_stats.py`의 벤치마크 문항 수(AI2D, ChartQA, VQA v2, DocVQA, InfoQA, TextVQA, RealWorldQA, MMMU, MathVista, CountBenchQA)는 일반적으로 알려진 크기를 가정한 값이고 이번에 확인하지 않았습니다(PixMo-Count 540은 공개 데이터에서, 포인팅 평가 493은 논문에서). 소거 표의 검증 세트 크기도 가정입니다. 표 5의 쌍당 평가 수도 논문에 없어 500, 1000을 가정했습니다. 표의 수치는 논문 v2에서 옮겼습니다.

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스(arxiv.org/licenses/nonexclusive-distrib/1.0)로 올라 있어 논문 그림을 싣지 않았습니다.
- 분석에 쓴 공개 주석은 Allen Institute for AI의 PixMo-Count와 PixMo-Points-Eval(ODC-BY 라이선스, huggingface.co/datasets/allenai/pixmo-count, pixmo-points-eval)입니다. 이 저장소에는 주석 파일을 넣지 않았고 집계 결과만 있습니다.
- 공식 코드 `allenai/molmo`는 Apache-2.0이고 이 저장소에는 코드를 넣지 않았습니다(`mixture_check.py`는 혼합 규칙을 식으로 다시 쓴 것).
- 이 노트의 문서와 스크립트는 직접 작성한 것입니다.
