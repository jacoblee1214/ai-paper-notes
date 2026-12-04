# Scaling Laws for Neural Language Models (arXiv:2001.08361) 분석 노트

Kaplan 외(2020)의 스케일링 법칙 논문을 구현 모드로 분석한 노트입니다. 논문에 코드와 원자료가 없어서 **논문 PDF 그림의 벡터 도형에서 점 8,800여 행을 읽고**(`analysis/extract_figure_points.py`) 논문의 식을 부트스트랩 구간과 함께 다시 맞추고, 식 유도(부록 B 포함)와 본문 수치를 검산하고, 법칙의 최소 구현(`analysis/minimal_impl.py`)과 테스트 17개를 만들었습니다. 신경망 학습, 모델 추론, API 호출은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). `analysis/kaplan_points.csv`는 논문 그림에서 읽어 옮긴 수치이고 출처는 논문 그림 1, 4, 9, 10, 13, 14입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 방법(식 번호), 법칙 목록, 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 이전·이후 문헌(초록 수준 표시), 식 형태 비교 |
| `analysis/03_analysis.md` | 점 읽기 보정, N·FLOPs·임베딩 정의 검산, 법칙 재적합, 부록 B 유도, 상수 일관성, 테스트 |
| `analysis/04_claim_verification.md` | 이후 문헌이 확인·수정·반박한 주장 C1-C10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 식과 적합의 최소 구현(numpy, scipy)과 테스트 17개 |
| `analysis/extract_figure_points.py` | PDF 벡터 도형에서 그림 점을 읽는다(PyMuPDF) |
| `analysis/derivation_check.py` | 식 유도 검산(torch 순전파, sympy) |
| `analysis/make_figures.py`, `report/figures/own_*.png` | 우리가 그린 그래프 |
| `analysis/kaplan_points.csv`, `*_results.json` | 읽은 점과 결과 |

## 재실행

이 폴더의 루트에서 실행합니다. 논문 PDF는 직접 받습니다.

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2001.08361
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/extract_figure_points.py paper/paper.pdf analysis/kaplan_points.csv   # pymupdf, matplotlib
python3 analysis/minimal_impl.py        # numpy, scipy. 약 60초
python3 analysis/derivation_check.py    # torch(순전파만), sympy
python3 analysis/make_figures.py        # matplotlib
python3 -m pytest analysis -q           # 17개
```

## 출처와 라이선스

- 논문: arXiv 비독점 배포 라이선스 1.0(abs 페이지 확인). 그림은 넣지 않았습니다.
- 논문은 코드와 원자료를 공개하지 않았습니다.
