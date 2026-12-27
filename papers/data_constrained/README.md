# Scaling Data-Constrained Language Models (arXiv:2305.16264) 분석 노트

같은 데이터를 여러 에폭 반복해 학습할 때의 스케일링 법칙(Muennighoff 외, NeurIPS 2023 구두)을, 저자가 공개한 손실 표 182개로 반복 가치의 모수 R*_D, R*_N을 부트스트랩 구간과 함께 다시 적합하고, 식 유도와 본문 수치를 검산하고, 하위 과제 표(표 4-14)의 차이가 시드·표본 오차 위인지 다시 재고, 법칙의 최소 구현(`analysis/dc_law.py`)과 테스트를 만든 자료입니다. 학습, 모델 실행, 모델 다운로드는 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 방법(식 번호), 주장 C1-C9와 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 출처, 계보, 이후 문헌(초록 수준 표시), 자료 정보 |
| `analysis/03_analysis.md` | 식 유도 검산, R* 재적합과 부트스트랩, 4에폭·16에폭 검증, 하위 과제 표 재검정 |
| `analysis/04_code_verification.md` | 논문과 공개 저장소(datablations) 대조(D1-D8) |
| `analysis/dc_law.py`, `test_dc_law.py` | 식 13, 10, 14, 15, 3, 21 최소 구현(numpy)과 테스트 8개 |
| `analysis/*.py`, `*_results.json`, `runs_182.csv` | 재계산·그래프 스크립트와 결과. `runs_182.csv`는 저자 공개 노트북에서 추출한 182개 손실 표 |
| `report/figures/` | 우리가 그린 그래프 다섯 장 |

## 재실행

입력은 `data/`에 받습니다. 아래 명령은 이 폴더의 루트에서 실행합니다.

```bash
mkdir -p data paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2305.16264
curl -sL -o data/parametric_fit.ipynb https://raw.githubusercontent.com/huggingface/datablations/main/utils/parametric_fit.ipynb
for f in 1e19 1e20 6e20 1e21; do curl -sL -o data/chinchilla_${f}_c4.csv https://huggingface.co/datasets/datablations/scripts/raw/main/chinchilladata/chinchilla_${f}_c4.csv; done
pdftotext -layout paper/paper.pdf paper/paper.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/refit_dc.py            # numpy, scipy
python3 -I analysis/refit_dc_robust.py
python3 -I analysis/downstream_recompute.py
python3 -I analysis/derivation_check.py    # sympy
python3 -I analysis/make_figures.py        # matplotlib
python3 -m pytest analysis -q
```

## 출처와 라이선스

- 논문: arXiv 비독점 배포 라이선스 1.0(abs 페이지 확인). 그림은 넣지 않았습니다.
- 공식 저장소 `huggingface/datablations`는 Apache-2.0입니다. 손실 표(`runs_182.csv`)는 그 노트북에서 추출했고, 저장소는 클론하지 않았고 코드를 실행하지 않았습니다.
