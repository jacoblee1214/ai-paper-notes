# The FineWeb Datasets (arXiv:2406.17557, NeurIPS 2024 D&B 스포트라이트) 분석 노트

*The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* (arXiv v2, 2024-10-31)를 저자 공개 평가 결과 재계산, PDF 벡터 그림 판독, 공식 분류기 혼동행렬 재계산, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(그래프는 모두 우리가 그렸습니다). 모델 학습·추론, 데이터셋 다운로드는 하지 않았습니다.

## 결과 요약

- 공개 평가 CSV의 350B 토큰 최종 집계: FineWeb 49.00, RefinedWeb 48.61, C4 48.40(문항 표본 SE 0.52, 차이 SE 0.74). FineWeb − RefinedWeb +0.39, − C4 +0.60은 표본 오차 안이고 Holm 후 유의한 쌍은 The Pile 대비뿐입니다.
- 같은 RefinedWeb 실행이 그림 3에서 48.45, 그림 10에서 49.58로 집계 척도가 둘입니다(그림 10·16은 CSV보다 0.9–1.0 높음).
- 덤프별 MinHash +1.5점은 분명하고 C4 필터(+0.5)·맞춤 필터(+0.3)는 잡음 폭입니다. 전역 MinHash는 기본 필터 대비 +0.1. 필터 후보 16개 점수의 SD 0.24는 체크포인트 흔들림 0.23과 같습니다.
- FineWeb-Edu 분류기의 "F1 82%"는 두 클래스 F1 평균(0.827)이고 양성 F1은 0.68(정밀도 0.76, 재현율 0.62)입니다.
- MMLU +4.7(z 6.7), ARC +11.3(z 7.2)는 표본 오차 위이지만 집계 이득의 전부이고 HellaSwag는 -3.2입니다.
- 공식 코드는 본문과 순서(필터 뒤 MinHash), 맞춤 필터 수(네 번째 검사), MinHash 전 정규화가 다릅니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 파이프라인, 실험 설계, 주장 P1–P15, 한계 |
| `analysis/02_prior_work.md` | 구성 요소의 출처, 가까운 대안, 이후 문헌(초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 검증 V1–V16: 크기 산술, MinHash 식, CSV 재계산, 그림 판독, 단계별 검정, FineWeb-Edu |
| `analysis/04_code_verification.md` | 논문 ↔ datatrove 대조 D1–D9, 논문 내부 소견 E1–E8, 이후 문헌 C1–C3, 학회 확인 |
| `analysis/run_checks.py`, `results.json` | 모든 재계산과 결과 |
| `analysis/extract_fig_curves.py`, `fig_curves.json` | PDF 벡터 그림에서 곡선·막대를 읽는 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 그래프 세 장 |

## 재실행

원문 PDF와 공개 평가 결과는 이 폴더에 없으므로 아래처럼 받습니다. 스크립트는 `data/`와 `paper/`를 이 폴더 루트 기준으로 찾습니다.

```bash
pip install numpy pandas scipy matplotlib pymupdf     # CPU, 수 초
mkdir -p data paper
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2406.17557v2
curl -L -o data/eval_results.csv https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/eval_results.csv
curl -L -o data/lighteval_tasks.py https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/lighteval_tasks.py
cd analysis
python3 extract_fig_curves.py ../paper/paper.pdf fig_curves.json
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv 라이선스 페이지 확인). 데이터셋은 ODC-By 1.0, 분류기는 Apache-2.0. 원문 PDF에 저작권 표시는 찾지 못했습니다.
- 공식 코드 `github.com/huggingface/datatrove`(Apache-2.0)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.
- 공개 평가 결과(`eval_results.csv`)와 평가 설정(`lighteval_tasks.py`)은 위 주소에서 받으며 이 폴더에 넣지 않았습니다.
