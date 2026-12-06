# Last Step Matters (arXiv:2608.29685, EMNLP 2026) 분석 노트

*Last Step Matters: Early Uncertainty Cannot Predict Failure in Long-Horizon Agents*(Anthology 판, 2026.emnlp-main.475)의 표를 옮겨 적어 검산하고, 그림 1·5·6·8의 곡선과 마커를 PDF 벡터 좌표에서 읽어 표 12와 대조한 뒤, 표본 수·신뢰 구간·단순 기준선을 계산한 자료입니다. 공식 코드와 궤적·확신 결과 파일은 찾지 못했습니다. 논문은 arXiv 비독점 배포 라이선스(CC 아님)이고 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2608.29685 또는 aclanthology.org/2026.emnlp-main.475에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 표 3과 12, 그림 곡선(원문 PDF에서 읽음)이고 수 초(최대 RSS 약 130 MB) 안에 돕니다.
- **궤적 단위 재계산은 못 했습니다.** 공개 결과 파일이 없어 칸별 표본 수는 가정(과제 수 x 8롤아웃)입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 설정, 결과, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 인쇄값 정합, 구간, 기준선, 진행 정의, 질문 방식, 경로 전환, 하네스, 거짓 확신 근사 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/extract_curves.py`, `extract_fig8.py`, `extract_fig6.py` | PDF 벡터 좌표에서 그림 값을 읽는 스크립트 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 원문(커밋하지 않음)을 paper/paper.pdf 로 받는다
mkdir -p paper && curl -L https://aclanthology.org/2026.emnlp-main.475.pdf -o paper/paper.pdf
# 계산(수 초): numpy, scipy, pymupdf 필요. .scratch/ 에 그림 읽기 중간 파일을 씁니다.
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
(cd analysis && python3 -I plot_figures.py)          # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv 비독점 배포 라이선스(Anthology 판은 CC BY 4.0이나 PDF에 ACL 저작권 고지)이며 이 폴더에는 우리가 그린 그래프만 넣었습니다.
