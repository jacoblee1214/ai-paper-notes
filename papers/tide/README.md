# TIDE (arXiv:2602.02196, EMNLP 2026) 분석 노트

*TIDE: Trajectory-based Diagnostic Evaluation of Test-Time Improvement in LLM Agents*(ACL Anthology 판, 25쪽)의 표 1, 2, 4, 5, 7, 8을 전사해 AUV 식 검산, SR과의 관계, 표본 오차, 표 4 전수 점검, LR·MI 타당성 점검을 다시 계산하고, 그림 2·8의 곡선은 PDF 벡터 좌표에서 읽어 AUV와 SR을 재계산했습니다. 공식 코드(`yayayacc/TIDE`)는 정적으로 읽어 논문과 대조했습니다. 공식 저장소에는 궤적·결과 파일이 없고 모델 호출, 실행, 설치는 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 `https://aclanthology.org/2026.emnlp-main.639/`(또는 arXiv:2602.02196)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 PDF 벡터 곡선이고 스크립트는 표준 라이브러리(그림 읽기만 pymupdf)와 matplotlib으로 수 초 안에 돕니다.
- **궤적별 값이 공개되어 있지 않습니다.** 짝지은 검정과 부트스트랩은 하지 못했고 독립 표본 하한 오차와 곡선 KS로 대신했습니다.
- **재현하려면** 저자의 궤적 파일 또는 GPU와 공식 코드 실행이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 차이, 문제, 지표 정의, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | AUV 검산, 표본 오차, 표 4, LR·MI 타당성, 방법 비교의 공정성 |
| `analysis/04_code_verification.md` | 공식 코드 대조 D1-D10 |
| `analysis/table_data.py`, `recompute_tide.py`, `lr_variants.py`, `extract_fig2.py`, `extract_fig8.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute_tide.py && python3 -I lr_variants.py
# extract_fig*.py 는 원문 PDF(`../paper/paper.pdf`)와 pymupdf가 필요하다
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
