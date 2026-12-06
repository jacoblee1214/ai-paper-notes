# ExComm (arXiv:2605.22102, NeurIPS 2026 구두) 분석 노트

*ExComm*(arXiv v1, 17쪽)에 인쇄된 표를 전사해 산술 정합, 점수 입도, 문항 표본 오차 민감도, 계산량 회계, 구성 요소 절제의 증분을 다시 계산하고, 저자가 공개한 코드를 정적으로 읽어 논문과 대조한 자료입니다. 문항별 결과가 공개되어 있지 않아 짝지은 검정은 하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2605.22102에서, 코드는 github.com/woominsong/ExComm에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 코드 정적 읽기이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **문항별·궤적별 결과가 공개되어 있지 않습니다.** 그래서 짝지은 검정과 부트스트랩은 하지 못했고 문항별 짝 차이의 표준편차를 가정한 민감도로 대신했습니다.
- **재현하려면** Python 3.11, OpenAI 호환 엔드포인트와 모델 API, 웹 검색 키, 게이트된 GAIA 데이터가 필요합니다(비용과 설치 때문에 하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 결과, 한계, 주장 C1-C8 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 문제 주장, 표 산술, 점수 입도, 표본 오차 민감도, 계산량 회계, 다양성, 오류 회복률, 소프트 대 하드 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D14, 자기 탐지 검증, 주장 검증, 논문 내부 불일치 |
| `analysis/table_data.py` | 논문 표 전사 |
| `analysis/recount_tables.py`, `significance_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2605.22102 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 코드는 Apache-2.0입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
