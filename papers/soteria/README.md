# Soteria (arXiv:2611.17880, NeurIPS 2026 구두) 분석 노트

*Soteria*(arXiv v1)는 도구 호출 에이전트의 계획을 호출 전에 Dafny로 검증하고 호출마다 궤적 명세를 검사하는 감시기로 위반을 막으며 막힌 뒤에는 검증된 계획으로 회복을 안내하는 틀입니다. 공식 코드와 과제별 결과가 공개되어 있지 않아 논문에 인쇄된 표를 전사해 산술 정합, 성공률 비교(Wilson, Fisher, McNemar의 가능한 범위, Welch, Holm), 효용·게이팅 분해, 절제, 비용을 다시 계산했고 형식 보증의 전제를 정리했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2611.17880에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **공식 코드(논문의 저장소 주소는 404)와 과제별 결과가 공개되어 있지 않습니다.** 그래서 짝지은 검정과 코드 대조는 하지 못했습니다.
- **재현하려면** 공식 코드 설치, Dafny, 4개 모델 호출이 필요합니다(비용과 설치 때문에 하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 결과, 한계, 주장 C1-C12 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 형식 보증의 구조, 성공률 통계, 효용·게이팅 분해, 절제, 회복 경로, 비용 |
| `analysis/04_claim_verification.md` | 주장 검증, 논문 내부 불일치, 코드 공개 시 대조할 질문 |
| `analysis/table_data.py`, `recount_tables.py`, `significance_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2611.17880v1 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
