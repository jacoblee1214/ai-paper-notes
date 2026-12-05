# AgentAbstain (arXiv:2607.10059, NeurIPS 2026 E&D 구두) 분석 노트

*AgentAbstain*(arXiv v2, 65쪽)의 공개 과제 데이터(`tasks.jsonl`)를 다시 세고, 모델별 결과가 공개되어 있지 않아 논문에 인쇄된 표를 전사해 산술 정합, 행동-기권 운영점(d′, c), 모델 간 비교(Holm), 판정자 일치도, 범주 난이도를 다시 계산한 자료입니다. 공식 코드는 정적으로만 읽었습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2607.10059에서, 코드는 github.com/AntiQuality/agentabstain, 데이터는 huggingface.co/datasets/antiquality/agentabstain에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 공개 `tasks.jsonl`(1.2 MB)과 논문 표의 전사값(`analysis/table_data.py`)이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **모델별 응답·궤적·판정 결과가 공개되어 있지 않습니다.** 그래서 문항 단위 쌍체 검정과 부트스트랩은 하지 못했고 표 15의 구간에서 근사했습니다.
- **재현하려면** 하네스 4종 설치와 17개 모델 호출이 필요합니다(비용과 설치 때문에 하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 채점, 결과, 판본, 주장 C1-C12 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 공개 데이터 재집계, 표 산술, 지표, 독립성 주장, 모델 비교 통계, 범주 난이도, 판정자, 2×2 분해, 도구 고장 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D11, 외부 이슈, 주장 검증, 논문 내부 불일치 |
| `analysis/table_data.py` | 논문 표 전사 |
| `analysis/recount_tasks.py`, `recount_tables.py`, `significance_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper data
curl -sL https://arxiv.org/pdf/2607.10059v2 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
curl -sL https://huggingface.co/datasets/antiquality/agentabstain/resolve/main/tasks.jsonl -o data/tasks.jsonl
cd analysis
python3 -I recount_tasks.py && python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 코드는 MIT, 데이터는 CC BY 4.0입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
