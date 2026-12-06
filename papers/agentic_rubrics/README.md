# Agentic Rubrics (arXiv:2601.04171, ACL 2026) 분석 노트

*Agentic Rubrics as Contextual Verifiers for SWE Agents*(ACL Anthology 판, 26쪽)에 인쇄된 표를 전사해 산술 정합, 무작위-오라클 간격 위치, 문항 500의 표본 오차와 짝지은 McNemar 민감도, 비용, 절제를 다시 계산하고, 그림 3의 막대 높이를 픽셀에서 읽어 문턱별 혼동을 추정한 자료입니다. 저자가 코드, 루브릭, 롤아웃, 판정 결과를 공개하지 않아 문항별 짝지은 검정은 하지 못했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 `https://aclanthology.org/2026.acl-long.697/`(또는 arXiv:2601.04171)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 그림 3의 픽셀 읽기이고 스크립트는 numpy, scipy, PIL로 수 초 안에 돕니다. 그림 읽기에는 `pdftoppm`이 필요합니다.
- **문항별 결과가 공개되어 있지 않습니다.** 그래서 짝지은 검정과 부트스트랩은 하지 못했고 불일치 문항 수에 대한 민감도로 대신했습니다. 그림 3·6·7에서 읽은 값은 근사입니다.
- **재현하려면** Claude Sonnet-4.5와 GPT-5 API, SWE-Bench Verified 샌드박스가 필요합니다(과제당 약 $0.3, 비용 때문에 하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본, 문제, 방법, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 간격 위치, 표본 오차, 비용, 그림 3 읽기, 효용 분석, 절제, 검증기의 정체 |
| `analysis/04_claim_verification.md` | 주장 C1-C9 검증, 논문 내부 불일치, 인용 가이드 |
| `analysis/table_data.py` | 논문 표 전사 |
| `analysis/recount_tables.py`, `significance_check.py`, `fig3_extract.py`와 `*_results.json` | 재계산과 그림 3 읽기 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://aclanthology.org/2026.acl-long.697.pdf -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I fig3_extract.py && python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
