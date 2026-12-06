# Beyond Final Code: A Process-Oriented Error Analysis of Software Development Agents (arXiv:2503.12374, ICSE 2026) 분석 노트

*Beyond Final Code*(arXiv v4)의 표 2–11을 산술과 표본 오차로 점검하고, SWE-bench 실험 저장소의 공개 해결 목록과 궤적 4개(1,999개)로 RQ1을 근사 재구성해 궤적 길이와 과제 군집을 통제한 분석을 덧붙인 자료입니다. 논문은 CC BY 4.0이지만 그래프는 모두 우리가 다시 그렸고 논문 그림과 원문 PDF는 넣지 않았습니다(arXiv:2503.12374에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 인쇄된 표 수치와 공개 해결 목록·궤적이며 스크립트는 numpy, scipy, statsmodels로 수 초 안에 돕니다.
- **저자 데이터(figshare 비공개 링크)는 받지 못했습니다.** 그래서 표 5–7의 유형 분포, 재발 비율, 실패율은 인쇄된 표로만 점검했고, 궤적 재구성은 저자 파서가 아닌 근사 파서입니다.
- **궤적 데이터는 이 폴더에 넣지 않았습니다.** 아래 절차로 받아야 합니다(4개 합 약 167 MB).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 데이터·방법, RQ별 결과, 주장 목록, v1~v4 차이 |
| `analysis/02_prior_work.md` | 계보, 이 저장소 관련 분석, 분류 체계 대응표, 자료 표 |
| `analysis/03_analysis.md` | 표 산술 정합, 표 3·4·6·7·8 통계, 그림 2 구간 크기, 궤적 재구성과 길이 통제 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C10 |
| `analysis/recompute_tables.py`, `recompute_tables_results.json` | 인쇄된 표 재계산 |
| `analysis/recompute_trajs.py`, `recompute_trajs_results.json` | 공개 궤적 4개 재구성 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute_tables.py        # 표 재계산 (numpy, scipy), 입력 없음
# 궤적 재구성: 공개 해결 목록과 궤적을 받아 ../data/ 아래에 둔다
#   gh api repos/SWE-bench/experiments/contents/evaluation/verified/<제출>/results/results.json --jq .content | base64 -d > ../data/results/<제출>.json
#   https://swe-bench-submissions.s3.amazonaws.com/verified/<제출>/trajs/<과제>.json  (목록: ?list-type=2&prefix=verified/<제출>/trajs/)
python3 -I recompute_trajs.py ../data/trajs ../data/results   # statsmodels, scipy
python3 -I plot_figures.py                                      # matplotlib
```

제출 폴더: `20241029_OpenHands-CodeAct-2.1-sonnet-20241022`, `20241125_enginelabs`, `20241125_marscode-agent-dev`, `20250118_codeshellagent_gemini_2.0_flash_experimental`. 데이터는 `../data/trajs/<제출>/<과제>.json`, `../data/results/<제출>.json`에 둡니다.

## 출처와 라이선스

- 논문은 CC BY 4.0이며 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- SWE-bench/experiments(라이선스 표기 없음)와 S3 궤적의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
