# Precise Debugging Benchmark (arXiv:2604.17338, NeurIPS 2026 E&D 포스터) 분석 노트

*Precise Debugging Benchmark: Is Your Model Debugging or Regenerating?*를 저자가 공개한 문항별 점수 파일(모델 13개, 5,751문항과 484문항)로 다시 계산하고, 군집 부트스트랩과 Holm으로 모델 간 차이를 검정하고, 공식 코드를 정적으로 읽어 논문과 대조한 자료입니다. 논문 원문 PDF, 공식 코드, 점수 파일, 논문 그림은 넣지 않았습니다. 그림은 모두 우리가 그렸습니다.

## 재현 가능성

- 모델은 호출하지 않았고 단위 테스트도 다시 돌리지 않았습니다. 계산은 저자가 공개한 점수 파일(HF `Precise-Debugging-Benchmarking/PDB-Results`, MIT)에만 의존합니다.
- 아래 명령으로 점수 파일 `*/eval_results/*_scores.json`(합 약 217 MB)과 `task_ids/*.json`을 `data/results/` 아래 같은 경로로, 데이터셋 `PDB-Single-Full`, `PDB-Wild`의 `data/test-00000-of-00001.parquet`를 `data/PDB-Single-Full/test.parquet`, `data/PDB-Wild/test.parquet`로 받으면 모든 표가 다시 만들어집니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 생성 파이프라인, 지표 식, 주장과 근거 위치 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 군집 부트스트랩, 순위 역전, 가족 비교, 민감도, 버그 수와 정밀도, 선택 편향, Kimi-K2.6, 토이 계산 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조(D1–D8) |
| `analysis/build_items.py` | 점수 파일을 문항 단위 표로 줄이고 정밀도를 블록 정보로 재구성 |
| `analysis/recompute_stats.py` | 군집 부트스트랩, 쌍 검정(Holm), 민감도, 선택 편향 |
| `analysis/stray_bracket_scan.py`, `cap_check.py`, `regression_check.py`, `wild_multiline_scan.py` | Kimi-K2.6 `]`, 신용 상한과 버그 수, 회귀형 수리, 다중 줄 신용 점검 |
| `analysis/toy_metric.py`, `test_toy_metric.py` | 지표 정의를 작은 예시로 직접 계산, pytest 9개 |
| `analysis/plot_figures.py`, `analysis/*_results.json` | 그래프와 결과 파일 |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2604.17338v5 && pdftotext -layout paper/paper.pdf paper/paper.txt
git clone --depth 1 https://github.com/Bill1235813/PDB.git repo
# data/ 아래에 위 표의 파일을 받은 뒤
OMP_NUM_THREADS=1 python3 -I analysis/build_items.py
OMP_NUM_THREADS=1 python3 -I analysis/recompute_stats.py
python3 -I analysis/stray_bracket_scan.py && python3 -I analysis/cap_check.py && python3 -I analysis/regression_check.py
python3 -I -m pytest -q analysis/test_toy_metric.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(abs 페이지 확인, 2026-12-04). 원문 PDF에 회사 저작권 고지는 없었습니다. 그림 2만 원문에서 잘라 실었고 나머지 그래프는 직접 그렸습니다.
- 공식 코드(Bill1235813/PDB, MIT)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다. 점수 파일과 데이터셋(MIT)도 넣지 않았습니다.
