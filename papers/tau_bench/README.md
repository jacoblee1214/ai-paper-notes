# τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains (arXiv:2406.12045, ICLR 2025 포스터) 분석 노트

*τ-bench* (arXiv v1, 2024-06-17)의 pass^k 추정량을 정확식으로 검산하고, 저자가 공개한 궤적 4개로 pass^k·분산·채점·모델 비교를 다시 계산한 자료입니다. 논문은 CC BY 4.0이지만 그래프는 모두 우리가 다시 그렸고 논문 그림과 원문 PDF는 넣지 않았습니다(arXiv:2406.12045에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 패키지 설치는 하지 않았습니다.** 입력은 저자 저장소의 `historical_trajectories/` 4개 파일(52.4 MB)과 τ²-bench의 과제 JSON 두 개이고, 스크립트는 numpy, scipy, PyMuPDF로 수 초 안에 돕니다.
- **논문 표 2는 재현할 수 없습니다.** 공개 궤적에 논문의 12개 모델이 없고 사용자 시뮬레이터 설정이 기록돼 있지 않습니다.
- **데이터와 코드는 이 폴더에 넣지 않았습니다.** 아래 재실행 절차로 받아야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | pass^k 정확식, 공개 궤적 재계산, 분산, pass^8 구간, 채점 감사, 모델 비교, 시뮬레이터, 과제 정정 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이(D1–D10)와 주장 검증(C1–C9) |
| `analysis/passk.py`, `passk_results.json` | 불편성과 분산 닫힌 식의 정확 검산(표준 라이브러리) |
| `analysis/recompute.py`, `recompute_results.json` | 공개 궤적 재계산, 부트스트랩, 경험적 베이즈, 표 2 표본 오차, 모델 비교 |
| `analysis/audit.py`, `audit_results.json` | 종료 방식, 무동작 기준선, 시뮬레이터 갈라짐, 과제 정정 대조 |
| `analysis/extract_fig4.py`, `fig4_results.json` | 논문 그림 4의 곡선을 PDF 벡터에서 읽음 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
mkdir -p data/tau2 paper
git clone --depth 1 https://github.com/sierra-research/tau-bench repo               # 커밋 59a200c 기준, 읽기만
cp repo/historical_trajectories/*.json data/                                          # 4개, 합계 52.4 MB
for d in retail airline; do curl -sL https://raw.githubusercontent.com/sierra-research/tau2-bench/main/data/tau2/domains/$d/tasks.json -o data/tau2/${d}_tasks.json; done
curl -sL https://arxiv.org/pdf/2406.12045 -o paper/paper.pdf                          # extract_fig4.py가 읽음
cd analysis
python3 -I passk.py          # passk_results.json
python3 -I extract_fig4.py   # fig4_results.json (PyMuPDF)
python3 -I recompute.py      # recompute_results.json (numpy, scipy)
python3 -I audit.py          # audit_results.json
python3 -I plot_figures.py   # matplotlib
```

`recompute.py`는 `fig4_results.json`을, `plot_figures.py`는 세 결과 JSON을 읽습니다. 모든 스크립트는 `analysis/`의 상위 폴더에 `data/`, `paper/`가 있다고 가정합니다. τ²-bench 과제 파일은 저장소의 `main` 브랜치 기준이라 이후 갱신되면 `audit.py`의 τ² 수치가 달라질 수 있습니다(이 분석은 2026-12-05 기준).

## 출처와 라이선스

- 논문은 CC BY 4.0이며 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드 `github.com/sierra-research/tau-bench`(MIT, 커밋 59a200c)와 τ²-bench(MIT)의 과제 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
