# τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment (arXiv:2506.07982, ICML 2026 spotlight) 분석 노트

*τ²-Bench* (arXiv v1, 2025-06-09)의 이중 제어 결과를 저자가 공개한 결과 파일 25개로 다시 계산한 자료입니다. 논문 그림 3·4의 재현, no-user 대 with-user 대조, 평가 표본의 구성, 채점 감사, 시뮬레이터 오류율의 통계, 과제 정정의 영향을 담았습니다. 논문은 CC BY 4.0이지만 그래프는 모두 우리가 다시 그렸고 논문 그림과 원문 PDF는 넣지 않았습니다(arXiv:2506.07982에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 패키지 설치는 하지 않았습니다.** 입력은 저자 저장소의 `data/tau2/results/final/*.json`(각 50 MB 이하 25개, 합계 553 MB)과 현재 과제 JSON 세 개이고, 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **51 MB인 `gpt-4.1-mini` telecom 결과 파일 하나는 받지 않아 논문 그림 3의 그 칸은 확인하지 못했습니다.**
- **데이터와 코드는 이 폴더에 넣지 않았습니다.** 아래 재실행 절차로 받아야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 그림 3·4 재현, 과제 구성, no-user 대 with-user, 실패의 모양, 채점 감사, 모델·페르소나 비교, 시뮬레이터, 과제 정정 |
| `analysis/04_code_verification.md` | 논문 대 코드·데이터 차이(D1–D11)와 주장 검증(C1–C13) |
| `analysis/extract.py`, `common.py` | 결과 파일 하나를 시행별 요약으로 줄이는 스크립트, 공통 함수(pass^k, 짝지은 부트스트랩, Holm, Wilson) |
| `analysis/recompute.py`, `recompute_results.json` | 그림 3·4·5 재계산, 표 3·4, 모드·모델·정책 비교, 페르소나 |
| `analysis/audit.py`, `audit_results.json` | 무동작·상수 정책 기준선, 이관 행동, 정답 밖 쓰기, 시뮬레이터 통계, 과제 정정 대조 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 여섯 장 |

## 재실행

```bash
mkdir -p data/results data/tasks_current .scratch/compact
R=https://raw.githubusercontent.com/sierra-research/tau2-bench/main
# 결과 파일 25개(각 50 MB 이하, 합계 553 MB). 목록은 `gh api 'repos/sierra-research/tau2-bench/git/trees/main?recursive=1'`에서
# data/tau2/results/final/*.json 중 크기가 50 MB 이하인 것을 고른다. 아래는 형식 예시다.
curl -sfL $R/data/tau2/results/final/gpt-4.1-2025-04-14_telecom_default_gpt-4.1-2025-04-14_4trials.json -o data/results/gpt-4.1-2025-04-14_telecom_default_gpt-4.1-2025-04-14_4trials.json
for d in airline retail telecom; do curl -sfL $R/data/tau2/domains/$d/tasks.json -o data/tasks_current/${d}_tasks.json; done
cd analysis
for f in ../data/results/*.json; do python3 -I extract.py $f ../.scratch/compact/$(basename $f); done   # 파일 하나당 프로세스 하나
python3 -I recompute.py      # recompute_results.json
python3 -I audit.py          # audit_results.json
python3 -I plot_figures.py   # matplotlib
```

`recompute.py`와 `audit.py`는 `data/tasks_current/`와 `.scratch/compact/`를 상위 폴더에서 읽습니다. 논문의 그림 3·4 값은 `recompute.py` 안에 PDF를 보고 옮겨 적은 상수입니다. 저장소의 `main` 브랜치가 이후 갱신되면(현재 과제 수치, v2.0.0 이후 채점 변경) `audit.py`의 현재 과제 대조는 달라질 수 있습니다(이 분석은 2026-12-05, 커밋 eb922f2 기준).

## 출처와 라이선스

- 논문은 CC BY 4.0이며 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드 `github.com/sierra-research/tau2-bench`(MIT, 커밋 eb922f2)와 결과 파일, 과제 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
