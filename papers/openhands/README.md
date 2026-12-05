# OpenHands: An Open Platform for AI Software Developers as Generalist Agents (arXiv:2407.16741, ICLR 2025 포스터) 분석 노트

*OpenHands*(arXiv v3)의 표 3–7을 정수 정합과 표본 오차로 점검하고, SWE-bench 실험 저장소의 공개 Lite 제출로 같은 300문항 짝지은 비교를 하고, OpenHands v1.8 제출의 공개 궤적 300개로 종료 방식·반복 상한·비용·자기 보고를 센 자료입니다. 논문은 CC BY 4.0이지만 그래프는 모두 우리가 다시 그렸고 논문 그림과 원문 PDF는 넣지 않았습니다(arXiv:2407.16741에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, Docker, 설치는 하지 않았습니다.** 입력은 공개 결과 목록(0.2 MB)과 공개 궤적·채점 보고(73 MB)이고 스크립트는 numpy, scipy로 수 초 안에 돕니다. 공식 코드는 논문 시점 태그 0.8.1을 정적으로 읽었습니다.
- **SWE-bench 외 14개 벤치마크는 재현할 수 없습니다.** 문항별 결과가 공개돼 있지 않습니다.
- **데이터와 코드는 이 폴더에 넣지 않았습니다.** 아래 절차로 받아야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 플랫폼 구조, 평가 설정, 표 요약, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 이후 변화, 자료 표 |
| `analysis/03_analysis.md` | 표 정수 정합, Lite 짝지은 비교, 범용 에이전트 주장, 비용, 하네스 효과, 자기 보고 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이(D1–D13)와 주장 검증(C1–C8) |
| `analysis/recompute.py`, `recompute_results.json` | 표 정수 정합, 기준선 비교, 짝지은 비교, 비용 산술 |
| `analysis/traj_stats.py`, `traj_results.json` | 궤적 300개의 종료 방식, 호출 수, 비용, 패치 구성, 자기 보고 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
mkdir -p data/lite data/oh18/trajs data/oh18/logs
# Lite 결과 목록 10개 -> data/lite/<제출>/results.json
#   https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/lite/<제출>/results/results.json
#   제출: 20240725_opendevin_codeact_v1.8_claude35sonnet 20240402_sweagent_gpt4 20240620_sweagent_claude3.5sonnet
#         20240623_moatless_claude35sonnet 20240630_agentless_gpt4o 20240530_autocoderover-v20240408 20240523_aider
#         20240728_sweagent_gpt4o 20241025_OpenHands-CodeAct-2.1-sonnet-20241022 20240617_moatless_gpt4o
# 궤적과 채점 보고(S3 공개 버킷, 합계 약 74 MB)
#   https://swe-bench-submissions.s3.amazonaws.com/lite/20240725_opendevin_codeact_v1.8_claude35sonnet/trajs/<id>.traj
#   https://swe-bench-submissions.s3.amazonaws.com/lite/20240725_opendevin_codeact_v1.8_claude35sonnet/logs/<id>/report.json
cd analysis
python3 -I traj_stats.py     # traj_results.json
python3 -I recompute.py      # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py   # matplotlib
```

스크립트는 `analysis/`의 상위 폴더에 `data/`가 있다고 가정합니다. 코드 확인은 `git clone --depth 1 --branch 0.8.1 --filter=blob:none --sparse https://github.com/OpenHands/OpenHands.git`로 받은 태그 0.8.1(커밋 fb9ad04)을 읽었습니다.

## 출처와 라이선스

- 논문은 CC BY 4.0이며 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드(MIT)와 SWE-bench/experiments(라이선스 표기 없음)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
