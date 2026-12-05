# Agentless: Demystifying LLM-based Software Engineering Agents (arXiv:2407.01489, FSE 2025) 분석 노트

*Agentless*(arXiv v2)의 표 1–6을 정수·순위 정합과 표본 오차로 점검하고, 저자가 공개한 문항 분류 CSV로 SWE-bench Lite-S(249문항)를 재현하고, SWE-bench 실험 저장소의 공개 해결 목록으로 같은 300문항 짝지은 비교를 하고, 공식 코드 태그 v1.5.0을 정적으로 읽어 논문과 대조한 자료입니다. 논문은 CC BY 4.0이지만 그래프는 모두 우리가 다시 그렸고 논문 그림과 원문 PDF는 넣지 않았습니다(arXiv:2407.01489에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, Docker, 설치는 하지 않았습니다.** 입력은 공개 해결 목록(약 3 MB)과 저자의 분류 CSV이고 스크립트는 numpy, scipy로 수 초 안에 돕니다. 공식 코드는 논문 시점 태그 v1.5.0을 정적으로 읽었습니다.
- **논문의 절제 표(2–4)는 재현할 수 없습니다.** 문항별 결과가 릴리스 zip(Lite 724 MB, Verified 1.2 GB)에만 있어 받지 않았습니다.
- **데이터와 코드는 이 폴더에 넣지 않았습니다.** 아래 절차로 받아야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 3단계 방법, 평가 설정, 결과, 주장 목록, v1 대 v2 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 이후 제출, 자료 표 |
| `analysis/03_analysis.md` | 표 정수 정합, Lite-S 재현, 짝지은 비교, 절제의 표본 오차, 비용, Verified |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이(D1–D14) |
| `analysis/recompute.py`, `recompute_results.json` | 표 정합, 짝지은 비교, Lite-S, 절제 민감도, 비용, Verified |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
mkdir -p data/lite data/verified
git clone https://github.com/OpenAutoCoder/Agentless.git repo && (cd repo && git checkout v1.5.0)   # 읽기만, 2.5 MB
cp repo/classification/swebench_lite_classifications.csv data/
# 공개 해결 목록: https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/<lite|verified>/<제출>/results/results.json
#   -> data/<lite|verified>/<제출>/results.json
#   제출 폴더 이름은 analysis/recompute.py의 T5 표, VER 표, LATER 사전에 있습니다
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

스크립트는 `analysis/`의 상위 폴더에 `data/`가 있다고 가정합니다. 코드 확인은 태그 v1.5.0(커밋 b150f28)을 읽었습니다.

## 출처와 라이선스

- 논문은 CC BY 4.0이며 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 공식 코드(MIT)와 SWE-bench/experiments(라이선스 표기 없음)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
