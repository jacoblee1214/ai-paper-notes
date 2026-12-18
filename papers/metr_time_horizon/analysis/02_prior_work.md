# 02. 선행 연구, 계보, 자료

## 1. 계보: 이 논문은 무엇에서 왔고 무엇을 바꿨나

| 구성 요소 | 출처(논문 안의 인용) | 이 논문이 한 일 |
|---|---|---|
| "인간 시간 지평" 아이디어 | Ngo(2023, LessWrong "Clarifying and predicting AGI"), Carlsmith(2020), Cotra(2020) | 정의만 있던 개념을 170개 과제의 사람 baseline으로 처음 수치화 |
| IRT 2PL 로지스틱 | Baker(2001), de Ayala(2017), Martínez-Plumed 외(2019) | 과제 난이도 = log(사람 baseline 시간)으로 **고정**, 기울기는 **모델마다** (부록 C.4) |
| 과제 묶음 | RE-Bench(Wijk 외, arXiv:2411.15114), HCAST(Rein 외, 논문 인용 시 "Forthcoming 2025"), SWAA(신규 66개) | 짧은 구간(1–30초)을 SWAA로 채워 GPT-2·GPT-3까지 측정 |
| 최전선 능력 외삽 | Owen(2024), Pimpale 외(2025, arXiv:2502.15850), Epoch AI | 벤치마크 점수가 아니라 사람 시간 단위로 외삽 |
| SWE-bench Verified의 외부 점검 | Chowdhury 외(OpenAI 2024) | 시간 주석이 사람 baseline보다 짧다고 지적(표 8: 3.9분 대 32.9분) |
| 위험 평가용 능력 지표 | Phuong 외(2024, arXiv:2403.13793) | 논문 §1이 위험 평가에서 능력 척도가 필요한 근거로 인용. 시간 지평은 그 척도 후보 |

## 2. 가까운 대안과의 차이

| 방식 | 대표 | 시간 지평과의 차이 |
|---|---|---|
| 벤치마크별 점수 | SWE-bench, GAIA, AgentBench | 점수의 사람 능력 의미가 불명. 시간 지평은 난이도를 사람 시간으로 통일 |
| 모델 연합 IRT | Kipnis 외 metabench(2025) | 난이도를 모델 성과로 학습. 시간 지평은 사람 시간으로 고정(모델 독립, 해석 쉬움, 사람 시간 비용이 큼) |
| 사람 지평 직접 측정 | 이 논문 부록 C.1.4 | 같은 식으로 사람 성공률 곡선을 맞춰 1.5시간. 우리 재계산은 115분 또는 296분(`03` §6) |
| 과제당 정답 수정 시간 | SWE-Lancer(Miserendino 외, 2025) | 보상 금액이 단위. 시간 지평은 시간 단위 |

## 3. 자료와 코드 (GitHub, `gh api`로 2026-12-17 확인)

| 항목 | 값 |
|---|---|
| 저장소 | `METR/eval-analysis-public` (이 논문 README가 "Measuring AI Ability to Complete Long Tasks"를 인용) |
| 커밋 | `52cb829c7a2efb2d659285c4b1768d191d97f8d2` (2026-03-05), 24 커밋, 별 349, 포크 54, 열린 이슈 19 |
| 생성 / 마지막 push | 2025-01-11 / 2026-03-06 |
| 라이선스 | **저장소에 LICENSE 파일이 없고 GitHub 라이선스 필드가 비어 있습니다**(README는 "See LICENSE file"). 재배포 권한은 불명 |
| 크기 | 저장소 clone 42 MB, 자료 `reports/time-horizon-1-0/data/raw/runs.jsonl` 24.0 MB, `time-horizon-1-1`은 15.0 MB |
| 파이프라인 | DVC + `src/horizon/` (logistic.py, bootstrap.py, compute_task_weights.py, plot/). 우리는 설치·실행하지 않고 정적으로 읽었습니다 |
| 자료 필드 | `task_id`, `task_family`, `alias`(모델), `score_binarized`, `score_cont`, `human_minutes`, `human_source`(baseline 또는 estimate), `task_source`, `invsqrt_task_weight`, `scaffold` 등 |

**공개 자료가 논문 자료와 같지 않은 점** (`03` §1, `04`):
- `time-horizon-1-0`은 170과제 34개 모델(`human` 포함)을 담습니다. 논문 §2.3의 12개 최전선 모델에 2025년 이후 모델이 더해져 있고, 일부 모델(o3, o4-mini)의 RE-Bench 성공률이 논문 표 7과 다릅니다(`03` §2).
- HCAST 과제 가족 수가 자료에서는 38이고 논문은 46입니다. 연구자 추정 시간 과제는 자료에 19개(HCAST 16, RE-Bench 3)이고 논문은 "HCAST 21개"입니다.
- `time-horizon-1-1`은 갱신된 228과제(79 가족, 추정 시간 66개)이고 모델은 21개입니다. 이 갱신본으로 시간 지평을 다시 계산할 수 있습니다(`03` §8).
- 논문 과제의 대부분은 공개되지 않습니다(부록 B 각주 12: 일부만 요청 시 제공).

## 4. 이 저장소의 다른 분석과의 관계

README 인용 카드만 읽었습니다.

| 폴더 | 관계 |
|---|---|
| `agentic_eval_randomness/` | 같은 문제 의식: 에이전트 평가의 실행 간 분산. 시간 지평은 모델당 과제 8회 실행을 평균하지만 실행 분산을 지평의 구간에 부트스트랩으로 넣음(`03` §4) |
| `computer_use_precipice/` | 과제당 성공률의 통계적 불확실성. 이 논문의 모델 지평 구간(곱 배수로 0.5–2배)과 비교할 수 있음 |
| `swe_bench/`, `swebench_illusion/`, `swebench_solved_issues/` | 이 논문 §4.1과 부록 H.5가 SWE-bench Verified의 시간 주석을 쓰는데, 그 주석이 사람 baseline보다 짧다는 것은 이 저장소의 SWE-bench 분석과 이어짐 |
| `hal_leaderboard/` | 비용·정확도 파레토로 에이전트를 비교. 시간 지평은 비용 축이 없음(논문 부록 H.3은 성공률 대 추론 비용을 별도로 그림) |
| `agents_that_matter/`, `agentic_benchmark_checklist/` | 에이전트 평가 타당성 점검. 이 논문의 "자동 채점·정적 환경" 한계(부록 B.2)와 겹침 |
| `leaderboard_illusion/`, `leaderboard_hacking/` | 선택적 보고의 편의. 시간 지평은 모델당 한 번의 적합이지만 scaffold·프롬프트 선택의 자유도가 있음(`04` A4) |
| `construct_validity/`, `benchmark_health_index/` | 구성 타당도: "50% 시간 지평"이 어느 구성을 재는지 논의에 쓸 수 있음 |
| `signal_and_noise/` | 같은 묶음(11축)에서 분석 중이라 아직 README가 없음 |

