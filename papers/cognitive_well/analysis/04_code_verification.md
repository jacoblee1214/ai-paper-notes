# 04. 논문 ↔ 코드 대조

대상: `princeton-pli/momus-imo-solver` 커밋 `83aab24`(2026-03-02, MIT), 논문 v2 알고리즘 1–4와 부록 C.1. 코드는 정적으로만 읽었고 실행, 설치, 모델 호출은 하지 않았습니다. 주 파일은 `imo_solver/agents/momus_core_agent.py`(2,108줄)와 설정 `config/momus_exp_gemini3_flash_depth3_config.yaml`, `momus_exp_gemini3_pro_depth3_config.yaml`, `momus_config.yaml`(2.5 Pro)입니다.

## 1. 일치하는 것

| # | 논문 | 코드 |
|---|---|---|
| M1 | Phase I 병렬 풀이자 K=4 | `num_parallel_solvers: 4`(3.x 설정, 로그 "Step 1 - Solver k/4") |
| M2 | 수락: 독립 3회 채점이 모두 7/7 | `success_threshold: 7`, `rule2_verification_count: 3`(코드 기본값은 2이지만 설정이 3), 로그 "Independent Grade 3/3" |
| M3 | 외곽 반복 3회(L=3) | `max_outer_loops: 3`(depth3 설정) |
| M4 | 후처리: 병렬 재작성 2회, τe=6 | `num_rewriters: 2`, `target_grade: 6`, `conjecture_proven_threshold: 6`, `post_enhancement_trigger_count: 3` |
| M5 | 상위 2개 풀이에서 추측 추출(알고리즘 1 17행) | `num_top_solutions: 2` |
| M6 | 온도: 2.5 Pro 풀이 0.6, 검증 0.1 / 3.x 전 역할 1.0 | 2.5 Pro 설정 0.6/0.1, 3.x 설정 모두 1.0 |
| M7 | 증명되지 않은 보조 재료는 처음부터 증명해야 함("Source Hygiene") | 프롬프트 `momus_prompts.yaml` 20행 |
| M8 | 예산 소진 시 "찾은 최선"을 반환 | 로그 "Returning original base pipeline solution" |
| M9 | C와 ¬C 모두 증명 시도, 하나만 통과하면 기억에 | `_resolve_conflicts`(양쪽 모두 통과하면 둘 다 폐기하는 규칙을 더함, D1) |

## 2. 차이 D1–D8

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| **D1** | 알고리즘 1·3: 추측 증명 임계 τ = 7(알고리즘 3의 `g ≥ τ ∧ g_neg < τ`). 부록 B.8은 "통과 기준 5/7이 파이프라인의 추측 검증 임계"라고 따로 씀 | `conjecture_grade_threshold: 5`. 양쪽 모두 5 이상이면 "환각"으로 둘 다 폐기, 한쪽만 5 이상이면 채택(`_resolve_conflicts`, 1320–1375행). 알고리즘 3의 "모호(Ambiguous)" 실패 기록 `C_fail`에 해당하는 장치는 없고 그냥 버림 | 논문 안에서 τ가 7과 5로 엇갈립니다. 코드가 B.8과 일치(5). 알고리즘 1의 τ=7은 코드에서 후처리 임계(6)나 수락 임계(7)로만 나타남. 추측 증명 통과 기준이 낮아 오수락 위험이 늘 수 있으나(5/7은 "중대한 결함이 없지는 않은" 점수), 영향은 실험으로만 확인 가능 |
| **D2** | 알고리즘 1 24–25행: Phase III는 풀이자 K−1개에 문맥을 주고 1개는 문맥 없이 총 K=4 | `num_final_parallel_solvers: 5`(depth3 설정). `_final_parallel_solve`가 이 수를 씀 | 최종 풀이 수가 4가 아니라 5(비용과 다양성이 약간 다름) |
| **D3** | 알고리즘 4: 어려운 문제는 두 파이프라인을 병렬로 돌리고 Judge 페르소나로 결합("Combined"). 그림 2, 1의 3.0 Pro 64.8, 2.5 Pro 55.2가 이 결과 | 결합 에이전트 없음. `run_momus_parallel_batch.py`의 병렬은 **문항 사이** 병렬(workers)이고 한 문제를 두 번 돌려 합치지 않음. 코드의 "pick_best"는 정제용 이전 풀이 선택(`_momus_pick_best_previous_solution`) | 논문의 결합 점수(그림 1, 2)는 공개 코드로 재현되지 않습니다. 공개 결과도 단일 실행입니다 |
| **D4** | 부록 C.1: 답 처리기(LazyPhrasing)에만 Gemini 2.5 Flash를 씀 | 3.x 설정에서는 `answer_processor`, `quality_checker`, `conjecture_parser`, `parser`까지 모두 `gemini-3-flash`/`gemini-3-pro`(주석 "ALL ROLES USE GEMINI-3-FLASH"). 2.5 Pro 설정만 `gemini-2.5-flash-native` | 3.x 실험은 보조 역할도 같은 모델입니다. 비용(공개 로그: answer_processor 호출 4–47회/문항)에 포함 |
| **D5** | 부록 C.1: 추측 추출은 후보 증명에서 "가장 하중을 받는 문장 k=3개" | 프롬프트는 "가능한 한 적은 추측", 비판 목록은 "풀이당 2–3개 항목", 추측 수에 3개 상한이 없음. 공개 로그의 추출기 호출은 문항당 2–8회 | 상한 k=3은 코드·프롬프트에서 찾지 못함 |
| **D6** | 알고리즘 1: Phase I은 L0회의 초기 반복 후 검증 성공이면 반환 | `max_solver_grader_rounds: 2`와 `min_grade_for_phase2: 5`(최고 점수가 5 미만이면 Phase II로 가지 않고 재시도, 149–150행)가 추가 | 알고리즘 1에 없는 게이트 |
| **D7** | 알고리즘에 없음 | `_check_self_contained`(품질 검사기 LLM 호출)가 추측의 자기완결성을 걸러냄(1287행). 공개 로그에 `quality_checker` 호출 1–6회/문항 | 논문 설명(§2.2, 알고리즘 3)에 이 필터가 없음 |
| **D8** | 표 10의 3.1 Pro, Opus 4.6, DeepSeek 비용, 표 4의 해당 실행 | 3.1 Pro, Opus, DeepSeek 설정·결과 없음. 설정은 2.5 Pro(`momus_config.yaml`, `momus_exp_gemini25pro_native_config.yaml`), 3 Pro, 3 Flash만 | 헤드라인(3.1 Pro 87.6%/91.4%, 약 9달러)은 공개 코드·결과로 확인 불가 |

## 3. 결과 파일 대조

`release_results/proofbench_momus_final_001_030`(3 Flash, depth3 설정)을 `extract_release.py`로 읽은 결과(`03` §1.6, §2.3, §3.4):

| # | 논문 | 공개 결과 |
|---|---|---|
| R1 | 3 Flash 단일 값 52.6(10회 평균, 그림 2), 같은 L=3, K=4 설정의 표 8 단일 실행 58.1 | **68.6%**(144/210), 통과 20/30. 논문 값의 예측 구간(41.0–64.2) 밖(z = 3.26) |
| R2 | 3 Flash 단일 실행 비용 약 3.06달러/문항(총 89.86–93.60달러) | 로그 토큰에 가정 단가를 적용하면 약 101.6달러(3.39달러/문항). 크기 일치 |
| R3 | 문제당 호출은 풀이·채점·추측의 단계 구조 | 문항당 API 호출 18–200회, 일찍 수락된 문항은 약 20회, 후처리까지 가면 100–200회 |
| R4 | 수락 규칙(3회 독립 7/7)이 틀린 풀이를 막는다 | 엄격 수락 18개 중 2개(11, 24)가 외부 0–1점. 느슨 수락 22개 중 5개 |

설정이 논문 실험과 같은지(특히 3 Flash의 모델 버전: 로그에 `gemini-3-flash` 2,055건과 `gemini-3-flash-preview` 638건)는 확인하지 못했습니다.

## 4. 재현에 필요한 것 (실행하지 않음)

- 설치(`pip install -e .`), Gemini API 키, 문항 30개 × 문항당 약 18–200호출. 3 Flash 한 번 실행은 가정 단가로 약 100달러, 소요 시간은 문항별 실행 시간의 합이 약 24.8시간입니다(공개 실행은 두 줄로 병렬이라 시작부터 끝까지 달력상 약 32시간, 중간 공백 포함). 승인과 API 호출이 필요한 R로 05에 둡니다.
- 코드에 3.1 Pro, Opus, DeepSeek 설정이 없으므로 헤드라인 재현은 설정 작성이 먼저입니다.
