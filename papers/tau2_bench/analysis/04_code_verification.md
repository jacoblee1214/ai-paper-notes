# 04. 코드·데이터 대조(D)와 주장 검증(C)

공식 코드 `sierra-research/tau2-bench`(MIT)는 `repo/`에 sparse clone(`src/tau2`, `docs`만, 9 MB)하고 정적으로만 읽었습니다. 커밋 `eb922f20204e3ed2e639699c87c6844f294d48e2`(2026-12-01 push, v2.0.0 이후 main)입니다. **논문의 결과 파일은 2025-06의 커밋(`c30d59a`, `f125e68`, `ade3949`)에서 돌린 것이라 현재 코드와 다릅니다.** 아래의 코드 읽기는 평가 구조를 설명하는 근거이고, 논문 시점의 동작은 결과 파일(보상, 과제, 설정)로 확인했습니다. 실행, 설치, 모델 호출은 하지 않았습니다.

## 대조(D)

| 번호 | 논문 서술 | 코드·데이터 | 영향 |
|---|---|---|---|
| D1 | §3.3 "In telecom, only assertion functions are used to evaluate task success" | 결과 파일의 telecom 과제 114개 중 94개는 `reward_basis = [ENV_ASSERTION]`이지만 **20개는 `[ENV_ASSERTION, ACTION]`**(이관 과제, 정답 행동 `transfer_to_human_agents`). `manager.py`의 `create_task`가 수리 함수가 None이면 ACTION을 추가 | 이관이 정답인 과제의 존재를 논문 본문이 말하지 않음. 상수 정책(즉시 이관)이 17.5% 통과(`03` §6.2) |
| D2 | §3.2 "Each telecom domain task was randomly assigned one of the following personas" | `manager.py`: `personas = [persona_options[i % len(persona_options)] ...]`로 합성 과제를 부분과제 수로 정렬한 뒤 순서대로 돌림. 모집단 None 769, Easy 760, Hard 756 | 무작위가 아니라 결정적 배정. 페르소나와 과제 내용은 교차되지 않음(`03` §8) |
| D3 | §3.2 "subsample 114 tasks to form a balanced distribution over different intents and numbers of subtasks" | `create_tasks.py`는 (의도, 부분과제 수, 페르소나) 구간당 최대 3개를 `random.sample`로 뽑음(`max_count_per_bin=3`, 부분과제 1개는 제외). 현재 데이터의 114개는 53구간 모두 3개 이하이나 28구간이 `min(3, 모집단 수)`보다 적음. 모집단은 mms 87%, 표본은 43% | "균형"은 구간 균등이고 모집단 대표가 아님. 사후 제거 가능성은 문서에 없음(`03` §2.2) |
| D4 | §4.1 "temperature of 0 to promote deterministic outputs" | 결과 파일의 `agent_info.llm_args`: gpt-4.1, gpt-4.1-mini, claude는 `temperature: 0.0`, **o4-mini는 `reasoning_effort: high`로 온도 없음**. 사용자 시뮬레이터 `gpt-4.1`은 `temperature: 0.0` | 온도 0이어도 gpt-4.1 default에서 4회가 모두 같은 과제는 62–69%뿐(`03` §3). "o4-mini도 온도 0"은 아님 |
| D5 | Fig. 4 "Oracle Plan: the agent is provided with the sequence of tool calls required…" | 결과 파일에 **`no-user-op`**(정답 계획 + 사용자 없음, `dummy_user`) 실행이 있으나 논문은 보고하지 않음. `op`는 사용자 시뮬레이터가 있는 실행(`user_info.implementation = user_simulator`) | 계획이 같을 때 사용자 경로의 비용을 따로 잴 수 있음(`03` §4.2). 사용자 있음의 oracle plan 해석이 달라짐 |
| D6 | §4.2 "workflow policy slightly improves agent performance" | default에서 gpt-4.1 +17.5%p, o4-mini +17.3%p(Holm 0.0004). no-user에서 gpt-4.1 +16.9, o4-mini +4.8(Holm 0.061) | "약간"은 과소 서술(`03` §4.4) |
| D7 | Table 2 캡션 "no critical errors were reported" (telecom) | 같은 표의 telecom 행은 critical 3 (6%)이고 §4.3 본문도 "6% critical errors" | 캡션이 본문·표와 모순 |
| D8 | App. E.1 "three recurring failure modes"(retail) | 네 가지(11 + 3 + 2 + 4 = 20)를 나열하고 최다 유형 예시가 "턴에서 도구 호출과 자연어를 섞음"이나 표 1에서 retail 사용자는 도구가 없음 | 분류 기준이 문서화되지 않음 |
| D9 | §4.1 "$40 for 1 trial per task, all domains" | 결과 파일의 `agent_cost`+`user_cost` 합: gpt-4.1 default 278과제 1회 $33.9, 과제당 $0.079/$0.043(논문 $0.086/$0.059) | 가격표 시점 차이로 보임. 인용 가치 낮음 |
| D10 | 저장소 `results/final/README.md`: "airline: 29 tasks differ, retail: 114" (논문 시점 과제와 현재 과제) | 우리 대조: airline 정답 행동·전달 정보 12/50, 지시문 포함 27/50(블로그 27과 일치), retail 지시문 포함 27/114, 보상 구성은 114개 전부(COMMUNICATE → NL_ASSERTION) | 정정의 규모는 정의에 따라 다름. 논문의 airline·retail 수치는 정정 전(`03` §10) |
| D11 | 표 1 retail 과제 115개 | 결과 파일의 retail 과제는 114개(τ-bench 115에서 1개 삭제, τ-bench 분석 `03` §8의 id 95와 같은 계열). 그림 3의 retail pass^k는 114과제 기준 | 표 1의 숫자가 평가에 쓴 과제 수와 1 다름 |

## 코드 정독에서 나온 구조 (D가 아닌 확인 사항)

- **평가기 합성(`evaluator.py`).** `EvaluationType.ALL`은 과제의 `reward_basis`에 든 요소(DB, ENV_ASSERTION, ACTION, COMMUNICATE, NL_ASSERTION)의 보상을 **곱**합니다. 에이전트 정지 또는 사용자 정지가 아닌 종료(최대 단계, 오류 초과)는 보상 0입니다. `evaluator_env.py`의 DB 검사는 에이전트 DB와 사용자 DB의 해시를 정답 행동을 재생한 환경과 비교하지만 telecom 94개 과제는 `reward_basis`에 DB가 없어 최종 단언(`assert_*`)만 봅니다.
- **사용자 종료.** 사용자 시뮬레이터가 `###STOP###`, `###TRANSFER###`, `###OUT-OF-SCOPE###`를 내면 대화가 끝납니다(`user_simulator*.py`, `guidelines.py`). 종료를 사용자가 정하므로 사용자 인식과 오라클 보상이 어긋날 수 있습니다(`03` §6.3).
- **no-user 모드.** `LLMSoloAgent`(`llm_agent.py`)가 티켓을 받고 `done` 도구나 이관으로 끝냅니다. 결과 파일에서 사용자 도구 이름을 부른 시행이 gpt-4.1 447/456, o4-mini 430/456입니다.
- **과제 생성기 검증.** `manager.py`의 `verify_task`는 (a) 초기 상태가 고장임, (b) 정답 행동을 적용하는 동안 해결되지 않음, (c) 다 적용하면 해결됨(이관 과제는 해결되지 않아야 함)을 확인합니다. 따라서 telecom 수정 가능 과제는 구성상 무동작으로 통과할 수 없고 정답 행동 전체가 필요합니다(`03` §5, §6.2).
- **현재 버전.** v2.0.0(2026-10-19)은 채점이 바뀌어(전달 정보 판정이 기본 의미 판정(LLM), NL 단언 판정자 gpt-5.4-mini) 1.x와 점수가 비교되지 않으며 영어 retail·telecom 과제 50개를 새로 검수한 대체본으로 돌립니다(CHANGELOG 2.0.0). 논문의 수치를 최신 리더보드와 나란히 놓으면 안 됩니다.

## 주장 검증(C)

| 번호 | 주장(위치) | 우리 검증 | 판정 |
|---|---|---|---|
| C1 | 그림 3·4의 pass^k·pass^1 값 | 결과 파일 재집계가 11/12칸(44값)과 그림 4 12막대에서 반올림 일치 | **재계산 일치**(1칸은 파일이 51 MB라 미확인) |
| C2 | no-user → default에서 pass^1이 약 20%p 하락(gpt-4.1 18, o4-mini 25) (§4.2) | +17.3 [7.2, 27.4]와 +25.2 [17.8, 32.7], Holm 0.016과 0.002 | **일치, 표본 오차 위** |
| C3 | 그 하락이 "통신·조정(coordination) 비용"이라는 해석 (초록, §4.2) | 정답 계획이 있으면 사용자 유무 차가 −0.7, +2.6%p(유의하지 않음). no-user는 정보 공개·시뮬레이터 오류도 바꿈. 실패의 76–97%가 이관을 포함 | **부분 지지.** 원인은 지시 전달이 아니라 사용자를 통한 진단·포기 |
| C4 | 사용자 시뮬레이터 오류율이 telecom에서 16%로 retail 40%, airline 47%보다 크게 낮음 (§4.3, 표 2) | 숫자는 일치하고 합계도 맞음. 전체 오류율은 telecom 대 airline Holm 0.0008, 대 retail 0.054. **치명 오류는 유의하지 않음**(p 0.27–0.49) | **전체 오류율만 지지.** 도메인이 다른 비교이고 일치도 미보고 |
| C5 | "도구가 시뮬레이터 행동을 제약해 신뢰도를 높인다" (§1, §4.3) | 도구 유무를 통제한 실험이 없음. 결과 파일에서 telecom 사용자 STOP 후 오라클 실패가 0–6.7%(airline 45–60%, retail 21–34%)로 낮으나 과제가 다름 | **미검증(상관만)** |
| C6 | 2,285개 과제를 조합적으로 합성하고 114개를 표집 (§3.2) | 저장소의 생성 결과가 2,285(mms 1,984, mobile_data 254, service 47). 표 3·4는 114개에서 정확히 재현 | **일치**. 표본의 구성(이관 17.5%)은 D3 |
| C7 | 과제 "정확성 보증"(provable correctness) (§3.2) | `verify_task`가 정답 행동의 충분성과 필요성을 확인. 그러나 telecom 94개에서 정답 밖 쓰기를 채점하지 않음(o4-mini 성공 시행의 54%가 정답 밖 쓰기 포함) | **구성적 정확성은 확인, 부작용은 채점 밖** |
| C8 | 행동·부분과제 수가 늘면 pass^1이 떨어지고 격차가 줄어든다 (그림 5, §4.2) | 사용자 행동 6개 이상에서 default .03–.09로 절벽. 격차 감소는 두 모드가 바닥에 닿은 구간(과제 1–8개)에서 | **하락은 일치, 격차 감소는 바닥 효과를 배제 못 함** |
| C9 | 의도별 난이도 service < mobile_data < mms (그림 6, §4.2) | mms가 가장 어렵다는 점은 유지(수정 가능 과제). service 29개 중 20개가 이관 과제라 "쉬움"은 이관 효과 | **부분 지지** |
| C10 | 페르소나: Easy > Hard, None ≈ Hard (그림 7, §4.2) | Holm 후 어느 모델도 유의하지 않음(claude Easy − Hard +20.8%p, Holm 0.21) | **통계적으로 약함** |
| C11 | 워크플로 정책이 default·no-user에서 "slightly" 개선, oracle plan에서 악화 (그림 4) | default +17%p, no-user +17(gpt-4.1)/+5(o4-mini), oracle −16/−8%p | **방향 일치, 크기는 과소 서술** |
| C12 | retail·airline 도메인을 검증했다 (부록 B) | 논문 시점 과제는 이후 정정됨: airline 27/50, retail 27/114(지시문 포함)와 보상 구성 변경. 무동작 통과 허점(airline 19/50, retail 5/114)은 남음 | **정정 전 과제. 허점 미해결** |
| C13 | "최신 LLM이 telecom에서 크게 고전(gpt-4.1 34%, o4-mini 42%, claude 49%)" (§1) | 일치(.342, .421, .493). 이관 과제를 빼면 gpt-4.1 .285, o4-mini .298, claude .423 | **일치.** o4-mini의 우위는 이관 과제에서 옴 |

## 인용할 때의 요지

- τ²의 그림 3·4의 수치는 공개 결과 파일에서 그대로 재계산되므로 숫자 인용은 안전합니다. 해석(소통 비용, 시뮬레이터 신뢰도 개선)은 위의 단서와 함께 인용합니다.
- 이 표의 근거 파일은 모두 `analysis/*_results.json`입니다(재실행: `analysis/extract.py` → `recompute.py` → `audit.py` → `plot_figures.py`).
