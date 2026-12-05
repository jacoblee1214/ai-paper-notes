# 04. 논문 대 공식 코드 (정적 대조)와 주장 검증

대상 코드: `github.com/OpenHands/OpenHands`(구 All-Hands-AI/OpenHands, OpenDevin/OpenDevin)의 **태그 `0.8.1`**, 커밋 `fb9ad04362a3f572ef7a1e4c5334f3e882878ed3`(2024-07-19). 논문 v1 제출(2024-07-23)과 SWE-bench 제출(2024-07-25) 직전의 태그이고 CodeActAgent의 `VERSION = '1.8'`입니다. 현재 저장소는 730 MB라서 `--filter=blob:none --sparse`로 `agenthub/`, `opendevin/`, `evaluation/{swe_bench,webarena,humanevalfix,gaia,gpqa,utils}`만 받았습니다(`repo/`, 9.8 MB, 커밋하지 않음). 코드 실행, Docker, 패키지 설치, LLM 호출은 하지 않았습니다. 현재 main에서는 패키지가 `openhands/`로 바뀌었으므로 아래 파일 경로는 모두 태그 0.8.1 기준입니다.

## 1. 구조 대조 (일치)

| 논문 | 코드(태그 0.8.1) | 판정 |
|---|---|---|
| §2.1 에이전트 `step(state)` 하나로 구현(그림 3) | `opendevin/controller/agent.py`의 `Agent.step(state)`, `agenthub/codeact_agent/codeact_agent.py`의 `step()` | 일치 |
| §2.1 행동: CmdRun, IPythonRunCell, BrowseInteractive, 위임, 완료 | `opendevin/events/action/`. CodeAct 파서가 `<execute_bash>`, `<execute_ipython>`, `<execute_browse>`를 파싱하고 `exit`이면 `AgentFinishAction`(`action_parser.py`) | 일치. 단 코드에서 브라우징은 `<execute_browse>`가 `AgentDelegateAction(agent='BrowsingAgent')`로 가는 위임이고 CodeAct의 직접 브라우저 행동은 없음(`action_parser.py:158`) |
| §2.1 이벤트 스트림 = 행동·관찰의 시간순 목록 | `opendevin/events/stream.py`: 이벤트마다 `sessions/<sid>/events/<id>.json` 파일로 저장(파일 저장소), 구독자는 AGENT_CONTROLLER, SERVER, RUNTIME, MAIN | 일치. **이벤트 로그가 디스크에 한 이벤트당 JSON 한 개로 남는다는 점은 논문에 없음** |
| §2.4 위임 | `AgentController.start_delegate`: 하위 컨트롤러가 같은 `max_iterations`로 시작하고 전역 `iteration`을 공유, 끝나면 `AgentDelegateObservation`으로 돌려줌(`agent_controller.py` 249–275, 296–330) | 일치. 위임 중에도 반복 수는 한 상한을 같이 씀 |
| §3 CodeAct 에이전트(대화 또는 코드 실행) | `CodeActAgent`: 시스템 프롬프트 + 문맥 내 예시(`prompt.py`) + 이벤트 기록 | 일치 |

## 2. 차이 (D1–D13)

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | §2.2·§F: 컨테이너 안의 REST **action execution API** 서버가 행동을 받아 실행. 이미지 해시 태그 빌드(`runtime:oh_v0.9.3_...`) | 태그 0.8.1의 기본값은 `runtime='server'`, `sandbox.box_type='ssh'`(`opendevin/core/config.py:147, 220`). SWE-bench 평가는 `SWEBenchSSHBox`(SSH로 컨테이너에 접속해 셸을 실행)이고, REST 방식은 `opendevin/runtime/client/`에 새로 들어온 `EventStreamRuntime`(실험적) | **표 3·4의 7월 실험은 SSH 박스에서 나왔고 v3 본문이 설명하는 런타임은 0.9.x 이후 구조.** 격리 서술은 후자 기준 |
| D2 | §4.1: "같은 CodeAct 에이전트, 시스템 프롬프트 수정 없음" | 시스템 프롬프트(`SYSTEM_PREFIX`, `COMMAND_DOCS`, `SYSTEM_SUFFIX`)는 공유. 그러나 `evaluation/<벤치마크>/run_infer.py`가 벤치마크마다 과제 지시문을 따로 만듭니다(SWE-bench: "IMPORTANT: ... NEVER ASK FOR HUMAN HELP ... should NOT modify any existing test case files"와 `exit` 안내, HumanEvalFix, GAIA("`<solution>` 태그로 답 감싸기"), GPQA). SWE-bench에는 SWE-agent식 별도 에이전트 `CodeActSWEAgent`(시연 포함)도 있음 | 문자열 수준의 "프롬프트 수정 없음"은 시스템 프롬프트에 한해 맞음. 과제별 지시문은 있음(자연스러운 요소지만 §4 "수동 프롬프트 엔지니어링 없음"과 경계) |
| D3 | 최대 반복 수, 비용 상한을 **적지 않음** | 평가 스크립트의 반복 상한이 다름: SWE-bench Lite 30(`swe_bench/scripts/run_infer.sh`, 기본값), GAIA 30, WebArena 15, HumanEvalFix 10, GPQA 10(`*/scripts/run_infer.sh`). README 설정 예시와 `AppConfig` 기본값은 100. 비용 상한은 `max_budget_per_task` 기본 `None`, SWE-bench README 예시 4 USD | 결과가 상한에 직접 의존(`03` §5). 궤적의 최대 LLM 호출 수 30이 SWE-bench 스크립트 기본값과 일치함을 확인 |
| D4 | 온도·프롬프트 세부 없음 | `CodeActAgent.step`이 `temperature=0.0`, `stop=['</execute_ipython>', '</execute_bash>', '</execute_browse>']`. 매 턴 마지막 사용자 메시지에 "ENVIRONMENT REMINDER: You have {max_iterations - iteration} turns left to complete the task" 추가 | 모델이 남은 상한을 알고 행동함. 반복 상한이 프롬프트 변수 |
| D5 | 중단·오류 처리 없음 | 상한 도달이면 `AgentState.PAUSED`, 비용 상한 초과도 `PAUSED`, 막힘 탐지가 참이면 `ERROR`(`agent_controller.py` 340–402). 컨트롤러 루프는 FINISHED/REJECTED/ERROR/PAUSED/STOPPED에서 끝나고(`core/main.py:129–134`) SWE-bench 스크립트는 **그 상태와 무관하게 `git diff`를 패치로 채점**(`run_infer.py`) | 상한·오류로 끝난 문항도 그 시점의 패치로 평가받음. 공개 궤적에서 `finish` 없이 끝난 79개 중 7개가 해결(`03` §5.1) |
| D6 | 사용자 상호작용은 "사람이 중간에 개입 가능"(§2.1, 표 1) | 평가에서는 `codeact_user_response`가 대신 응답: "계속 작업하라. 풀었다고 생각하면 `exit`. **절대 사람에게 도움을 청하지 말 것**"(`evaluation/utils/shared.py:41–81`). 에이전트가 사용자에게 메시지를 보내면(질문·확인) 자동으로 이 문장이 돌아옴 | 평가는 완전 자율 설정. 사람-에이전트 협업(표 1의 강점)은 평가에 들어가지 않음 |
| D7 | 채점 하네스 미기재 | `evaluation/swe_bench/run_infer.py`의 `get_test_result`: 테스트 패치가 건드린 파일을 기준 커밋으로 되돌린 뒤 `git apply test.patch`, `$TEST_CMD` 실행, `OD-SWE-bench`(공식 SWE-bench의 자체 포크, `swebench/metrics/get_instance_report.py`)로 보고서 생성 | 논문 값(78)과 저장소의 공식 하네스 보고(80)가 다른 이유의 후보지만 확인하지 못함(`03` §2.1) |
| D8 | §4: 15개 벤치마크 지원 | 태그 0.8.3의 `evaluation/` 디렉터리(파일 목록 조회): swe_bench, humanevalfix, bird, biocoder, ml_bench, gorilla, toolqa, webarena, miniwob, gaia, gpqa, agent_bench, mint, EDA, logic_reasoning(= ProofWriter) 15개와 browsing_delegation. 단 태그 0.8.1의 `evaluation/README.md`는 9개만 나열(문서 지연) | 일치(개수). 코드는 이 분석에서 SWE-bench, HumanEvalFix, GAIA, GPQA, WebArena만 읽었고 나머지 10개는 디렉터리 존재만 확인 |
| D9 | §1: "10개 넘는 에이전트의 허브". GAIA 결과는 GPTSwarm 에이전트 | 0.8.1의 `agenthub/`: browsing, codeact, codeact_swe, delegator, dummy, monologue, planner와 `micro/`(14개 항목, 마이크로 에이전트 정의). **GPTSwarm 에이전트는 0.8.3 태그의 전체 파일 목록(830개)과 0.8.1에서 받은 소스에서 찾을 수 없음**(`grep -i swarm` 0건). 0.8.1의 `evaluation/gaia/README.md`는 `CodeActAgent`로 실행하도록 안내 | GAIA 32.1%(표 3·6)는 이 태그의 공개 코드로 재현되지 않음. "10개 넘는"은 마이크로 에이전트를 세면 성립하고 일반 에이전트 디렉터리는 7개 |
| D10 | 막힘 탐지 없음 | `opendevin/controller/stuck.py`: 같은 (행동, 관찰) 4회 반복, 같은 행동·오류 4회, 에이전트 독백 3회, 두 쌍이 번갈아 3번 반복 → `report_error('Agent got stuck in a loop')` 후 `ERROR` | 중단 조건 중 하나. 원인 기록은 궤적 파일에 남지 않음 |
| D11 | 샌드박스 보안 서술은 "격리된 Docker 컨테이너"(§2.2) | `use_host_network=False`(기본)여도 컨테이너는 Docker 기본 브리지 네트워크를 쓰므로 외부 인터넷이 막혀 있지 않음(네트워크 차단 설정 없음, `ssh_box.py` 567–587. 정적 읽기이고 실제 접속은 시험하지 않음). 작업 폴더가 호스트에서 마운트됨. `run_as_devin` 기본 True(SWE-bench README는 false). 명령 타임아웃 120초(`sandbox.timeout`) | 샌드박스는 파일시스템·프로세스 격리이고 **네트워크 격리가 아님**.  |
| D12 | §E 통합 테스트(모의 LLM) | `tests/`는 받지 않아 확인 안 함 | 미확인 |
| D13 | 시스템 프롬프트에 GitHub 토큰 문구 | `ENABLE_GITHUB = True`일 때 `$GITHUB_TOKEN`으로 git push하라는 문구가 시스템 프롬프트에 들어감. SWE-bench 스크립트는 `unset SANDBOX_ENV_GITHUB_TOKEN`으로 토큰을 막음 | 평가 중에는 영향 없음. 프롬프트에 외부 쓰기 안내가 기본 포함 |

## 3. 주장 검증 (C1–C8)

| 번호 | 주장(논문 위치) | 검증 | 결과 |
|---|---|---|---|
| C1 | SWE-bench Lite 300문항 w/o hint 26.0%(표 4) | 힌트 기본값 `USE_HINT_TEXT=false` 일치(`run_infer.py`). 공개 제출은 80/300(26.7%) | 부분 일치(78 대 80) `03` §2.1 |
| C2 | CodeActAgent v1.8이 SWE-bench에서 공개 특화 에이전트와 경쟁 | 짝지은 McNemar: 같은 시기 3개와 구분 안 됨, gpt-4 계열 3개보다 유의하게 높음 | 조건부 성립 `03` §2.2 |
| C3 | 같은 에이전트가 세 범주에서 경쟁적(§4.1) | 에이전트 버전이 섞임(v1.8 4개, v1.5 10개, 다른 에이전트 1개), Holm 뒤 유의한 우위 0개 | 약함 `03` §3 |
| C4 | 비용 열(표 4–6) | 궤적 300개 평균 $1.14 대 표 $1.10. 각주 4 "$600"은 표로 계산한 $516과 다름 | 대체로 일치, 각주 불일치 `03` §4 |
| C5 | 샌드박스에서 임의 코드 실행이 안전(§2.2, §B) | 파일시스템 격리는 코드로 확인. 네트워크 차단은 설정에 없음 | 부분 확인 D11 |
| C6 | 평가 틀이 에이전트 평가를 표준화(§1, §4) | 벤치마크별 반복 상한·지시문이 스크립트에 흩어져 있고 논문에 없음 | 표준화 정도는 미확인 D2, D3 |
| C7 | 15개 벤치마크가 통합됨 | 디렉터리 15개 확인(0.8.3). GAIA의 GPTSwarm 에이전트는 코드에 없음 | 개수 일치, GAIA 재현 불가 D8, D9 |
| C8 | 이벤트 스트림이 행동·관찰을 모두 추적(§2.1) | 이벤트마다 JSON 파일로 저장. 단 공개 SWE-bench 궤적 파일의 `traj`는 (행동, 관찰) 쌍 형식으로 변환된 것이며 종료 원인 필드는 없음 | 확인, 단 종료 원인은 안 남음 |

## 4. 재현 제안(실행하지 않음)

- 논문 시점 태그 0.8.1로 SWE-bench Lite 한 문항을 돌려 SSH 박스의 네트워크 접근 여부를 확인(Docker 필요, 워크스테이션).
- 공개 제출의 `all_preds.jsonl`(16 MB)과 로그(41 MB)를 받아 패치 대 궤적, 테스트 로그의 실패 이유 분석(이번에는 받지 않음. 이 분석에서 받은 데이터는 73 MB이고 한도 200 MB 안).
- 반복 상한 15, 30, 60으로 같은 문항 부분집합을 돌려 상한 민감도를 직접 재는 실험(API 비용 필요).
