# 02. 계보, 가까운 대안, 이 저장소의 관련 분석

## 1. 계보와 구성 요소의 출처

| 구성 요소 | 출처 | OpenHands가 가져온 방식 |
|---|---|---|
| 행동 공간(코드 실행 중심) | CodeAct (Wang et al. 2024a, arXiv:2402.13463), 같은 저자 | 기본 에이전트 CodeActAgent. bash 명령과 IPython 셀을 행동으로 쓰고 `<execute_bash>`, `<execute_ipython>`, `<execute_browse>` 태그를 파싱합니다(`04` §1) |
| 편집·탐색 도구 | SWE-agent의 ACI(Yang et al. 2024, `../swe_agent/`), Aider | AgentSkills의 `open_file`, `scroll_*`, `edit_file_by_replace` 등. 논문 §2.3이 "SWE-agent와 Aider에서 가져옴"이라 씀 |
| 웹 관찰·행동 | BrowserGym(Drouin et al. 2024), WebArena(Zhou et al. 2023a) | BrowsingAgent, 행동 목록은 부록 J |
| 위임 | 다중 에이전트 틀(AutoGen, MetaGPT 등, 표 1) | `AgentDelegateAction`. CodeAct가 `<execute_browse>`를 쓰면 BrowsingAgent로 넘김 |
| 그래프 에이전트 | GPTSwarm (Zhuge et al. 2024, 공저자) | GAIA용 에이전트 |
| 평가 항목 | SWE-bench(`../swe_bench/`), WebArena, GAIA, GPQA 등 15개 | 각 벤치마크 저자 코드를 `evaluation/<벤치마크>/`로 이식 |
| 통합 테스트 | 소프트웨어 공학의 통합 테스트(Leung and White 1990) | 모의 LLM으로 프롬프트 회귀 검사(§E) |

## 2. 가까운 대안(논문 표 1과 §C가 비교하는 틀)

AutoGPT, LangChain, MetaGPT, AutoGen, AutoAgents, Agents, Xagent, GPTSwarm 등. 논문이 내세우는 차별점은 **한 틀 안에 샌드박스 코드 실행, 내장 웹 브라우저, 에이전트 허브, 평가 틀, 에이전트 품질 관리(통합 테스트)를 모두 갖춘 점**입니다(표 1의 체크 표). 이 표는 저자 판단으로 채운 기능 유무표이고 코드로 확인하지 않았습니다(타 프레임워크 열은 읽지 않음).

SWE-bench 쪽의 직접 대안은 에이전트 방식 SWE-agent, AutoCodeRover, Moatless, Aider, 그리고 에이전트 없이 3단계로 푸는 Agentless(이 묶음의 `agentless/`, 127번)입니다. OpenHands는 "특화 에이전트와 경쟁하는 범용 에이전트"를 주장하므로 이 비교의 공정성이 핵심입니다(`03` §2, §3).

## 3. 이후의 변화(저장소와 제출 기록으로 확인한 것만)

- **프로젝트 이름과 위치.** OpenDevin(논문 v1) → All-Hands-AI/OpenHands → 현재 `OpenHands/OpenHands`(GitHub API가 현재 이름을 돌려줌, 2026-12-05). 코드 패키지 이름도 `opendevin/`에서 `openhands/`로 바뀌어 논문 시점 코드와 현재 코드는 경로가 다릅니다.
- **SWE-bench 점수.** SWE-bench 실험 저장소에는 같은 팀의 후속 제출 `20241025_OpenHands-CodeAct-2.1-sonnet-20241022`(Lite 125/300 = 41.7%)가 있습니다. 논문 시점 v1.8(80/300)과 비교하면 같은 문항 짝 기준으로 v1.8만 푼 문항이 13개 있어(`03` §2.4) 하네스 개선이 단조롭지 않음을 보여 줍니다.
- **Verified 평가의 정정 연구.** 이 저장소 `../swebench_solved_issues/`(5번)는 OpenHands의 2024-10-29 Verified 제출(265/500, 53.0%)의 해결 패치 중 7.2%(19개)가 개발자 테스트 전체에서는 실패하고 27.2%(72개)가 정답과 다르게 동작하는 차별 테스트를 갖는다고 재계산했습니다. 결과를 읽을 때 "해결 = 숨은 테스트 통과"의 한계가 하네스를 가리지 않고 따라옵니다.
- **`edgewise/`** 분석(2610.17560)은 OpenHands를 하네스 후보 중 하나로 씁니다(하네스 목록: Terminus 2, OpenHands, π, mini-SWE-agent). 하네스 선택이 연구 변수가 된 사례입니다.

## 4. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `swe_agent/` (ACI 논문) | OpenHands가 편집 도구를 가져온 직접 원천. 같은 모델(claude-3.5-sonnet) SWE-agent 제출(23.0%)이 Lite 짝지은 비교의 기준선이 됩니다(`03` §2) |
| `swe_bench/` | 해결 = FAIL_TO_PASS와 PASS_TO_PASS 전부 통과. 하네스 판본마다 채점 순서가 달라 OpenHands 평가 코드가 쓰는 버전을 `04` D7에서 확인 |
| `swebench_solved_issues/` (5번) | OpenHands Verified 제출의 해결 패치 재검사. 위 §3 |
| `tau_bench/` (124번) | 반복 실행 지표(pass^k)와 "무동작 통과" 감사. OpenHands 논문은 모든 값이 단일 실행이고 반복 지표가 없음 |
| `agents_that_matter/` | 비용을 정확도와 함께 보고 단순 기준선과 비교하라는 요구. OpenHands는 달러 평균 비용 열을 넣었으나 비용 산출 조건은 적지 않음(`03` §4) |
| `agentic_eval_randomness/`, `agentic_benchmark_checklist/` | 에이전트 평가의 무작위성·벤치마크 타당도 점검 항목. 이 논문은 시드·반복·표준오차가 모두 없음 |
| `impossiblebench/`(4), `precise_debugging/`(257) | 코딩 에이전트가 테스트를 통과하려고 하는 행동, 과한 편집. OpenHands 궤적에서도 새 파일·테스트 추가 패치가 대부분임(`03` §5) |


## 5. GitHub·자료 표

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| github.com/OpenHands/OpenHands (구 All-Hands-AI/OpenHands, OpenDevin/OpenDevin) | MIT | 94,882 | 2026-12-04 | 저장소 크기 약 730 MB(`gh api`). 논문 시점 태그 0.8.1(2024-07-19, 커밋 `fb9ad04`)을 sparse checkout으로 9.8 MB만 받음 |
| github.com/SWE-bench/experiments | 없음(GitHub API `license: null`) | 288 | 2026-09-03 | `evaluation/lite/` 84개 제출. OpenHands v1.8 제출의 결과 목록, 로그·궤적은 S3(공개 버킷)에 있음 |
| S3 `swe-bench-submissions/lite/20240725_opendevin_codeact_v1.8_claude35sonnet/` | (제출 README에 라이선스 표기 없음) | | | 궤적 300개 71 MB와 채점 보고 267개 2.5 MB를 받음. 같은 접두어의 `all_preds.jsonl`(16 MB)과 로그 나머지는 받지 않음(전체 129.6 MB) |
| huggingface.co/spaces/OpenHands/evaluation | | | | 논문과 저장소 README가 평가 결과 보관처로 안내. 이 분석에서는 열지 않음(크기 미확인) |
