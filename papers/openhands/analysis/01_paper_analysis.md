# 01. OpenHands 논문 분석 (arXiv:2407.16741)

분석 판은 arXiv v3(2025-04-18, ICLR 2025 카메라 레디 표기 "Published as a conference paper at ICLR 2025")입니다. v1(2024-07-23, 제목 "OpenDevin")과 v2도 받아 표를 대조했습니다(§6). 쪽·절·표 번호는 v3 기준입니다.

## 1. 문제

LLM 에이전트가 늘면서 에이전트를 만들고 비교하는 틀이 제각각이라, 같은 환경과 같은 벤치마크에서 여러 에이전트를 돌리기 어렵다는 문제의식입니다(§1). 논문은 "사람 개발자가 세상과 상호작용하는 방식 그대로", 즉 코드 작성·셸·웹 브라우저를 통해 일하는 에이전트를 만들고 평가하는 공개 플랫폼을 내놓습니다. 기여는 다섯 가지로 적힙니다(§1).

1. 이벤트 스트림 구조의 상호작용 메커니즘(§2.1)
2. Docker 샌드박스 런타임(bash, 웹 브라우저, IPython)(§2.2)
3. 에이전트가 쓰는 인터페이스와 확장 가능한 스킬 라이브러리(§2.3)
4. 다중 에이전트 위임(§2.4)
5. 15개 벤치마크를 붙인 평가 틀(§4)

## 2. 플랫폼 구조

### 2.1 상태와 이벤트 스트림 (§2.1, 그림 2)

- **State**는 에이전트 실행에 필요한 정보 전체입니다. 핵심은 **이벤트 스트림**(행동과 관찰의 시간순 목록, 사용자 입력 포함)이고, 누적 LLM 비용, 위임 추적 메타데이터, 기타 실행 파라미터가 곁들여집니다.
- **Action**: `IPythonRunCellAction`, `CmdRunAction`(샌드박스 안에서 임의 Python·bash 실행), `BrowserInteractiveAction`(BrowserGym의 도메인 특화 언어), `AgentDelegateAction`, 완료를 알리는 `AgentFinishAction`, 말하기 `MessageAction`(그림 3의 최소 에이전트 코드).
- **Observation**: 행동 실행 결과, 사람의 메시지. 에이전트는 `step(state)` 하나만 구현하면 됩니다(그림 3).
- 이 상호작용은 CodeAct(Wang et al. 2024a)에서 왔고, 프로그래밍 언어 기반 행동 공간이 JSON 도구 호출을 포함한다고 주장합니다(§2.1: Python 함수로 도구를 정의해 JSON 함수 호출 경험으로 제공 가능).

### 2.2 런타임과 샌드박스 (§2.2, §F, 그림 4·5)

- 작업 세션마다 격리된 Docker 컨테이너를 띄우고, 컨테이너 안의 **action execution API**(REST 서버)가 이벤트 스트림의 행동을 받아 실행해 관찰을 돌려줍니다. 서버는 (1) bash 셸, (2) Jupyter IPython, (3) Playwright Chromium을 유지합니다.
- 작업 디렉터리는 사용자가 지정한 호스트 폴더를 샌드박스에 마운트합니다.
- 임의 Docker 이미지를 받아 그 위에 OpenHands 런타임 클라이언트를 설치하는 빌드 절차(해시 태그와 일반 태그의 이중 태깅)를 둡니다(§F.2).

### 2.3 에이전트 스킬 (§2.3, §I)

AgentSkills 라이브러리는 Python 함수 묶음이며 IPython 환경에 자동 import됩니다. 포함 기준은 "LLM이 코드로 바로 쓰기 어렵거나 외부 모델을 호출하는 것"이고, SWE-agent와 Aider에서 가져온 `edit_file`, `scroll_up/down`, `parse_image`, `parse_pdf` 등입니다.

### 2.4 에이전트 위임 (§2.4)

`AgentDelegateAction`으로 한 에이전트가 하위 과제를 다른 에이전트에 넘깁니다. 예: 범용 CodeActAgent가 웹 과제를 BrowsingAgent에 위임.

### 2.5 에이전트 허브 (§3)

CodeActAgent(기본 범용), BrowsingAgent(BrowserGym 기반, 관찰·행동 개선, 제로샷 프롬프트, 전체 프롬프트는 §K), GPTSwarm 에이전트(최적화 가능한 그래프), 마이크로 에이전트(범용 에이전트를 재사용해 특화 프롬프트만 바꾼 것). 본문은 "10개 넘는 에이전트"라고 씁니다(§1). 코드와의 대조는 `04` D9.

### 2.6 평가 틀과 품질 관리 (§4, §E)

- 15개 벤치마크(표 2): 소프트웨어(SWE-Bench, HumanEvalFix, BIRD, BioCoder, ML-Bench, Gorilla APIBench, ToolQA), 웹(WebArena, MiniWoB++), 기타(GAIA, GPQA, AgentBench, MINT, Entity Deduction Arena, ProofWriter).
- §E: LLM 호출을 정확한 프롬프트 일치로 가로채 미리 저장한 응답을 돌려주는 **통합 테스트**(모의 LLM)로 프롬프트 회귀, 행동, 샌드박스를 검사. 매 PR에서 Linux·Mac, local·SSH·exec 샌드박스로 돌린다고 씁니다.
- 부록 A: 한계(멀티모달, 더 강한 에이전트, 긴 파일 편집이 약함, 웹 브라우징 개선, 자동 워크플로 생성). 부록 B: 윤리 진술(평가 가능, 사람-에이전트 상호작용, 안전 연구 접근성).

## 3. 평가 설정(논문이 적은 것과 적지 않은 것)

적은 것:
- SWE-bench는 **힌트 텍스트 없이** 보고하고 기본 부분집합은 Lite(300문항)입니다(§4.2).
- 전체 2,294문항 비용은 "문항당 $3의 보수적 추정"으로 $6.9k(각주 2). SWE-bench Lite를 gpt-4o로 돌리면 약 $600(부록 E 각주 4).
- HumanEvalFix는 pass@k(Chen et al. 2021) 설정, Python 부분집합만, 테스트 피드백을 받는 다회차 self-debug(§4.2.1).
- MINT는 반복 5회, 해답 제안 기회 2회(§4.4). ML-Bench는 원 논문의 4분의 1 부분집합, ToolQA는 easy만, BioCoder는 원 프롬프트의 문맥을 제거(§4.2).
- 비교는 "벤치마크 내용에 맞춘 수동 프롬프트 엔지니어링을 하지 않는 재현 가능한 공개 기준선"과 합니다(§4 도입부).

**적지 않은 것(코드와 공개 궤적으로 확인, `03`, `04`):** 벤치마크별 최대 반복 수, 비용 상한, 온도, 시드·반복 횟수, 실행 중단·오류 처리 방식, 모델 호출 실패 시 처리, 채점 하네스(공식 SWE-bench 하네스인지 자체 포크인지), 결과가 단일 실행이라는 점. 표에는 신뢰구간이나 표준오차가 하나도 없습니다.

## 4. 결과(표 3–7)

| 표 | 내용 | 문항 수(n) |
|---|---|---|
| 3 | 선별 결과: SWE-Bench Lite, WebArena, GPQA, GAIA에서 OpenHands 대 기준선 | 300, 812, 198, 53 |
| 4 | 소프트웨어: SWE-Bench Lite, HumanEvalFix, BIRD, ML-Bench, BioCoder(Python), Gorilla APIBench, ToolQA | 300, 164, 300, 68, 157, 1775, 800 |
| 5 | 웹: WebArena, MiniWoB++ | 812, 125 |
| 6 | 기타: GAIA L1 검증, GPQA diamond, AgentBench OS, MINT 수학·코드, ProofWriter, Entity Deduction Arena | 53, 198, 144, 225/136, 600, 200 |
| 7 | GPQA 전체(diamond·main·extended) | 198 등 |

핵심 숫자(논문 표):
- SWE-bench Lite(표 4): CodeActAgent v1.8이 claude-3.5-sonnet 26.0%(평균 비용 $1.10), gpt-4o 22.0%($1.72), gpt-4o-mini 7.0%($0.01). 기준선은 SWE-agent gpt-4-1106 18.0%($1.67), AutoCodeRover 19.0%, Aider 26.3%. 표 3은 Moatless 26.7%, Agentless gpt-4o 27.3%도 넣고 gpt-4o-mini를 6.3%로 적습니다.
- HumanEvalFix(표 4): gpt-4o 79.3%, gpt-3.5 20.1%. SWE-agent 1-shot 87.7%는 높지만 시연 1개를 준 설정이라는 주석이 붙습니다(§4.2.1).
- WebArena(표 5): BrowsingAgent claude-3.5 15.5%, gpt-4o 14.8%. CodeAct가 BrowsingAgent에 위임하면 15.3%, 14.5%. 기준선 Auto Eval & Refine 20.2%, AutoWebGLM 18.2%, WebArena 에이전트 gpt-4-turbo 14.4%. MiniWoB++: BrowsingAgent gpt-4o 40.8%, 특화 CC-NET 91.1%.
- GAIA L1(표 6, 53문항): GPTSwarm gpt-4o 32.1%, AutoGPT 13.2%. GPQA diamond: CodeAct claude-3.5 52.0%, gpt-4o 53.1%(표 7), few-shot CoT gpt-4 38.8%. AgentBench OS: gpt-4o 57.6%, 기준선 gpt-4 42.4%.

## 5. 주장과 근거 위치 (A1–A8)

| 번호 | 주장 | 위치 | 검증 |
|---|---|---|---|
| A1 | 이벤트 스트림, Docker 샌드박스, 에이전트 허브, 위임, 평가 틀을 한 플랫폼으로 제공 | §1–§4, 그림 2 | 코드 정적 대조 `04` D1–D9 |
| A2 | "같은 CodeAct 에이전트가 시스템 프롬프트 수정 없이 세 범주에서 경쟁력 있는 성능" | §4.1 | 표 3·4·5·6에서 에이전트 버전이 섞임. `03` §3 |
| A3 | SWE-bench Lite에서 claude-3.5-sonnet 26%가 "다른 공개 SWE 특화 에이전트와 경쟁적" | §4.2, 표 4 | 공개 해결 목록으로 짝지은 비교. `03` §2 |
| A4 | HumanEvalFix에서 0-shot 79.3%, 비에이전트 방식을 크게 앞섬 | §4.2.1, 표 4 | 정수 정합 확인, 164문항 구간 `03` §1 |
| A5 | 웹에서 도메인 일반 프롬프트 기법을 쓰는 에이전트 중 경쟁적(BrowsingAgent) | §4.3, 표 5 | `03` §1, §3 |
| A6 | 기타 보조 작업에서 기준선을 능가(GAIA, GPQA, AgentBench 등) | §4.4, 표 6·7 | 기준선이 다른 모델·방식이라 모델 대 하네스 효과가 분리 안 됨. `03` §3 |
| A7 | 비용을 함께 보고(달러) | 표 4–6 열, 각주 2·4 | 산술·공개 궤적 대조 `03` §4 |
| A8 | 15개 벤치마크를 평가 틀에 통합 | §4, 표 2 | 코드에서 디렉터리 수 확인 `04` D8 |

## 6. v1, v2, v3 차이 (표 대조)

- **제목**: v1 "OpenDevin: An Open Platform for AI Software Developers as Generalist Agents" 에서 v2부터 OpenHands로 바뀜(프로젝트 개명).
- **SWE-bench Lite 행**: v1 표 4에는 CodeActAgent v1.5 gpt-4o 16.7%($1.50) 행이 있었고 v3에는 없음. v1 본문에 gpt-4o-mini 6.3%("less than 1% of the cost")가 있고 같은 v1 표 4는 7.0%로 적혀 이미 어긋나 있었으며, v3 표 3(6.3)과 표 4(7.0)에 그대로 남아 있습니다.
- **BioCoder**: v1 표 4에는 Java 50문항 행(gpt-4o 44.0%, gpt-4-1106 6.4%)이 있었고 본문이 "44.0%"를 인용했는데 v3은 Python 157문항 행만 남기고 Java 행과 문장을 뺐습니다. v3 본문은 여전히 "157 Python and 50 Java functions"를 소개합니다.
- **GPQA**: v1은 본문에 "GPQA main과 diamond 부분집합에서 이전 최고(state of the art)를 각각 9.6%, 12.3% 앞선다"는 문장이 있었고 v3에는 없습니다(표 7은 유지).
- **웹 표**: v1에는 Llama3-chat-8b·70b 행(3.3%, 7.0%)과 gpt-3.5 BrowsingAgent 행(5.2%, $0.02)이 있었고 v3 표 5에서 빠졌습니다(숫자 줄 단위로 두 판의 표 5를 비교한 결과).
- **런타임 서술**: v3의 §2.2·§F는 REST "action execution API"와 이미지 빌드(예: `runtime:oh_v0.9.3_...`)를 쓰지만, 7월 실험 코드(0.8.1)의 기본 샌드박스는 SSH 박스입니다(`04` D1).
