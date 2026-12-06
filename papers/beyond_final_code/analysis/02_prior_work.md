# 02. 계보, 관련 분석, 분류 체계 대응, 자료 표

## 1. 계보

- 같은 제1저자의 앞 연구: 에이전트가 만든 패치의 코드 품질 분석(논문 참고문헌 [8], 정적 지표 기반). 이 논문은 "최종 코드 품질"에서 "과정 오류"로 옮겨 온 후속입니다(§9).
- 같은 종류의 질문("에이전트는 왜 실패하나")은 이 저장소에서 세 갈래로 분석되어 있습니다.
  - 행동·원인 분류: MAST(다중 에이전트 14모드), TRAIL(span 단위 20종), AgentDebug(5모듈 17유형).
  - 귀인: Who&When, Who&When Pro(결정적 오류 단계 찾기).
  - 코딩 에이전트의 "해결" 자체의 타당도: SWE-bench Solved Issues(해결 판정 패치를 다시 검사).
- 이 논문의 위치: 위 분류들과 달리 **환경이 돌려준 예외 클래스**를 단위로 세는 증상 수준의 통계입니다. 행동 분류와 직교(§3)하고, 그래서 서로 대체가 아닙니다.
- 이후 연구: 이 논문을 인용해 오류 분류나 궤적 분석을 확장한 논문은 이번 조사 범위에서 찾지 못했습니다(검색 없이 저장소 분석과 논문 참고문헌만 확인, 웹 검색 0회).

## 2. 이 저장소의 관련 분석과의 관계

| 폴더(번호) | 한 줄 | 이 논문과의 관계 |
|---|---|---|
| [mast](../../mast/)(8) | 다중 에이전트 실패 14모드, 사람 κ와 LLM 판정자 κ 보고 | 라벨 단위가 trace이고 모드는 에이전트 행동·설계 문제입니다. 이 논문은 예외 클래스를 셈. 주석 신뢰도 보고의 대비 사례(이 논문에는 κ가 없음) |
| [trail](../../trail/)(120) | span 단위 20종 오류 주석, 148 trace, 최고 결합 정확도 SWE 5.0% | TRAIL의 "시스템 실행 오류" 8범주(환경·도구·타임아웃)가 이 논문의 I.A·I.D와 겹침. TRAIL SWE-Bench Lite 31 trace에서 시스템 실행 오류는 1건 |
| [who_and_when](../../who_and_when/)(9) | 결정적 오류의 에이전트·단계 귀인 | 귀인은 "어디서"이고 이 논문은 "무슨 예외가 몇 번"입니다. 이 논문은 귀인을 하지 않음 |
| [whole_elephant](../../whole_elephant/)(298) | 전체 관측 기반 다중 에이전트 실패 귀인(220건) | 관측 범위가 넓을수록 귀인이 낫다는 주장. 이 논문은 관측(OBSERVATION) 구간만 파싱 |
| [swebench_solved_issues](../../swebench_solved_issues/) | SWE-bench Verified 해결 877패치 재검사, 7.8%가 개발자 테스트 실패 | 이 논문의 결과 변수(해결=1)가 "개발자 테스트 통과"이므로 해결이 정답이 아닌 비율이 최종 결과 변수에 섞임. 두 연구가 같은 SWE-bench Verified 위 |
| [swe_agent](../../swe_agent/) | ACI, 린터 가드레일로 구문 오류 차단 | 이 논문 §8.2가 SWE-agent 논문 [67]의 "린터가 IndentationError를 막아 해결률 +3%"를 인용(우리가 그 수치를 재검증한 것은 아님) |
| [openhands](../../openhands/)(126) | CodeAct 이벤트 스트림 플랫폼 | 이 논문의 CodeAct 에이전트(표 1 4위, Claude 3.5 Sonnet) 제출이 OpenHands CodeAct 2.1이고, 공개 궤적이 우리 재계산에 쓰임(`03` §6) |
| [agentless](../../agentless/)(127) | 고정 3단계, 재현·회귀 테스트로 패치 필터 | 이 논문 §8.2가 "오류가 나는 패치를 필터링하는 두 단계"로 인용 |
| [agentdebug](../../agentdebug/)(18) | 단일 에이전트 실패 5모듈 17유형 분류, 200 궤적 | 단일 에이전트 분류의 직접 이웃. 이 논문 분류는 그 모듈(메모리·계획·행동·반성·시스템)을 구분하지 않음 |
| [validation_evidence](../../validation_evidence/)(374) | 에이전트의 자발적 검증 이벤트 3,730개에서 46.0%가 버그를 못 가름 | 이 논문의 A8("에이전트가 패치 품질을 잘못 판단")의 직접 증거 대응. 이 논문은 테스트 로그의 파싱·런타임 오류 비율만 보이고 검증 행동은 보지 않음 |
| [agentic_eval_randomness](../../agentic_eval_randomness/) | SWE-bench에서 같은 설정 반복 시 pass@1이 2.2–6.0%p 흔들림 | 이 논문은 에이전트당 단일 실행이라 표 3의 차이는 이 변동 안 |
| [mirage_bench](../../mirage_bench/), [xyeval](../../xyeval/) | 환각·틀린 제안 | 오류 이력 설정(MIRAGE 7종 중 하나)과 겹치는 "오류 이력이 있는 맥락" |

## 3. 분류 체계 대응표 (우리의 판단이며 저자 제시가 아닙니다)

대응은 정의 문장의 유사성이고 대부분 부분 대응입니다. 라벨 단위가 다릅니다.
- 이 논문: **궤적 안에서 관찰된 예외 줄**(한 궤적에 여럿, 예외 클래스 기준, 환경이 낸 증상).
- MAST: trace에 모드가 있는지(이진, 14개). TRAIL: span별 범주. AgentDebug: 근본 원인 단계의 모듈·유형.

| 이 논문의 소분류(표 5 번호) | 예 | TRAIL | MAST | AgentDebug | 비고 |
|---|---|---|---|---|---|
| I.A 의존성(1, 6) | ModuleNotFoundError, ImportError | Environment Setup Errors, Resource Not Found(시스템) | 대응 없음(MAS 밖 요인) | 환경·행동 | 에이전트의 실수가 아니라 환경 준비 문제일 수 있음 |
| I.B 파싱·컴파일(11, 12, 18, 19) | SyntaxError, IndentationError, Unicode*Error | Formatting Errors | 대응 없음 | 행동(형식) | SWE-agent 린터가 막는 종류 |
| I.C 타입·접근(2, 3, 7–9, 15, 21, 26, 30) | TypeError, AttributeError, NameError, KeyError | 대응 없음(가장 가까운 것은 Formatting Errors의 "코드 실행") | 3.3 검증 오류의 한 원인일 뿐 | 행동·계획 | 에이전트가 쓴 코드의 버그. 어떤 행동 분류에도 "코드 결함" 범주가 따로 없음 |
| I.D 운영·시스템(16, 20, 25) | FileNotFoundError, OSError, CalledProcessError | Resource Not Found, Timeout Issues, Service Errors | 대응 없음 | 시스템 | |
| I.E 제어 흐름(23) | RecursionError | 대응 없음 | 1.3 단계 반복(에이전트 루프) 아님. 에이전트가 쓴 코드의 재귀 | | 이름만 비슷한 경우에 주의 |
| II.A–II.D 도메인(4, 5, 10, 13, 14, 17, 22, 24, 27–29, 31, 32) | django DB 오류, FieldError, sphinx ExtensionError | 대응 없음(Poor Information Retrieval이 가장 가까움) | 대응 없음 | 계획·메모리(도메인 지식 부족) | 저장소 지식 부족. 이 논문은 "domain-specific knowledge 부족"으로 해석 |
| 표 6 재발(같은 줄 반복) | OSError 5/7 | Resource Abuse | 1.3 단계 반복 | 계획 | 두 분류가 "반복"을 에이전트 행동으로 정의. 이 논문은 같은 예외 줄이 되풀이된 것으로 정의 |
| 표 8 "오류 없는 assertion만"·"테스트 안 실행" | | (결과 수준) | 3.2·3.3 검증 | 반성 | 둘 다 최종 결과의 분해이지 행동 분류가 아님 |
| 표 8의 8 에이전트 "No Patch Generated" | | | 3.1 조기 종료(부분) | | |

읽는 법:
- 겹치는 부분은 시스템·형식 오류와 반복뿐이고, I.C와 II는 어느 행동 분류에도 자리가 없습니다. 두 분류를 사람이 같은 SWE-bench 궤적에 붙여 일치도를 잰 연구는 이 저장소에 없습니다.
- 이 논문의 범주는 **증상**(어떤 예외가 났나)이고 MAST·TRAIL·AgentDebug는 **행동·원인**(에이전트가 무엇을 잘못했나)입니다. 같은 증상(`TypeError`)이 다른 원인(잘못된 API 이해, 파일 읽기 누락, 환경 버전 불일치)에서 나올 수 있어서, 증상 빈도를 원인 분포로 읽을 수 없습니다.
- 그래서 이 분류를 "맞는 진단이 무엇인가"를 정의하는 범주 체계로 쓰기는 어렵습니다. 같은 예외 클래스에 서로 다른 원인이 대응하기 때문입니다.

## 4. 자료 표 (읽기만 했음, 확인일 2026-12-06)

| 자료 | 위치 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 PDF (v4) | arxiv.org/abs/2503.12374 | CC BY 4.0(abs 페이지), ACM 판도 CC BY 4.0(Crossref license) | 1.0 MB, 13쪽 |
| 저자 데이터·스크립트 | `figshare.com/s/bf7c3e656d1a57e1f50b` (비공개 공유 링크) | 미확인 | curl에 AWS WAF 챌린지(HTTP 202)가 걸려 받지 못함. figshare API로도 조회 안 됨 |
| 공식 코드 저장소 | 논문에 GitHub 링크 없음. `gh search repos`로 제목·내용 검색 결과 없음 | | 없음으로 처리 |
| 8개 에이전트의 해결 목록 | `SWE-bench/experiments` `evaluation/verified/<제출>/results/results.json` | 저장소 라이선스 표기 없음(`license: null`), 별 288, 마지막 push 2026-09-03 | 각 8–10 KB. 8개 모두 받음. 해결 수가 논문 표 3 분자와 8/8 일치 |
| 8개 에이전트의 궤적 | S3 `swe-bench-submissions/verified/<제출>/trajs/` (제출 `metadata.yaml`의 `assets.trajs`) | 저장소 라이선스 표기 없음 | 파일 수가 논문 표 2와 일치(500, 480, 500, 500, 499, 500+1, 500, 498). 크기: CodeAct 65 MB, Engine Labs 34, MarsCode 39, CodeShell 33, Devlo 63, Blackbox 170, Tools 117, W&B 426. 파일당 최대 11.8 MB. **data 합계 200 MB 한도로 CodeAct·Engine Labs·MarsCode·CodeShell 네 개(약 167 MB)만 받음** |
| SWE-bench 버그 보고 | SWE-bench 저장소 이슈 #342(astropy-8707 테스트 설정 실패), #484(Astropy·Requests 환경 수정) | | `gh search`로 제목만 확인, 본문 미확인 |
| 제출별 에이전트 | W&B Programmer: `20250117_wandb_programmer_o1_crosscheck5`, Blackbox: `20250110_blackboxai_agent_v1.1`, Devlo: `20241213_devlo`, CodeAct: `20241029_OpenHands-CodeAct-2.1-sonnet-20241022`, Engine Labs: `20241125_enginelabs`, MarsCode: `20241125_marscode-agent-dev`, Tools: `20241022_tools_claude-3-5-sonnet-updated`, CodeShell: `20250118_codeshellagent_gemini_2.0_flash_experimental` | | 표 1의 순위·날짜·기반 모델로 매칭. 표 1의 "Tools"는 Anthropic의 도구 스캐폴드 제출로 판단 |
