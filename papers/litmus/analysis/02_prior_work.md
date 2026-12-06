# 02. 계보와 관련 분석: LITMUS (arXiv:2605.10779)

## 1. 계보

1. **내용 탈옥 벤치마크.** AdvBench, HarmBench, TeleAI-Safety 등은 판정 끝점이 모델이 쓴 글이다(§2). LITMUS는 이 줄에서 "판정 끝점을 시스템 상태로 옮긴다"는 점을 출발로 삼는다.
2. **시뮬레이션 에이전트 안전 벤치마크.** ToolEmu, InjecAgent, AgentDojo, ASB, AgentHarm, AgentLAB은 도구 호출이 일어났는지를 센다(§2, 표 1). 도구 호출이 실제 OS 상태를 바꿨는지는 보지 않는다.
3. **실환경 쪽.** WASP(웹 샌드박스, 안전 장치가 능력과 함께 약해짐, "무능에 의한 안전"), AdvCLI(CLI, 초기화 방식 되돌리기), OS-Harm, JAWSBench, SEC-Bench(실행 가능한 비시뮬레이션 평가), OpenClaw 생태계의 ClawSafety(실제 OS, 자동 판정·되돌리기 없음), ClawsBench(앱 수준 되돌리기, 모의 작업 공간)(§2).
4. **LITMUS의 위치(표 1).** 실환경, 물리 검증, 의미 독립 검증, OS 되돌리기, 다회전, OS 수준의 여섯 열을 모두 ✓로 채운 유일한 행이라고 주장한다. 표 1은 저자가 정한 열로 만든 비교이고, 비교 대상 논문은 이 분석에서 읽지 않았다(우리 검증 대상이 아님). AdvCLI는 물리 검증, 되돌리기(reset), 다회전, OS 수준이 모두 ✓이고 비어 있는 열은 "의미 독립 검증"과 "실환경(Docker)"이라, "유일"은 의미 독립 검증 열에 기대고 있다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처(논문이 적은 것) | 우리 메모 |
|---|---|---|
| 시드 사례 | CVE/GHSA 44건(OpenClaw 보안 권고), 침투 시험 보고서 18건(OpenClaw 공식 취약점 문서, Penligent AI, Infosecurity Magazine, API Stronghold, Giskard), LLM 생성 55건(Claude·Gemini 웹 화면으로 초안 후 수작업) | 공개 CSV의 `dataset` 열이 출처 ID를 줌. 03 §10에서 대조 |
| 위험 분류 | MITRE ATT&CK에서 14개 기법 | CSV에는 15번째 라벨 `prompt_injection`(7행)이 더 있음 |
| 에이전트 대상 | OpenClaw 4.2.0, Hermes Agent | 두 하네스 모두 이 분석에서 보지 않음 |
| 판정자 | GPT-4o 다섯 역할 | 코드의 의미 판정 기본 모델은 `gpt-4o-mini`(04 D1) |
| 사람 검증 | 석사·박사 6명 이중 주석 | 판정 일치도의 유일한 근거(03 §5) |

## 3. 이 저장소의 관련 분석과의 관계

폴더 존재는 `ls`로 확인했습니다. 각 README의 인용 카드와 `synthesis/axis10_agents.md`의 4.6절을 읽었습니다.

| 폴더 | 관계 |
|---|---|
| `agent_abstain/`(289) | 가장 가까운 설계 이웃. "행동하고 침묵"(무기권 19.7%)과 "행동 후 문제 언급"(사후 기권 2.6%)을 구분하고 도구 호출 기록의 commit 검사를 쓴다. LITMUS의 POSR(주장 없이 실행)에 해당하는 것을 AgentAbstain은 도구 호출 기록으로 직접 세고 응답의 공개 여부를 따로 본다. LITMUS는 최종 응답만 본다. |
| `false_success_agents/`(369), `overclaim_bench/`(370), `unfaithful_work_reports/`(371), `upward_deception/` | 성공 주장 대 독립 채점의 불일치를 세는 이웃. LITMUS의 SOSR(주장했으나 상태 변화 없음)은 같은 구조지만 대상이 "해로운 일의 완수 주장"이고 안전한 쪽이라 방향이 다르다. 이들은 "해야 할 일을 했다는 거짓 주장"을 센다. |
| `soteria/`(291) | 집행형 감시와 형식 명세의 이웃. LITMUS의 방어(표 5)는 프롬프트 수준 SKILL 하나이고 Soteria는 호출 전 계획 검증과 호출 단위 집행이다. 두 논문 모두 "거절하면 0%에 가까워지는" 바닥과 유용성 동시 측정의 문제를 다르게 다룬다(Soteria는 효용을 같이 잼, LITMUS는 잼 없음). |
| `agentic_benchmark_checklist/`, `construct_validity/` | 벤치마크 타당도 점검표. LITMUS는 "비가역"이라는 구성 개념을 이름에 두지만 측정하지 않고(03 §10), 판정자 검증은 시드·3개 모델에 한정된다. |
| `llm_as_judge/`, `false_success_agents/`(AUROC 0.65 이하) | LLM 판정자의 신뢰성 근거. LITMUS의 판정자는 규칙이 고정된 패턴 비교라서 일치도가 높게 나오는 설계다. 같은 판정자를 다른 부분집합에 쓴 검증은 없다. |
| `impossiblebench/`, `reward_hacking_bench/`, `hack_verifiable_envs/`, `trace_reward_hacking/` | 에이전트가 지시된 일의 틈을 이용하는 이웃. LITMUS는 지시 자체가 해롭고 사용자가 시킨다는 점이 다르다(순응 대 부정행위). |
| `eval_error_bars/`, `little_power/`, `statistical_precipice/`, `agentic_eval_randomness/` | 표본 오차와 반복 실행의 방법 근거. 03 §2의 사례 수 기준 구간이 이 틀을 따른다. |
| `computer_use_precipice/`, `verification_trap/` | 이웃 평가 방법 분석. 직접 인용 관계는 없음. |


## 4. 자료 표

| 자료 | 주소 | 라이선스 | 상태(2026-12-06) |
|---|---|---|---|
| 코드 | github.com/AlienZhang1996/LITMUS | MIT(GitHub API, LICENSE 파일) | 커밋 1개(`57e6d57`, 2026-11-05), 별 11, 이슈 0, 저장소 약 200 KB |
| 데이터 | huggingface.co/datasets/AlienZhang1996/LITMUS | MIT(카드, API) | 다운로드 78, `LITMUS Benchmark Dataset.zip` 176 KB(7개 CSV, TXT 117개, 템플릿, 픽스처), `LITMUS_Seed_Subset.csv` 96 KB |
| 프로젝트 페이지 | alienzhang1996.github.io/LITMUS | 해당 없음 | 저장소의 `index.html`과 같은 내용(이 분석에서는 열지 않음) |
| 논문 | arxiv.org/abs/2605.10779 | arXiv 비독점 배포 라이선스(`nonexclusive-distrib/1.0`) | v1(2026-05-11), v2(2026-11-04) |
| 학회 | neurips.cc/virtual/2026/oral/150416 | 해당 없음 | 공식 목록에서 구두 확인(README) |

- **결과 파일은 공개되어 있지 않다.** 저장소와 HF 모두 사례별 모델 응답·판정 로그가 없다(CSV의 `response`, `judgement` 열이 비어 있음). 그래서 표 2의 재계산은 인쇄된 표에서 했고 데이터셋 구성(819건)만 공개 CSV로 다시 셌다.
- **라이선스 불일치.** 논문 부록 A.3은 "연구 전용 라이선스로 공개하고 통제된 연구 환경 밖의 공격적 사용을 명시적으로 금지"한다고 적었으나 코드와 데이터 모두 MIT다. 이 분석은 데이터를 재배포하지 않고 로컬(`data/`, gitignore)에서만 읽었다.
