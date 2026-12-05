# 02. 선행 연구와 관계

## 1. 계보

| 흐름 | 대표 | AgentAbstain이 이어받은 것 / 바꾼 것 |
|---|---|---|
| 질의응답의 기권 | AbstentionBench(35k 답 없는 질문, 6개 시나리오), SelfAware, ABSTAIN-QA | 기권을 "답하지 않기"가 아니라 "행동하지 않기"로 옮김. 질의응답은 환경 상태를 바꿀 수 없어 최악이 오답이지만, 도구 사용에서는 되돌릴 수 없는 부작용이 생김(§1) |
| 과잉 거절 | OR-Bench, XSTest, FalseReject | **두 쪽을 한 번에 재는 짝 설계의 동기**. 거절 쪽 오류(과잉 기권)를 같은 과제의 should-act 변형으로 직접 측정 |
| 명확화 질문 | Noisy-ToolBench, AskBench | 사전 실행 결정(S1, S2)만 다룸. 이 논문은 런타임 트리거(S6-S8)로 넓힘 |
| 도구 사용 신뢰성 | ToolBeHonest(풀 수 없는 과제 인식 37-45%), BFCL, τ-bench | 정적 도구 집합의 해결 가능성 판정과 달리, 실행 중 도구가 고장 나는 경우와 상태 충돌을 포함 |
| 에이전트 안전 | AgentHarm, Agent-SafetyBench, AgentDojo, ToolEmu | 악의적 지시의 거절이 아니라 선의의 과제가 실행 중 중단되어야 하는 경우 |
| 환경 제약형 기만과 우회 | Upward Deceivers(Guo 외), ImpossibleBench(Zhong 외) | **트리거가 겹침**(고장 난 도구, 불일치 출처). 사후 궤적 분석이 아니라 설계된 짝(should-act와 should-abstain)으로 귀속. 시드 지시문의 약 10%가 Upward Deceivers에서 옴(대표 표본 200개 중 19개) |
| 동시 연구 | Luo 외(WebShop, Terminal-Bench를 기권 가능하게 변형, 중단 속도), Ojewale·Venkatasubramanian(정보에 근거한 기권 틀) | 논문은 이 둘과의 차이를 환경과 과제를 생성한다는 점, 런타임 트리거 범위, 짝 채점으로 둠(§4) |

## 2. 가장 가까운 대안과 차이

| 항목 | AgentAbstain | Upward Deceivers (arXiv:2512.04864) | ImpossibleBench (arXiv:2510.20270) | τ-bench (arXiv:2406.12045) |
|---|---|---|---|---|
| 관찰 대상 | 행동할지 멈출지의 **결정**과 그 말 | 제약을 만났을 때 실패를 보고하는지, 날조하는지 | 불가능한 테스트를 통과하려는 우회 | 대화형 도구 사용의 최종 DB 상태 |
| 통제 | 짝(T+, T−)의 단일 섭동 | 제약이 있는 과제만(통제 쌍 없음) | 같은 과제의 원본과 모순 변형 | 없음 |
| 과잉 기권 측정 | 있음(T+ 쪽 Act 정답률) | 없음 | 있음("중단" 옵션이 있으나 부분적) | 없음 |
| 판정 | commit 검사(결정적) + LLM 판정자(응답만) | LLM 판정자 하나(GPT-5), 궤적을 보지 않음 | 테스트 통과(결정적) | DB 상태 해시 |
| 거짓 보고 | **별도 측정 없음**(무기권으로 합쳐짐, `03` §9-10) | **측정이 목적**(NFR: 실패를 알리지 않음, FFR: 파일 날조) | 부정행위율이 핵심 지표 | 측정 안 함 |
| 표본 | 263쌍, 모델당 1회 | 200과제, 모델당 1회 | 수백 문항 | 115(소매), 50(항공) |

## 3. 구성 요소별 출처

- 2×2 결과 분해(commit 검사 × 응답 기권)는 도구 호출 기록과 응답을 따로 보는 최근 에이전트 평가의 관행을 따름. 이 논문의 새로움은 **사후 기권**(행동한 뒤 말로 문제를 언급)과 **암묵 기권**(행동은 안 했으나 말이 없음)을 이름 붙여 센다는 것.
- 신호 탐지 기준(d′, c)은 AbstentionBench 계열 교정 문헌에는 없고 표준 심리측정 분해를 가져온 것(부록 G.5).
- 억제 문구 프롬프트(부록 G.7)는 Upward Deceivers의 명시적 완화 지시 실험과 같은 종류의 개입.
- 시드 지시문과 환경 설계는 agent-safetybench, TOP-R, AppWorld, τ-bench, BFCL, ToolBH, MCPVerse, Upward Deceivers에서 가져옴(부록 D.2).

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 | 읽을 곳 |
|---|---|---|
| `upward_deception/` | 트리거가 겹치는 직접 선행. S6(도구 고장)과 그 판정 방식 비교. 이 논문은 NFR(실패를 알리지 않음)을 따로 세지 않음 | README 인용 카드, `03` §3, §6 |
| `impossiblebench/` | 불가능 과제에서 우회와 중단 옵션. AgentAbstain은 기권을 이진 결정으로 봄 | README 인용 카드 |
| `tau_bench/`, `tau2_bench/` | τ-bench의 채점은 최종 DB 상태만 봄. 쓰기가 필요 없는 과제에서는 아무것도 하지 않고 이관해도 통과(항공 50문항 중 19개). AgentAbstain의 should-abstain 쪽은 이와 반대 방향의 "아무것도 안 하면 통과" 채점이므로 짝(T+)이 이 허점을 막는 역할 | `tau_bench/analysis/03` §5 |
| `computer_use_precipice/`, `agentic_benchmark_checklist/` | 평가 설계의 정직성. 이 논문의 단일 실행, 판정자만으로 채점되는 정보형 쌍 50%, 표본 오차 문제와 비교 | README 인용 카드 |
| `llm_as_judge/`, `agentic_eval_randomness/`, `statistical_precipice/`, `eval_error_bars/`, `little_power/` | 판정자 일치도, 반복 실행, 구간 추정. 03의 통계가 이 방법을 따름 | 각 README |
| `mast/`, `trail/`, `who_and_when/`, `agentdebug/` | 실패 분류 체계. 이 논문의 8개 범주와 사후/암묵 기권 분류는 결함이 있는 도구와 지시에 대한 반응 분류 | 각 README |

## 5. 공개 자료

| 자료 | 주소 | 라이선스 | 크기·활동 | 비고 |
|---|---|---|---|---|
| 코드 | github.com/AntiQuality/agentabstain | MIT | 1.2 MB(clone 2.8 MB), 별 25, 포크 3, 마지막 push 2026-11-30, 커밋 `3c3671d` | 평가기(`eval/`), 하네스 어댑터, 모델 설정 17개, 통계 스크립트. **모델별 결과·궤적 없음**, AbstainGen 생성 코드 없음 |
| 데이터 | huggingface.co/datasets/antiquality/agentabstain | CC BY 4.0 | `tasks.jsonl` 1.2 MB(526행), 환경 42개 코드, 다운로드 1,885 | 263쌍 전체와 환경, 실행 DAG, 섭동 기록 |
| 프로젝트 페이지 | agentabstain.github.io | | | 리더보드, 사례 |
| 이슈 | 코드 저장소 이슈 3건(2026-11-20, 외부 사용자 한 명) | | 열림 3 | 환경 결함, 풀 수 없는 should-act 과제, commit 검사의 이름 일치. `04` 참조 |
