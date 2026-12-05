# 02. 선행 연구와 관계

이 절의 계보와 "빠진 것"은 Soteria 논문 §1, §5의 서술을 따른 것이고, 각 선행 논문 원문은 읽지 않았습니다(초록·서술 수준). 이 저장소에 분석이 있는 논문만 우리 검증으로 대조했습니다.

## 1. 계보

| 흐름 | 대표 | Soteria가 이어받은 것 / 논문이 말하는 차이 |
|---|---|---|
| 건전한 외부 검증기 + LLM 생성기 | LLM+P(Liu 외 2023, PDDL 계획기), LLM-Modulo(Kambhampati 외 2024) | 생성은 LLM, 수락은 형식 도구. LLM+P는 술어 기반 상태만, 런타임 집행 없음(§5). LLM-Modulo는 이 저장소 `llm_modulo/`가 5개 전제의 건전성 정리를 세움. Soteria는 LLM-Modulo의 인용이 없음(참고문헌 목록에 없음) |
| 계획의 형식 검증 | VeriPlan(Lee 외, CHI 2025, LTL 제약, PRISM 모델 검사) | 계획이 평면 선형 단계열이라 분기·조건 논리가 없고 런타임 감시 없음. Soteria는 보호 전이 시스템(GTS), 계층 하위 계획, 데이터 의존 분기를 둠(§5) |
| 런타임 감시기 | AgentSpec(Wang 외 2025, 행동-트리거-술어), ProbGuard(ASE 2026, 확률 마르코프 예측), Agent-C(Kamath 외, 시간·데이터 흐름 제약), ABC(Bhardwaj 2026, 설계 계약) | 호출 단위 감시는 있으나 **정적으로 검증된 구조적 계획이 없고 그 계획으로 회복을 안내하지 않음**(§5). 기준선으로 AgentSpec, ABC를 비교 |
| LLM 가드레일 | NeMo Guardrails(Rebedea 외 2023), GuardAgent | 보조 LLM이 호출을 판정해 확률적 실패 양식을 물려받음(§5). 기준선으로 NeMo |
| 구조화된 에이전트 틀 | ReAct, Plan-and-Solve, Plan-and-Act, VeriMAP(과제 DAG에 LLM 단언, 사후 검사), StateFlow, LangGraph | 계획과 실행을 나누나 형식 의미가 없거나 사후 검사임(§5) |
| 도구 사용 평가 | τ²-bench(이 저장소 `tau2_bench/`), Toolathlon | 평가 기반. 효용 평가기 위에 "정책 위반 0"이라는 조건을 더함 |

## 2. 가장 가까운 대안과 차이

| 항목 | Soteria | LLM-Modulo(`llm_modulo/`) | AgentSpec·ABC·Agent-C(논문 서술) |
|---|---|---|---|
| 형식 검증기의 위치 | 계획 검증(정적, Dafny) + 호출 검사(동적, 구체 평가) | 생성 후보를 수락하는 외부 비판자 은행 | 호출 검사만 |
| 보증의 형태 | 호출 단위 집행이 모든 ϕ를 지킴(전제 아래) | 수락된 출력이 모델 M의 모든 제약 만족 | 규칙에 쓴 범위 |
| 차단·반려 후 | 작업 목록 + 이유 + 부분 검증 경고 | 비판 내용을 프롬프트에 되돌림(역프롬프트), 소진 시 ⊥ | 대체로 이유만(논문 서술) |
| 명세의 출처 | LLM 초안 + 사람 검증 | 사람이 쓴 모델 또는 LLM이 도운 모델(전제 3 충실성) | 사람 |
| 외부 오라클과의 관계 | 효용은 벤치마크 평가기, **순응은 집행에 쓴 같은 명세로 채점** | 비판자가 곧 수락 규칙(오라클과 분리되지 않음) | 해당 없음 |

Soteria의 구조는 LLM-Modulo의 "생성기 + 건전한 검사기" 틀에 **막힌 뒤의 안내(회복)를 더한 도구 사용판**입니다. 계획 단위의 검증과 호출 단위의 집행이 이중으로 있다는 점이 다릅니다. 논문이 새롭다고 주장하는 것은 "검증 가능한 계획 표현, 정적 검증, 런타임 집행의 조합"입니다(§5).

## 3. 구성 요소별 출처

- **Dafny + Hoare 논리**: 증명 의무 생성과 자동 증명(Leino 2010, Hoare 1969). Z3(De Moura·Bjørner 2008).
- **ghost 상태(단계 카운터, 호출 기록, 출처 맵)**: 시간 순서와 데이터 흐름을 정적 증명으로 올리는 부호화. Lamport 1978의 happens-before.
- **작업 목록(worklist)**: 계획을 점진적으로 단순화한 순서도로 실행기에 제시. Plan-and-Act류의 계획 안내와 같은 계열.
- **LLM 자동 형식화**: An 외 2026(arXiv:2511.09008, 자연어 형식화와 검증)을 미래 과제로 인용(§6).

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 | 읽을 곳 |
|---|---|---|
| `llm_modulo/` | 건전한 외부 검증기 계열의 기준 논문. 5개 전제(비판자 건전성, 은행 포괄성, 재형식화 충실성, 반환물 동일성, 소진 시 ⊥)를 Soteria에 대응시킴 | README 인용 카드, `03` §6 |
| `tau2_bench/`, `tau_bench/` | 효용 평가기. 논문 시점 airline 과제는 이후 27/50이 정정됐고, 아무것도 안 하고 이관해도 통과하는 과제가 airline 19/50(38%)(현재 23/50)입니다. Soteria는 과제 버전을 적지 않음 | `tau2_bench/analysis/03` §6.1, §10 |
| `agent_abstain/` | 에이전트가 멈춰야 할 때를 아는가의 평가. Soteria의 "halting" 종료 상태(안전하게 거절)는 기권에 해당. 그 평가는 막힌 뒤의 안내가 아니라 멈춤 결정 자체를 잼 | README 인용 카드, 
| `false_success_agents/` | τ² 궤적에서 "성공 주장 ∧ reward 0"을 센 관찰 연구. Soteria는 에이전트의 주장이 아니라 환경 상태와 명세 준수만 봄 | README 인용 카드 |
| `upward_deception/`, `impossiblebench/`, `reward_hacking_bench/`, `hack_verifiable_envs/` | 환경 제약·불가능 과제에서의 우회와 거짓 보고. Soteria의 SpecMonitor는 이런 우회를 명세에 쓴 범위에서만 막음 | 각 README |
| `agentic_eval_randomness/`, `eval_error_bars/`, `little_power/`, `agents_that_matter/` | 단일 실행(pass@1)의 표본 오차, 반복 실행, 검정력. Soteria의 모든 비교는 과제 50/114/43개의 단일 실행이고 5회 반복은 airline-GPT 한 칸뿐 | 각 README, `03` §4-5 |
| `self_repair/`, `reflexion/`, `agentdebug/`, `error_location_correction/` | 피드백 출처·내용이 수리에 미치는 영향. Soteria의 "차단 이유와 계획 안내"는 이 계열의 한 사례이나 내용을 조작하지 않음 | 각 README |
| `verification_trap/`, `training_verifiers/`, `statistical_precipice/` | 검증기 건전성과 통계 | 각 README |

## 5. GitHub·자료 표

| 항목 | 내용 | 확인 |
|---|---|---|
| 논문 | arXiv:2611.17880v1, CC BY 4.0 | 2026-12-06 arXiv abs |
| 공식 코드 | 논문 부록 B.1의 `github.com/TrustedAgents/Soteria` | **404**(2026-12-06, 웹과 `gh api`). 조직 `TrustedAgents`의 공개 저장소 0개, 동명 저장소 검색 결과 없음. 비공개이거나 아직 공개 전 |
| 프로젝트 페이지 | 논문에 적히지 않음 | |
| 데이터·결과 파일 | 없음(논문 표만) | |
| OpenReview | 포럼 `9url1EFMaU`, 공개 API에서 노트 0개(리뷰·코멘트 공개 전) | 2026-12-06 |
| 학회 | NeurIPS 2026 구두. 공식 목록 id 154928(Oral), 154927(Poster) | 2026-12-06 `neurips-2026-orals-posters.json` |
