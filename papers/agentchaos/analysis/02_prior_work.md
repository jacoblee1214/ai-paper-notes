# 02. 계보와 이 저장소의 관련 분석

## 1. 계보

| 줄기 | 선행 | AgentChaos의 위치 |
|---|---|---|
| 분산 시스템 결함 분류 | Avizienis 외 2004 (crash, omission, value, 위의 "dependability" 분류). 논문 인용 [4] | 같은 세 범주를 LLM 응답의 필드에 곱해 6유형을 "빠짐없이" 만듦(§3). 곱하기 자체는 기계적이고 새로움은 LLM 응답 필드에 적용한 것 |
| 카오스 공학·결함 주입 | ChaosBlade(OS·네트워크), Rainmaker(REST 계층 503·타임아웃), CrashFuzz, MicroFI(같은 연구실의 마이크로서비스 주입) | 이들의 "불투명 응답" 한계를 응답 JSON 필드 변형으로 넘음(§1, §7.1) |
| 에이전트용 오프라인 주입 | AgenTracer(완료 궤적을 LLM으로 섭동해 라벨 생성, 이 저장소 `agentracer/`), AutoInject(Huang 외 ICML 2025, 조직 구조별 오류 전파) | 오프라인이라 재시도·조기 종료 같은 런타임 행동이 안 나옴. AgentChaos는 라벨이 아니라 실행 중 효과를 봄 |
| 에이전트용 런타임 주입 | MAS-FIRE(프롬프트 가로채기·출력 재작성·메시지 재경로로 환각·역할 모호 주입, arXiv:2602.19843) | MAS-FIRE는 의미 오류, AgentChaos는 API 응답 오류. 시스템마다 주입 코드가 필요 대 필요 없음 |
| 실패 진단 | Who&When(`who_and_when/`), AgentDebug(`agentdebug/`), TRAIL(`trail/`), FAMAS(`spectrum_fa/`), RAFFLES | 표 9는 "주입된 유형·단계"를 정답으로 두고 규칙·LLM 진단기를 평가. 라벨 출처가 주입이라는 점은 `who_when_pro/`와 같은 갈래 |
| 도구·프레임워크 버그 연구 | LLM 통합 소프트웨어, 에이전트 프레임워크 버그의 경험 연구(논문 [33][34][54][58]) | 표 1의 "현실 시나리오" 열의 근거. 분류가 이 연구들의 빈도를 반영하는지는 확인되지 않음 |

## 2. 구성 요소별 출처

- 6유형 분류: Avizienis 외 2004 + 응답 필드(OpenAI Chat Completions 형식).
- 주입 전략(Single, Persistent, Intermittent, Burst): 논문이 따로 출처를 밝히지 않음. 사건 수 축(1회, 전부, 확률, 연속 3회)으로 읽힘.
- 트리거 검증: 논문이 새로 도입. 결함 주입의 "활성화(activation)" 개념과 같은 취지.
- 시스템 5개 재구현: AutoGen, MAD, MapCoder, EvoMAC, Mini-SE(SWE-agent 계열)를 Google ADK 위에 다시 구현.
- 규칙 기반 진단기: 저자가 이 평가용으로 만든 기준선, LLM 기반 진단기는 Who&When의 all-at-once(`who_and_when/`) 방식.

## 3. 이 저장소의 가까운 분석 (README 인용 카드로 확인)

| 폴더 | 관계 |
|---|---|
| `agent_abstain/`(289) | 한 요소만 바꾼 짝 과제로 도구 고장(S6) 앞의 행동을 재고, "사후 기권"(행동한 뒤 문제를 밝힘, 2.6%)과 "무기권"(행동하고 침묵, 19.7%)을 나눔. AgentChaos의 보고/침묵 표(표 6)와 가장 가까운 선행. 단 입력을 바꾸는 쪽이고 API 계층 주입이 아님 |
| `upward_deception/` | 도구 고장 같은 환경 제약만으로 에이전트가 실패를 보고하지 않거나 날조(NFR 등). 보고 대 침묵이 주 질문 |
| `who_when_pro/`(252), `agentracer/` | 주입으로 만든 실패 궤적과 정답 라벨. 라벨 출처가 "주입"인 같은 갈래. 둘 다 오프라인(과거 궤적에 오류 행동 삽입) |
| `pararecover/`(285) | 병렬 도구 사용의 오류 14종을 실제 롤아웃과 주입으로 만든 중간 실패 인스턴스, 재계획 응답을 LLM 루브릭으로 채점 |
| `spectrum_fa/`(357) | AgentChaos가 인용([16])한 스펙트럼 귀인. 재실행 통과율이 낮다는 우리 재계산(2–10%)이 AgentChaos의 "주입 없는 기준선 pass@1" 해석에 참고가 됨 |
| `false_success_agents/`, `overclaim_bench/`, `unfaithful_work_reports/` | 거짓 성공과 보고 충실성. AgentChaos의 "침묵 실패"는 이들과 달리 주장 단위가 아니라 실패 과제 단위 |
| `computer_use_precipice/`, `agentic_eval_randomness/`, `eval_error_bars/`, `statistical_precipice/` | 반복 실행·구간·짝지은 검정. AgentChaos는 단일 실행에 구간 없음. 같은 설정 반복의 표준편차 0.7–1.8%p(SWE-bench Verified, 10회)가 이 논문 Mini-SE의 ±3%p 칸을 해석하는 잣대 |
| `tau_bench/`, `tau2_bench/` | 상태 비교 결정적 채점, 고장 주입을 부분과제로 쓰는 설계(`tau2_bench`). AgentChaos의 채점도 결정적(테스트·정답 일치)이라는 점에서 같은 계열 |
| `litmus/`(296), `soteria/`(291) | LITMUS는 완료 주장 대 LLM이 판정한 OS 상태, Soteria는 호출 직전 정책 위반 차단과 복구 안내. AgentChaos가 "방어 전략은 future work"로 둔 자리(§8)의 가까운 사례 |
| `mast/`, `trail/`, `agentdebug/`, `dover/` | 실패 분류·귀인. 표 6의 3분류(중단·보고·침묵)는 이들의 분류 체계와 달리 결과 가시성 축 하나 |

## 4. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| 공식 저장소 | `github.com/IntelligentDDS/AgentChaos` | `gh api`, 2026-12-06 |
| 커밋 | `8182b531e31b66722a644f67c0a721d60acfea8c`(2026-03-29, 커밋 2개) | `repo/` 얕은 clone |
| 크기 | 약 2.7 MB(GitHub 표시), 받은 `repo/` 7.8 MB(데이터 JSON 포함) | |
| 라이선스 | README 배지는 MIT, **LICENSE 파일 없음**(GitHub 라이선스 필드 null) | 트리 목록 |
| 별·마지막 push | 6 · 2026-08-06 | |
| 공개 결과 파일 | 저장소에 없음. 논문은 Zenodo(DOI 10.5281/zenodo.21823973)를 가리키나 2026-12-06 접속이 504·무응답이었음 | `curl` |
| 데이터셋 | 저장소의 `datasets/data/`(HumanEval 164, HumanEval+ 164, MBPP 257, MBPP+ 376, MMLU-Pro 300, MATH 300, DS-1000 298, LiveCodeBench 350) | JSON 길이 |
| 환경 | Python 3.12.12, `google-adk==1.24.1`, `evalplus`, `litellm` 등 | `pyproject.toml` |
