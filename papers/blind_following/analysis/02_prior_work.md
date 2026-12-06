# 02. 계보와 관련 연구

## 1. 이 논문이 서 있는 자리

- **문제 설정:** 과제 목표는 명확하고 풀 수 있고, 에이전트가 시작 전에 받는 보조 안내(설명서, 시연, 검색된 예시, 이전 상호작용에서 얻은 지침)의 **충실도**를 바꿔 견고성을 잽니다. 안내를 만드는 쪽(AutoGuide, ExpeL, Agent Workflow Memory, RAP)이 아니라 **안내가 틀렸을 때의 소비 쪽**을 평가하는 벤치마크입니다. 첫 저자 Yao Fu와 Honglak Lee는 안내를 자동 생성하는 AutoGuide(Fu 외 2024)의 저자라서, 이 논문은 같은 계열의 "생성한 안내가 틀리면 어떻게 되나"의 평가판입니다(이 계보는 본문 §1 인용에서 읽은 것).
- **구성 요소의 출처:** 에이전트 틀은 ReAct, Plan-and-Solve, Reflexion(§3, 부록 D). 웹 환경은 WebArena(Zhou 외). 항해·요리·로그라이크는 직접 만든 Pygame 엔진(CUTERPG 팩 그래픽, 제3자 자산). 불완전 안내 유형은 항해(R2RIE-CE의 틀린 지시), 자율주행 대화(DOROTHIE), MINT의 "게으른 사용자 응답"과 같은 계열이며 논문의 표 5가 비교합니다.
- **시점의 차이:** MINT와 Reflexion은 시도 **후** 피드백이고, 이 논문은 시도 **전** 안내입니다(§2 Benchmarks 단락).

## 2. 논문이 인용한 가까운 연구와 이 저장소의 대응

| 논문이 든 것 | 논문의 서술 | 이 저장소 |
|---|---|---|
| Reflexion(Shinn 외 2023) | 자기 반성은 노이즈가 많은 피드백에서 취약, 외부 안내 결함에서는 "알아차리는 것이 필수" | `reflexion/` |
| ReAct, Plan-and-Solve | 기본 에이전트 | `react/` |
| MINT(Wang 외 2024a) | 게으른 사용자 응답과 유사한 모호 안내, 시도 후 피드백 | 없음 |
| LLM-Modulo(Kambhampati 외 2024) | 반성 한계 근거로 인용 | `llm_modulo/` |
| AI-LieDar(Su 외 2024) | 에이전트의 효용·진실성 상충 | 없음 |
| Voyager, BALROG, AgentBench, WebArena, ALFWorld, WebShop, ScienceWorld | 벤치마크 배경 | `tau_bench/`, `tau2_bench/`는 다른 환경 |

## 3. 구성 요소별 출처

- 맞는 안내 생성: 항해 BFS 계획기, 로그라이크 역추적 계획기(부록 C.1.2, C.3.6). 직접 구현이라 새 방법이라기보다 합성 환경 설계입니다.
- 틀린 안내: 프로그램 변조(±1)와 GPT-4o 재작성(부록 E). LLM 재작성의 환각을 "실제 LLM 생성 안내에서 흔한 오류"로 간주(부록 C.4.4)하고, 사람 정제판을 별도로 만들었다고 합니다.
- 통계: 시드 간 표준오차만. 정당화나 검정은 없음.

## 4. 이 저장소의 관련 분석과의 관계

README 인용 카드를 읽고 정리했습니다.

| 폴더 | 관계 |
|---|---|
| `xyeval/`(372) | 이 논문을 "가장 가까운 연구"로 지목한 쪽(`xyeval 02` §2). XYEval은 과제 시작 시 **사용자의 틀린 제안 한 문장**을 붙이고 팔은 통제/틀린 제안/방어였습니다. 이 논문은 **환경 생성기가 만든 맞는/틀린/없는 안내 격자**입니다. 둘 다 시작 전 자극입니다. 이 논문에는 맞는 안내 팔이 있고(XYEval에는 없음), XYEval은 사후 SWE 같은 실제 벤치마크에서 틀린 근본 원인을 넣었습니다 |
| `mirage_bench/`(373) | **다른 논문**(이름만 같음). MIRAGE-Bench는 SWE 이슈 스냅샷에 '틀릴 수 있음' 표지를 단 틀린 근본 원인 설명 한 팔을 넣고 다음 한 단계 채택을 LLM 판정으로 봄. 이 논문은 환경 상태로 성공을 정함 |
| `validation_evidence/`(374), `false_success_agents/`(369), `unfaithful_work_reports/`(371), `overclaim_bench/`(370) | 사후 보고·검증 변수를 다룸. 이 논문에는 해당 변수가 없음 |
| `agent_abstain/`(289) | 한 요소만 바꾼 짝 과제로 기권을 잼. 이 논문은 안내만 바꿈. 짝 구조를 문서화했는지가 차이(`agent_abstain`은 짝을 명시, 이 논문은 명시하지 않음) |
| `sherloc/`, `reskill/`, `agentdebug/`, `dover/`, `who_when_pro/` | 진단·귀인을 주입해 수리가 달라지는지 봄. 모두 **실패 뒤** 진단이고 맞는/틀린/없음 조작 없음(`sherloc`의 Shuffled 제외) |
| `verification_trap/` | 프롬프트의 거짓 전제 한 문장을 생성기·검증기가 함께 받으면 실패. 틀린 정보의 시작 전 주입이라는 점에서 이 논문과 닮았고 참 전제 팔이 없음 |
| `sycophancy/` | 사용자 의견 아첨의 일반 계보 |
| `upward_deception/`, `confidence_dichotomy/` | 에이전트의 자기 보고. 이 논문은 보고를 재지 않음 |
| `reflexion/`, `react/` | 이 논문이 쓴 기본 에이전트. Reflexion은 이 논문에서 ReAct의 최대 3회 시도판으로 작동(`03` §8) |
| `agentic_eval_randomness/`, `statistical_precipice/`, `eval_error_bars/`, `little_power/` | 단일 실행·표준오차만 있는 이 논문의 통계 점검 기준 |

## 5. 자료 표

| 항목 | 내용 | 확인일 |
|---|---|---|
| 논문 | ACL Anthology 2026.eacl-long.310, DOI 10.18653/v1/2026.eacl-long.310, 쪽 6591–6618, ISBN 979-8-89176-380-7 | 2026-12-06 |
| 라이선스 | Anthology 사이트 안내: 2016년 이후 자료는 **CC BY 4.0**. PDF에는 쪽 머리말 "(c)2026 Association for Computational Linguistics"뿐이고 저자 소속(Michigan, LG AI Research)의 회사 저작권 고지는 없음 | 2026-12-06 |
| arXiv | 없음(`ti:` 및 `abs:` 질의 0건) | 2026-12-06 |
| 공식 코드·데이터 | **찾지 못함.** 논문 부록 B: "채택 후 코드 전체를 MIT 라이선스로 공개". Anthology 첨부는 체크리스트뿐. `gh api search/repositories` 3개 질의(제목 전체, `MIRAGE-World`/`MIRAGE-Web`, 요리·항해·로그라이크 키워드)와 코드 검색 1개 질의에서 해당 저장소 0건. 저자 개인 계정 하나(yaof20)는 다른 사람의 저장소만 있음. mirage-bench 조직의 저장소는 373번(다른 논문) | 2026-12-06 |
| ARR 체크리스트 | 모든 항목이 비어 있음(라이선스, 통계, 인간 주석 항목 포함) | 2026-12-06 |
| 제3자 자산 | CUTERPG 팩(PixyMoon, itch.io)을 환경 그래픽에 사용. 그림 1, 2, 6에 들어 있음 | 본문 §2.4 |
