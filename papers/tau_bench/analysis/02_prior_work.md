# 02. 계보와 관련 분석: τ-bench

## 1. 계보

| 줄기 | 선행 | τ-bench가 가져간 것과 바꾼 것 |
|---|---|---|
| 도구 사용·함수 호출 벤치마크 | BFCL, ToolBench, MetaTool, ToolEmu (논문 §2) | 이들은 사용자와의 단일 턴 지시만 다룬다고 구분하고(§2), 다회전 대화에서 정보·승인을 모으는 설정을 넣었습니다 |
| 과제 지향 대화(TOD) | MultiWOZ, ABCD, 데이터플로 합성, 규칙 기반·아젠다 기반 사용자 시뮬레이터 | 정적 말뭉치·규칙 기반 시뮬레이터 대신 LM이 사용자를 흉내 내고, 정답을 대화가 아니라 DB 최종 상태로 둡니다 |
| 에이전트 벤치마크 | WebShop, WebArena, SWE-bench, AgentBench | 모든 정보를 처음에 주는 설정과 달리 사용자가 정보를 조금씩 줍니다. SWE-bench의 단위 테스트처럼 객관 채점을 DB 해시로 옮겼습니다 |
| LM 사용자 시뮬레이션 | Generative Agents, ChatShop, USimAgent, 대화형 추천 시뮬레이터 연구 | 기존 연구는 시뮬레이션 자체를 보이는 데 그쳤고, 이 논문은 신뢰성 평가에 쓴다고 주장합니다(§2) |
| 반복 시행 지표 | pass@k (Codex 논문, 논문 참고문헌 [5]) | k번 모두 성공하는 pass^k를 대칭으로 정의하고 같은 조합 추정량 형태를 씁니다(§3) |

구성 요소 출처: ReAct 텍스트형 에이전트(Yao 등), Reflexion은 "실제 에이전트는 한 번 기회뿐"이라 제외(§5), 계획 방법(Tree of Thoughts)도 실시간 부적합이라 제외(§5).

## 2. 이후 문헌 (이 논문을 고치거나 이어 간 것)

| 문헌 | 이 논문과의 관계 | 이 분석에서 읽은 범위 |
|---|---|---|
| τ²-Bench (arXiv:2506.07982) | 같은 저자 그룹. 사용자도 도구를 쓰는 이중 제어 도메인(통신) 추가, 구조화된 과제 메타데이터, **retail·airline 과제 재검증판**, 사용자 시뮬레이터 오류율 주석(표 2) | 초록, §3.3, §4.2–4.3, 부록 B·E를 원문 텍스트로 읽음. 과제 파일(retail 114, airline 50)은 내려받아 τ-bench 과제와 대조(`03` §8) |
| τ³-Bench (τ²-bench 저장소) | τ-bench 저장소 README가 "이 저장소의 과제는 갱신되지 않았다, τ³를 쓰라"고 경고합니다. banking·voice 추가, retail·airline 과제 수정 | 저장소 README와 CHANGELOG 요약만 읽음 |
| Lost in Simulation (arXiv:2601.17087, ACL 2026 본회의, reading_list 학회 보충) | τ-bench retail에서 LLM 시뮬레이션 사용자가 실제 사람의 대리로 믿을 만한가를 미국·인도·케냐·나이지리아 참가자로 비교한 사용자 연구 | **초록만** 읽음(arXiv API) |
| IntellAgent, FlowBench (τ²-bench §2가 언급) | τ-bench를 확장하는 시뮬레이션·흐름 기반 벤치마크 | τ²-bench §2의 한 줄 소개만 |

## 3. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `agentic_benchmark_checklist/`(ABC) | **같은 허점을 이미 보였습니다.** 아무것도 안 하는 에이전트가 항공 과제의 38%(19/50)를 통과합니다. 이 분석의 `03` §5가 같은 수를 독립적으로 재현했고, 여기서 pass^k 분해(`03` §5.2)와 공개 궤적 대조를 더했습니다 |
| `agentic_eval_randomness/` | 같은 설정을 10회 돌릴 때의 분산과 온도 0이 결정적이지 않다는 결과. 이 논문의 "에이전트 온도 0, 사용자 온도 1"이 분산의 어느 쪽을 건드리는지(`03` §7)에 연결됩니다 |
| `agents_that_matter/` | 에이전트 평가에서 재시도·반복, 비용, 과제 단위 짝지은 비교. pass^k의 k를 반복 횟수 n과 구분하는 이유와 같은 맥락입니다 |
| `self_consistency/`(103) | 반복 표집의 정확식(답 분포가 주어졌을 때 표본 m개 다수결의 정답 확률). pass^k와 pass@k는 같은 이항 모형에서 "모두 성공"과 "하나 이상 성공"이라는 양 끝 사건이고, 다수결은 그 사이입니다(`03` §1.4) |
| `eval_error_bars/`, `statistical_precipice/` | 문항 단위 군집 표준오차와 구간 추정. 이 분석의 과제 부트스트랩이 같은 방식입니다 |
| `upward_deception/` | 도구가 고장 나도 성공을 보고하는 에이전트. τ-bench는 성공 보고의 참·거짓을 채점하지 않으므로 상보적입니다(`03` §5) |
| `cannot_self_correct/`, `self_correction_survey/`, `critic/`, `reflexion/` | 같은 묶음의 자기 수정 문헌. τ-bench는 "한 번 기회만 있는 사용자 대면 에이전트"라서 Reflexion류 반복 수정을 제외했다는 점에서 경계가 갈립니다(§5) |
| `swebench_solved_issues/`, `impossiblebench/` | 상태·테스트 기반 채점의 허점(통과하지만 틀림 또는 통과할 수 없는 과제)을 다룹니다. τ-bench의 DB 해시 채점과 같은 부류의 감사입니다 |
| `tau2_bench/`(125) | 같은 묶음에서 진행 중이라 이 분석은 τ²-bench의 과제 파일과 논문만 읽었고 그 폴더는 참조하지 않았습니다 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 규모 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2406.12045 | CC BY 4.0 | v1 한 판, 663 KB | ICLR 2025 포스터 (OpenReview `roNSXZpUDN`) |
| 공식 코드 | github.com/sierra-research/tau-bench | MIT | 별 1,520, 포크 225, 열린 이슈 58 (조회일 2026-12-05) | 커밋 `59a200c`(2026-03-18)가 마지막 push. 저장소 크기 6 MB, 작업 트리 65 MB(대부분 궤적 파일) |
| 공개 궤적 | `historical_trajectories/` | 코드와 같음 | 4개 파일 합계 52.4 MB(4.1, 10.8, 10.9, 26.5 MB) | gpt-4o(n=4)와 sonnet-3.5-new(n=8)의 retail·airline. 모두 50 MB 이하라 `data/`에 받음 |
| 과제 분할 | `envs/retail/tasks_{train,dev,test}.py` | 코드와 같음 | train 500, dev 20, test 115 | 논문의 115는 test. 학습용 train이 별도로 있음 |
| τ²-bench | github.com/sierra-research/tau2-bench | MIT | 별 2,572, 포크 684, 마지막 push 2026-12-01 | 수정된 retail 114, airline 50 과제. 작업 저장소 455 MB라 과제 JSON 두 개(346 KB, 155 KB)만 받음 |
