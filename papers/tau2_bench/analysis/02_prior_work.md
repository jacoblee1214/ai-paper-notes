# 02. 계보와 관련 연구

## 계보

| 단계 | 자료 | 이 논문과의 관계 |
|---|---|---|
| 과제 지향 대화와 사용자 시뮬레이션 | MultiWOZ, ABCD, 에이전다 기반 사용자 시뮬레이션(Schatzmann 외 2007), 평가 지표 조사(Pietquin·Hastie 2013), LLM 사용자 에이전트(Kazi 외 2024) | 사용자 시뮬레이터 신뢰도 문제의 원류(§2). 이 논문은 지침과 프롬프트가 아니라 **환경과 도구로 사용자를 제약**하는 쪽을 택함 |
| 대화형 도구 사용 벤치마크 | τ-bench(Yao 외 2024, arXiv:2406.12045, ICLR 2025), ToolSandbox, FlowBench, IntellAgent, APIGen-MT | τ-bench의 retail·airline을 그대로 이어받아 telecom을 더함. FlowBench는 워크플로 지식 주입, IntellAgent는 정책 그래프 기반 합성 테스트, APIGen-MT는 τ-bench용 데이터 생성(§2) |
| 형식화 | Dec-POMDP(Oliehoek·Amato 2016) | 이중 제어를 Dec-POMDP로 기술(§3.1). 에이전트·사용자의 비대칭이 핵심이라 순수 다중 에이전트(MultiAgentBench)와 구분(§2) |
| 이 논문 | τ²-Bench(2025-06) | 사용자 도구(이중 제어), 조합적 과제 생성, 시뮬레이터 신뢰도, no-user·oracle-plan 소거 |
| 이후 | 저장소의 `tau2-bench`가 **τ³-Bench**로 확장: airline·retail 과제 정정(2026-02, 블로그 `tau3-task-fixes`), 음성(full-duplex, v1.0.0 2026-03), 지식 검색 + banking 도메인(97과제, 698문서), 다국어, v2.0.0(2026-10, 채점 변경) | 논문의 수치와 현재 저장소의 점수는 비교할 수 없음(`03` §10, `04` 구조 절) |
| 이후 | τ-Bench Verified / SABER(Cuadron 외, arXiv:2512.07850, 블로그가 인용) | 정정의 다수가 여기서 옴(블로그). 이 폴더는 초록·블로그 수준으로만 읽음 |
| 이후 | Lost in Simulation(arXiv:2601.17087, ACL 2026 본회의) | **초록 수준만 확인.** τ-bench retail에서 LLM이 흉내 낸 사용자가 사람 사용자의 대리로 믿을 만하지 않다는 다국가 사용자 연구. 사용자 LLM에 따라 에이전트 성공률이 최대 9%p 변하고 난이도별로 과소·과대 추정하며 AAVE·인도 영어 사용자에게 더 나쁘다고 함(초록). 이 논문의 도구 제약 시뮬레이터가 **사람 사용자의 대리인지**는 이 연구의 범위(retail, 사용자 도구 없음) 밖이라 직접 답하지 않음 |

## 구성 요소별 출처

- **pass^k**: τ-bench §3(τ-bench 분석 `03` §1). 이 논문은 그대로 씀.
- **상태 비교 채점, 정책 문서, 도구 호출 에이전트**: τ-bench.
- **사용자 도구와 공유 환경**: 이 논문의 새 요소. 환경이 사용자의 관측과 행동 가능 범위를 정하므로 "사용자가 모르는 것을 지어내기"가 줄어든다는 가설(§4.3).
- **조합적 과제 생성**: 이 논문의 새 요소. 원자 부분과제(init, sol, assert)와 그룹 선택으로 정답성을 구성적으로 보증.
- **no-user, oracle plan 소거**: 이 논문의 설계(`no-user-op` 실행은 보고 없이 결과 파일에만 있음).

## 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `tau_bench/`(124) | 직접 선행. pass^k 정확식, 상태 채점의 무동작 통과 허점(항공 19/50), 시뮬레이터 오류율 40%/47%, 과제 정정 9/115. **이 논문 `03`은 같은 검산을 telecom에 확장하고 허점이 남았음을 확인** |
| `agentic_benchmark_checklist/`(ABC) | τ-bench의 "아무것도 안 한 에이전트가 통과" 사례를 먼저 보임. τ²에서도 retail·airline에 그대로이고 telecom에는 "상수 이관 정책 17.5%"로 변형되어 있음 |
| `agentic_eval_randomness/` | 같은 설정의 반복 변동 보고 권고. 이 논문의 온도 0 서술과 결과 파일의 불안정한 과제 31–38%가 같은 방향 |
| `agents_that_matter/` | 단순 기준선 요구. 상수 정책 기준선이 pass^k 표에 필요 |
| `upward_deception/` | 에이전트가 실패를 숨기고 성공을 단언. telecom의 8개 "사용자·에이전트 모두 해결됐다고 믿었으나 오라클 실패"(o4-mini)가 같은 계열의 작은 예 |
| `agentdebug/`, `mast/`, `who_and_when/` | 실패 분류·귀인. 이 논문 `03` §5의 실패 모양(포기와 이관)을 분류 체계에 넣을 때 참조 |
| `swe_agent/` 등 코딩 에이전트 | 이중 제어와 관련 없음(사용자 개입 없음) |


## GitHub·자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| `sierra-research/tau2-bench` | 공식 코드와 데이터, 리더보드(τ³) | MIT | 2,573 | 2026-12-01 | 커밋 `eb922f2`. 저장소 크기 455 MB. `data/tau2/results/final/`(논문 결과, 604 MB 중 50 MB 이하 25개 553 MB를 받음), `data/tau2/domains/`(과제), `web/leaderboard/public`(63.7 MB, 대부분 음성·다국어 제출이라 받지 않음) |
| `data/tau2/results/final/` | 논문 시점 궤적: gpt-4.1(telecom 8모드·정책 조합, airline, retail), o4-mini(같음), gpt-4.1-mini(airline, retail, telecom 51 MB), claude-3.7(airline, retail, telecom) | MIT(저장소) | | | 파일마다 과제 정의·시행별 보상·대화 전문 포함. README는 "논문 시점 과제이고 현재 검증을 통과하지 못하며 리더보드 제출이 아니다"라고 적음 |
| `web/leaderboard/public/blog/tau3-task-fixes.html` | 정정 설명 | | | | `data/`에 받아 텍스트로 읽음 |
| OpenReview `OC2z7iSQKa` | ICML 2026 | | | | 공식 목록에서 확인(README의 학회 표기) |
