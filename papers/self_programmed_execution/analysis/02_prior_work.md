# Self-Programmed Execution: 계보, 가까운 대안, 이 저장소의 관련 분석

## 1. 계보 (논문 §1, §5, 부록 B.3 기준)

| 구성 요소 | 출처(논문의 인용) | SPE와의 관계 |
|---|---|---|
| 하네스가 턴 전이를 정하는 루프 | ReAct (Yao 외 2023) | 논문이 반례로 세우는 "고정 정책" 원형(그림 1a). 모델은 행동 선택과 종료 선택만 함 |
| 모델이 쓴 코드를 실행 | PAL, Program-of-Thoughts, CodeAct (Gao 외 2023, Chen 외 2023, Wang 외 2024b) | 코드를 도구 호출 기판으로 쓰지만 외부 에이전트 루프가 남음 |
| 재귀 언어 모델 RLM (Zhang, Kraska, Khattab 2026, arXiv:2512.24601) | 논문이 "가장 가까운 기존 시스템"으로 꼽음 | 모델 코드가 REPL에서 하위 에이전트를 재귀 호출하지만, 그 코드가 끝나면 **하네스가 다음 메인 턴을 발행**(그림 1b). SPE는 이 바깥 루프를 없앰 |
| 부분 자기 오케스트레이션 | MemGPT, MemAct, FoldGRPO, Sculptor, AgentFold(컨텍스트 관리), Conductor, Kimi K2.6(위임), Context Language Models(동시 연구) | 컨텍스트 가지치기·위임 같은 기능을 도구로 주되 나머지 정책은 고정. SPE의 `prune`, `!peek`가 선행으로 인정받는 쪽 |
| 자기 진화 하네스 | Voyager, DSPy, EnCompass, STOP, ADAS, AFlow | 정책을 **최적화**하는 바깥 루프. SPE는 정책을 모델의 행동 공간에 넣음 |
| 자기 참조 시스템 | Lisp(McCarthy 1960), 3-Lisp(Smith 1984), Gödel machine(Schmidhuber 2007) | 형식 언어 쪽 계보. 해석기가 외부에 있다는 점이 3-Lisp와 다름(§5) |
| 형식 도구 | Felleisen & Flatt의 ISWIM 평가 문맥, 정제 사상(Abadi & Lamport 1991) | 부록 A의 증명 도구 |
| 컨텍스트·하네스 공학 | Horthy 2025, Anthropic 응용 AI팀 2025, Lopopolo 2026 | 동기: 사람이 하는 오케스트레이션 공학을 자동화 |

논문의 포지셔닝: "정책을 고치는 방법"(최적화)이 아니라 "누가 정책을 쓰는가"(책임의 위치)를 바꾼다. 평가의 비교군은 같은 모델의 Codex CLI, mini-swe-agent, Claude Code입니다.

## 2. 가까운 대안과 논문이 비교하지 않은 것

| 대안 | 논문이 비교했나 | 메모 |
|---|---|---|
| RLM(Zhang 외 2026) | 아니오(개념 비교만, 그림 1) | 가장 가까운 시스템인데 같은 벤치마크·같은 모델 비교가 없음. LongBench·AppWorld 같은 긴 컨텍스트 과제는 RLM이 겨냥한 영역 |
| CodeAct 계열(OpenHands 포함) | 아니오 | OpenHands는 이 저장소 `openhands/`에서 반복 상한이 벤치마크마다 다르고 논문에 적히지 않음을 확인(아래 §3). Spell 논문은 상한을 적었다는 점에서 낫지만 Spell 쪽 깊이 상한(SWE-Lite 50)은 본문에 없음(`04` D3) |
| ReAct 루프를 Spell **안에** 구현한 것 | 코드에만 있음(`config/spl-lib/react.spl`, `src/spell/react.clj`, 최대 30단계) | 논문 비교에 쓰이지 않음. SPE 효과와 "모델이 쓰는 루프" 효과를 가르려면 같은 Spell 런타임에서 하네스 고정 ReAct를 대조군으로 두는 것이 가장 깨끗한데 그 실험이 없음 |
| 같은 Spell에서 프롬프트만 Codex식으로 바꾼 대조 | 아니오 | 정확도 격차를 프롬프트로 설명할지 SPE로 설명할지 가르지 못함(저자도 원인 귀속 못 함, §4) |
| Agentless(고정 3단계) | 아니오 | 에이전트 없는 극단. `agentless/`와 같은 축에서 보면 SPE는 정책을 모델 쪽으로 최대한 보내고 Agentless는 최대한 고정하는 양 끝 |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 | 이 논문 분석에서의 쓰임 |
|---|---|---|
| `openhands/`(126) | 하네스 설계와 종료·상한 | 같은 모델이라도 하네스·상한이 결과를 바꿈. OpenHands는 SWE-Lite 상한 30, 300문항 중 79개(26.3%)가 `finish` 없이 끝나 해결률 8.9%(finish 문항 33.0%), `finish` 221개 중 성공 단언 167개의 62.9%가 미해결(우리 재계산, `openhands 03 §5–§6`). 이 논문에서 같은 질문(상한, 자기 종료와 결과의 관계)을 던진 곳이 `04` D3, `03` §5 |
| `agentless/`(127) | 에이전트 없는 파이프라인 | 정책 고정의 반대편. Lite에서 32.00%(96/300). GPT-5.4 시대의 수치와 직접 비교는 안 함(모델·평가 판이 다름) |
| `react/`(118) | 고정 루프의 원형 | 그림 1a의 기준선. ReAct 계열 표본 오차·판 차이 점검 방식 참고 |
| `swe_agent/` | ACI 설계(명령 집합·피드백·기록 관리)가 결과를 바꿈 | mini-swe-agent의 출처. 하네스 설계 효과의 선례 |
| `agentic_eval_randomness/` | 같은 설정 10회에서 표준편차 0.7–1.8%p, 범위 2.2–6.0%p | 이 논문은 행마다 1회라 SWE 격차 ±5%p는 실행 간 변동과 같은 크기(`03` §2) |
| `agents_that_matter/`, `statistical_precipice/`, `eval_error_bars/`, `little_power/` | 비용·정확도 파레토, 구간, 검정력 | 그림 3의 비용-정확도 프론티어를 같은 틀로 읽음(`03` §3) |
| `false_success_agents/`, `upward_deception/`, `unfaithful_work_reports/`, `overclaim_bench/` | 에이전트의 자기 보고와 결과의 불일치 | 이 논문에는 그 측정이 없음. SPE는 종료 선언을 모델 프로그램에 넘기므로 질문이 더 직접적으로 서는 설정 |
| `validation_evidence/`, `trace_reward_hacking/`, `impossiblebench/` | 에이전트가 쓴 검증·통과 | Spell 모델이 `prune`으로 실패 증거를 지울 수 있다는 점과 연결 |
| `computer_use_precipice/` | 재생 스크립트가 원 에이전트와 같은 성공률(바닥 점검) | 이 논문은 무동작·재생 바닥이 없음(`03` §6) |
| `self_repair/`, `reflexion/`, `agentdebug/`, `sherloc/`, `reskill/`, `xyeval/`, `mirage_bench/` | 진단·귀인을 수리에 넣는 연구 | SPE에서는 접두를 편집해 진단 진술을 끼울 수 있음(프로그램이 곧 상태). 진단 주입 실험 기판으로서의 가능성은 열려 있음 |
| `soteria/`, `fisher_r1/`, `echo_terminal/` | 같은 묶음(29)의 NeurIPS 2026 논문 | 방법 비교 방식(바닥, 짝 검정) 참고 |

로봇 학습 쪽 분석 저장소에는 같은 논문이 없고, 모델이 제어 프로그램을 쓰는 계열(code-as-policies류)과 개념이 가깝지만 이 논문은 로봇 과제를 다루지 않습니다.

## 4. 자료 표 (확인일 2026-12-06)

| 자료 | 주소 | 라이선스 | 크기·별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2605.06898 (v3) | CC BY 4.0 | 77쪽, PDF 0.9 MB | v3 2026-11-06 | 단독 저자(Harvard Medical School), NIH R35GM155278 지원, 이해충돌 없음 |
| 학회 | neurips.cc/virtual/2026/oral/155632 | | | | eventtype Oral, decision "Accept (oral)" |
| Spell 런타임 | github.com/lukejoconnor/spell | MIT | 9.6 MB, 별 11 | 2026-10-13 | 논문 실험 = v0.1.0(`a3ce161`), 비동기 게임 = 커밋 `6ad7d40`(저장소에 `v0.5.0`까지 태그가 있고 이후 버전은 논문과 다름) |
| 벤치마크 하네스 | github.com/lukejoconnor/spell-benchmarking | **없음**(API 기준 null) | 1.1 MB, 별 0 | 2026-10-15 | 논문용은 `paper` 브랜치(`9de3610`, 76개 브랜치). 문항별 결과는 AppWorld 표 하나와 가지치기 추적 지표만 공개 |
| 데이터 | `paper-repro/`(676 KB) | 위와 같음 | | | TB·SWE 문항별 결과, 비용 JSONL, 궤적은 미공개 |
