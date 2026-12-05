# Fisher-R1: 계보, 가까운 대안, 이 저장소의 관련 분석

## 1. 계보 (논문의 참고문헌과 §2.2, 부록 A 기준)

Fisher-R1은 세 줄기가 만나는 자리에 있습니다.

| 줄기 | 논문이 기대는 것 | Fisher-R1이 더한 것 |
|---|---|---|
| 데이터 분석 에이전트 벤치마크 | InfiAgent-DABench[5], DABStep[6], DA-Code[7] 등이 실행 가능성과 사실형 답의 정확 일치를 채점(§2.2). StatQA[8]는 통계 절차를 **객관식으로** 고르게 하고 실행은 요구하지 않음 | 방법 선택, R 실행, p값, 기각 결정을 **개방형으로 한 루프에서** 채점. 정답은 기준 분석의 실행 로그에서 읽음(§3.2) |
| 과학 주장 검증·재현 | SciFact[16]류(증거 문장과 함의), SCORE[19]류(재현의 인력 비용) | 재현이 아니라 "같은 자료와 질문에서 에이전트가 유효한 p값을 내는가" |
| 도구 사용 RL | ReAct[9], CodeAct[29], DeepSeekMath/GRPO[47], R1[48], DAPO[30], ToRL[49], ReTool[50], ToolRL[51], Agent-RLVR[52] | 수학·코드·SQL의 최종 답 보상 대신 **p값을 z 척도로 비교하는 연속 보상**(§4.3, 부록 A) |

구성 요소별 출처는 다음과 같습니다.
- **SFT 후 RL의 2단계**: R1 계열의 cold start와 같은 틀. 교사 궤적은 Claude-Sonnet-4.6(§4.2).
- **DAPO**: 비대칭 클립, 동적 샘플링, 토큰 평균 손실(§4.3). 코드는 GRPO식 이점을 쓰고 DAPO의 과장 응답 벌점은 없습니다(`04` D8).
- **합성 과제 + 검증 가능한 키**: "시뮬레이터가 만든 자료에 정통 방법을 돌린 결과가 키"(부록 C.2.1). 키가 생성 모수가 아니라는 점은 통계 교육용 시뮬레이션(검정력·크기 연구)과 다릅니다.
- **z 척도 p값 보상**: 메타분석의 관행이라고 논문이 말합니다(§4.3). 보상 설계의 선행 문헌 인용은 없습니다.
- **R 환경**: Cox(survival), 혼합효과(lme4), IV(AER)의 정통 구현이 R에 있기 때문(부록 C.1).

## 2. 가까운 대안과 논문이 비교하지 않은 것

| 대안 | 논문의 처리 | 우리가 본 점 |
|---|---|---|
| StatQA 계열(통계 절차 선택, 객관식) | StatQA-FT(LoRA SFT)를 기준선으로 추가(v2) | 같은 백본에서 Fisher-R1이 모든 칸에서 앞서나(7B, 14B) 훈련 자료·토큰 예산이 맞춰졌는지는 적혀 있지 않습니다(`03` §4) |
| DARE 검색(R 함수 문서 3개) | 기준선으로 추가(v2) | 14B에서 Strict Hard는 29.1 대 33.0으로 차이가 표본 오차 안(`03` §4). 가장 싼 개입이 이미 Strict Hard를 올립니다 |
| DataMind(데이터 분석 학습 모델) | 7B·14B 기준선 | |
| 교사 모델 Claude-Sonnet-4.6 | **기준선에 없음** | SFT가 교사 궤적을 정답 키로 걸러 증류한 것이므로 교사 점수가 상한 참고가 되지만 보고되지 않았습니다(`04` Q3) |
| 다중 비교 보정, p-해킹 점검, 인과 해석 | §6에서 평가 밖으로 명시 | 이 저장소가 가장 궁금해하는 "추론 과잉" 유형(다중 검정 후 하나만 보고, 인과 표현)은 측정되지 않았습니다(`03` §6) |
| 베이즈·효과 크기 | §6 평가 밖 | |
| 자기 보고(확신, 주장) 점검 | 없음 | 보고한 p값이 실행 출력에서 나왔는지, 확신을 말로 표현했는지 점검하지 않습니다(`04` D6) |

## 3. 이 저장소의 관련 분석과의 관계

폴더가 실제로 있는 것만 적습니다(`ls`로 확인).

| 폴더 | 관계 |
|---|---|
| [agent_abstain](../agent_abstain/) (289) | 사후 기권 2.6% 대 무기권 19.7%. **"항상 기권" 같은 상수 전략의 바닥**을 어떻게 다루는지의 선행(`agent_abstain` 05 §2). Fisher-R1에는 기권 행동이 없어 "모르겠다"로 보상을 지킬 길은 막혀 있으나, "항상 비유의"라는 상수가 Hard Strict에서 바닥이 됩니다(`03` §3) |
| [tau_bench](../tau_bench/) (124), [tau2_bench](../tau2_bench/), [agentic_benchmark_checklist](../agentic_benchmark_checklist/) | 아무것도 안 하는 에이전트가 airline 38%를 통과한 사례. P-Bench의 상수 정책 점검이 같은 종류(`agentic_benchmark_checklist` C2) |
| [echo_terminal](../echo_terminal/) (290) | 같은 "학습 방법 논문" 규칙(학습 재현 없이 보상·표·시드 점검). 학습 곡선 시드 반복이 없다는 점이 같음 |
| [confidence_dichotomy](../confidence_dichotomy/) | 도구 사용 에이전트의 RL과 보정 보상. 보정 지표(자기 확신) 대 Fisher-R1의 정답 일치 보상. 둘 다 결과 보상 |
| [hack_verifiable_envs](../hack_verifiable_envs/), [reward_hacking_bench](../reward_hacking_bench/), [trace_reward_hacking](../trace_reward_hacking/) | 검증 가능한 보상의 허점. Fisher-R1 보상의 형식 검사 허점(`04` D2)과 같은 부류 |
| [statistical_precipice](../statistical_precipice/), [eval_error_bars](../eval_error_bars/), [little_power](../little_power/), [agentic_eval_randomness](../agentic_eval_randomness/) | 반복 3회 평가의 표준편차·군집·짝지은 비교의 방법론. 표 1의 pass@1 ± 3회는 `agentic_eval_randomness`의 10회 범위와 비교하면 표본이 작습니다 |
| [llm_as_judge](../llm_as_judge/), [construct_validity](../construct_validity/) | 판정자 신뢰도와 구성 타당도. P-Bench는 LLM 판정자를 쓰지 않으므로 판정자 문제는 없는 대신, "기준 분석과 일치 = 타당"이라는 구성 타당도 가정이 남습니다(`03` §6) |
| [false_success_agents](../false_success_agents/), [overclaim_bench](../overclaim_bench/), [unfaithful_work_reports](../unfaithful_work_reports/) | 성공 주장과 독립 채점의 불일치. Fisher-R1은 주장 변수 자체가 없습니다 |
| [training_verifiers](../training_verifiers/), [self_consistency](../self_consistency/), [prm_verify_step](../prm_verify_step/) | 검증 가능한 보상, 다수 표본 후 선택. pass@3은 선택기 없는 상한임 |
| [self_repair](../self_repair/), [cannot_self_correct](../cannot_self_correct/) | 이 논문은 수리·자기 수정이 아니라 처음부터 한 번의 분석 |


## 4. 자료 표 (확인일 2026-12-06)

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2608.07437 v2, 라이선스 CC BY 4.0(arXiv abs) |
| 코드 | `github.com/jmu27/FisherR1`, 커밋 `968dd38`(2026-08-16), 별 15, 라이선스 파일 없음(API 기준 null), 크기 27 KB(Python 10개 파일: `evaluation/` 3개, `training/` 7개) |
| 벤치마크 | HF `May2222/P-Bench`, CC BY 4.0, 다운로드 3,322, 전체 약 293 MB(1,280파일), 이 중 `data/manifest.parquet` 149 KB와 `splits.json` 24 KB만 받아 재계산에 씀 |
| 모델 | HF `May2222/Fisher-R1-7B`, `-14B`(7B 다운로드 44, 14B 121). 가중치는 받지 않음 |
| 공개하지 않은 것 | 8,642개 합성 학습 과제, SFT 궤적 3,851개, SFT 설정(LlamaFactory), 모델별 문항별 출력, 학습 로그 |
| 학습 틀 | verl + SGLang, Ray, FSDP, R 4.4 (`training/README.md`) |
