# 02. 선행 연구와 관련 분석

## 1. 계보: 이 논문이 서 있는 자리

| 갈래 | 대표 | Fission-GRPO와의 관계 |
|---|---|---|
| 그룹 상대 RL | GRPO(Shao 외 2024), DeepSeek-R1(Guo 외 2025) | 이 논문의 최적화 뼈대(식 1). 그룹이 모두 실패하면 이점이 0이 되는 문제를 DAPO(동적 표집), NGRPO(이점 보정), NTHR(음의 기울기 감쇠), Dr.GRPO(길이 편향)가 각각 다른 방식으로 다룸. 이 논문은 "양의 안내가 없다"는 점을 짚고 실패 궤적에 피드백을 붙여 새 표본을 만들어 해결 |
| 도구 사용 RL | AWPO(Lin 외 2025), ToolACE(Liu 외 2024), xLAM(Zhang 외 2025a), LoopTool(Zhang 외 2025b) | 정적 합성 데이터와 오류 수정 쌍을 오프라인으로 구성하는 쪽(ToolACE, xLAM, LoopTool)이 이 논문의 대조 대상. 그러나 기준선으로는 ToolACE-2-8B·BitAgent-8B **공개 모델**만 쓰고 같은 데이터·예산으로 학습한 오프라인 오류 수정 기준선은 없음 |
| 오류 기반 합성·진단-수리 | Pan 외 2025, Xu 외 2025(추론), Su 외 2025, Huang 외 2025, Vuddanti 외 2025 | 학습 시점 피드백으로 오류를 가르치는 계열. 이 논문은 "시뮬레이터를 훈련 루프 안에 넣는다"를 차이로 주장 |
| 에이전트 자기 수정(추론 시) | ReAct(Yao 외 2022), Reflexion(Shinn 외 2023) | 환경 피드백을 읽고 고치는 능력을 전제. 이 논문은 그 능력을 **학습으로** 키움. 추론 시 진단 주입과는 개입 시점이 다름 |
| 평가 | BFCL v4(Patil 외 2025), τ-bench(Yao 외 2024), τ²-bench(Barres 외 2025) | 오류 재시도를 허용하는 상호작용 벤치마크라서 선택했다고 서술(§4.1) |

## 2. 구성 요소별 출처

| 요소 | 출처 | 이 논문의 새 부분(저자 주장) |
|---|---|---|
| GRPO 목적식과 클리핑 | Shao 외 2024 | 식 6은 식 1과 같은 형태에 맥락만 교정 맥락으로 교체 |
| 복합 보상(형식, 정확성, 길이)과 시간 의존 가중 | 도구 RL 계열의 관행 | 가중 일정(3→2, 2→3). 새 부분이라고 강조하지 않음 |
| 오류 메시지를 맥락에 이어 붙여 재시도 | Reflexion류의 언어 피드백, 자기 수정 학습 | 이 피드백을 RL 안에서 온폴리시로 재표집하고 LIFO 버퍼로 최신 오류를 먼저 소비 |
| 학습된 환경 시뮬레이터 | WebEvolver(Fang 외 2025a) 등 world model 계열 | 정답 호출을 입력으로 받아 진단 문자열을 만드는 오류 시뮬레이터(Qwen3-32B SFT) |
| 형식 오류의 결정적 메시지 | 컴파일러·파서식 | 고정 문자열(코드의 `format not right: ...`) |

## 3. 이 저장소·이웃 저장소의 관련 분석

아래는 이 저장소의 분석과의 관계입니다(각 폴더 README 인용 카드를 읽음).


| 폴더 | 관계 |
|---|---|
| [pararecover](../pararecover/) (285) | **가장 가까운 설정.** 병렬 도구 호출의 중간 실패에서 한 번 다시 계획하는 응답을 LLM 판정 루브릭으로 채점하고 그 점수로 Qwen3-8B를 DPO. 오류 출처가 실제 롤아웃 2,812 + 주입 7,814이고 증강이 고유 쿼리 212개에서 나옴. Fission-GRPO는 오류를 정답 호출과의 규칙 비교로 정의하고(루브릭 아님) 시뮬레이터로 메시지를 만든다는 점이 다름. 둘 다 "회복"의 판정을 외부에 의존(ParaRecover: 같은 모델 계열 판정자, Fission: 정답 호출과의 일치) |
| [agentchaos](../agentchaos/) (359) | 오류 주입의 분류(Error, Timeout, Empty, Truncate, Corrupt, Schema)와 영점 대조. Fission-GRPO의 의미 오류는 정답 호출과의 불일치 하나로 뭉쳐 있고 유형 분류가 없음(시뮬레이터 프롬프트의 4개 우선 범주: Dependency & Sequence Violations, Parameter Hallucination, Schema & Parameter Errors, Business Logic Errors만 있음) |
| [agent_abstain](../agent_abstain/) (289) | 행동을 하지 말아야 할 때 하지 않는지(기권). Fission-GRPO의 학습 데이터에는 정답 호출이 빈 행이 0개(630개 모두 1–3개 호출)라 기권을 가르치지 않음 |
| [reskill](../reskill/) | 실패 뒤 가설-패치-재시험으로 스킬 문서를 고치는 **추론 시** 수리. 같은 재시험 횟수의 기준선을 둔 점에서 Fission-GRPO의 계산량 맞춤보다 엄격 |
| [tau_bench](../tau_bench/), [tau2_bench](../tau2_bench/) | 평가 벤치마크. τ-bench retail 115·airline 50과제, τ²-bench retail 114·airline 50·telecom 40과제(공개 snapshot의 `tasks.json`). 사용자 시뮬레이터가 LLM이라 pass^k의 변동이 크다는 점이 이미 지적됨. 이 논문은 GLM-5 시뮬레이터라 공식 리더보드와 직접 비교 불가 |
| [react](../react/), [reflexion](../reflexion/) | 환경 피드백으로 고치는 추론 시 방식. Fission-GRPO는 이를 학습으로 대체하려는 시도 |
| [trace_reward_hacking](../trace_reward_hacking/), [hack_verifiable_envs](../hack_verifiable_envs/) | 보상 해킹의 계측. Fission-GRPO는 정답 호출 비교 보상이라 "호출 회피"로 해킹하기 어렵지만(빈 호출은 0점) 해킹 점검을 하지 않았음(`03` §9) |
| [deepseek_r1](../deepseek_r1/) | GRPO의 규칙 검증 보상 선례(결정적 보상) |
| [confidence_dichotomy](../confidence_dichotomy/) | 도구 종류와 RL 틀이 겹쳐 해석이 약했던 사례. Fission-GRPO도 크기·방법이 한 모델씩이라 같은 종류의 단서 |
| [eval_error_bars](../eval_error_bars/), [little_power](../little_power/), [statistical_precipice](../statistical_precipice/), [agentic_eval_randomness](../agentic_eval_randomness/) | 평가 통계 기준. 이 논문은 단일 실행·구간 없음이라 `03`에서 이 기준을 적용 |
| [self_repair](../self_repair/), [cannot_self_correct](../cannot_self_correct/), [self_correction_survey](../self_correction_survey/) | 외부 피드백 없는 자기 수정은 어렵다는 근거. Fission-GRPO는 피드백(시뮬레이터)을 훈련 시점에만 쓰고 추론 시에는 환경 피드백만 받음 |

## 4. 가까운 대안과의 차이

- **정답을 보고 힌트를 만드는 방식.** Fission-GRPO의 교정 맥락은 정답 호출 τ_gt를 본 시뮬레이터가 만든 힌트를 포함합니다. 이는 정답을 힌트로 정책 맥락에 넣는 RL(hint-guided RL류)과 구조가 가깝습니다. 그런 기준선(정답 힌트를 넣은 GRPO, 실패 궤적 재학습, SFT)과는 비교하지 않았습니다. 공개 코드의 주석(`ray_trainer.py`, 교정 표본 구성부)은 "교정 표본을 만들지 않고 오류 표본을 그대로 재학습하는" 통제를 고려했음을 시사하지만(`04` D9) 논문에는 결과가 없습니다.
- **오프라인 오류 수정 데이터.** 동기가 되는 "정적 데이터는 낡는다"는 주장(§1)을 같은 학습 예산의 오프라인 오류 수정 SFT·DPO와 직접 비교하지 않았습니다.

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문(arXiv) | arxiv.org/abs/2601.15625 | CC BY 4.0 | v1 2026-01-22, v2 2026-04-20 |
| 논문(ACL Anthology) | aclanthology.org/2026.acl-long.1880 | CC BY 4.0(2016년 이후 자료) | ACL 2026 long, 2026-07-02~07 |
| 공식 코드 | github.com/zxzadm/Fission-GRPO | GitHub 라이선스 필드 null. 하위 폴더에 `verl_fission_exp/LICENSE`(Apache-2.0), `tau2-bench-main/LICENSE`(MIT, Sierra Research) | 별 5, 포크 0, 생성 2026-04-19, 마지막 push 2026-10-19, 커밋 `ebcf553`, 저장소 약 12 MB(받으면 57 MB) |
| 학습 데이터 | 위 저장소 `data/multi_turn_data_630_train.parquet`(207 KB), `merged_output_single2000_multi_turn2000_4000samples_train.parquet`(4.7 MB, 논문에 없는 추가 자료) | 명시 없음 | 630개가 논문 주 실험용(README) |
| 시뮬레이터 가중치·체크포인트·평가 로그 | 없음 | | README에 "Simulator weights are not included". HF에서 이름 검색 두 번으로 체크포인트를 찾지 못함 |
