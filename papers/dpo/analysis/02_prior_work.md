# 02. 계보와 관련 연구

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 선호로부터의 보상 학습 | Christiano 외 2017, Ziegler 외 2019, Stiennon 외 2020, Ouyang 외 2022 | RLHF 파이프라인(SFT → RM → PPO)의 기준선. 이 저장소 `instructgpt/` |
| Bradley–Terry, Plackett–Luce | Bradley & Terry 1952, Plackett 1975, Luce | 선호 모형(식 1, 식 18). 동치류 정의 1의 출처인 식별 불가능성 문제 |
| KL 제약 보상 최대화의 닫힌 식 해 | Peters & Schaal 2007, Peng 외 2019(AWR), Korbak 외 2022, Go 외 2023 | 식 (4). 논문이 "straightforward"라고 쓴 기존 결과이고 부록 A.1은 그 유도를 다시 씀 |
| KL 제어 미세조정 | Jaques 외 2017, 2020 | 식 (3)의 KL 항 |
| 추론으로서의 제어 | Levine 2018 (논문이 인용) | §5.2에서 π*에 대한 KL로 본 actor-critic 해석 |
| 대비형·순위 기반 선호 학습 | SLiC-HF(Zhao 외 2023, arXiv:2305.10425, 같은 시기), Unlikelihood(Welleck 외 2019) | 비교 대상. Unlikelihood는 부록 C.3 |
| 상황별 결투 밴딧 | Yue 외 2012, Dudík 외 2015 | §2의 von Neumann 승자 개념 |

이 논문이 직접 한 것은 **식 (5)를 BT에 넣어 분배 함수를 소거하고, 그 손실이 정책의 분류 손실이 된다는 것을 정리 1로 정당화한 것**입니다. 식 (4) 자체와 BT 모형은 기존 부품입니다.

## 2. 이후 문헌 (arXiv API로 제목·초록 확인, 2027-01-02)

모두 **초록 수준**입니다. 본문과 표는 읽지 않았고, 판정은 `04`에 있습니다.

| arXiv | 제목 | 이 논문과의 관계 |
|---|---|---|
| 2310.12036 | A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO, Azar 외) | RLHF와 DPO가 쌍 선호를 점별 보상으로 바꾸는 근사와 보상 모델의 일반화 근사에 기댄다고 분석하고, 쌍 선호 식 ΨPO를 세움. Ψ = 항등이면 IPO |
| 2402.01306 | KTO (Ethayarajh 외) | 정렬 목적을 전망 이론의 효용으로 보고 DPO를 HALO 계열로 분류. 쌍이 아닌 이진 신호로 학습 |
| 2405.14734 | SimPO (Meng 외) | 시퀀스 평균 로그 확률을 암묵 보상으로 쓰고 참조 모델을 없애며 목표 마진을 도입 |
| 2403.07691 | ORPO (Hong 외) | SFT와 선호 벌점을 한 단계로 합치고 참조 모델을 없앰(승산비 기반) |
| 2402.05749 | Generalized Preference Optimization (Tang 외) | 볼록 함수로 매개화한 오프라인 손실의 족으로 DPO, IPO, SLiC를 통합 |
| 2404.12358 | From r to Q* (Rafailov 외) | DPO를 토큰 수준 MDP에서 역 Q-학습으로 유도. 토큰 단위 신용 배정 해석과, 참조 정책 선택이 학습 중 암묵 보상을 떨어뜨림을 보임 |
| 2402.13228 | Smaug: DPO-Positive (Pal 외) | 선호 응답의 상대 확률만 커지면 표준 DPO가 선호 응답의 가능도를 낮출 수 있음을 이론과 실험으로 보이고 DPOP 손실 제안 |
| 2410.08847 | Unintentional Unalignment: Likelihood Displacement (Razin 외) | 선호 응답의 가능도가 떨어지는 우도 변위를 정의하고, 선호들이 비슷한 임베딩을 가질 때 생긴다고 특성화(CHES 점수) |
| 2403.19159 | Disentangling Length from Quality in DPO (Park 외) | DPO에서 길이 착취를 보이고 정규화 제안 |
| 2404.04626 | Towards Analyzing and Understanding the Limitations of DPO (Feng 외) | DPO가 SFT 품질에 민감하고 선호 응답의 학습 능력을 막는다는 비판을 이론적으로 분석 |
| 2404.10719 | Is DPO Superior to PPO for LLM Alignment? (Xu 외) | DPO의 근본적 한계를 이론과 실험으로 논하고 PPO가 모든 경우에서 더 낫다고 보고 |
| 2404.14367 | Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data (Tajwar 외) | 온정책 표본이나 부정 기울기를 쓰는 접근이 오프라인·최대 가능도 목적보다 낫고, 이를 모드 추구 목적으로 통합 |
| 2405.08448 | Understanding the performance gap between online and offline alignment (Tang 외) | 온라인이 오프라인보다 낫다는 실험에서 원인이 표본 추출 과정이며 오프라인은 쌍 분류는 잘하지만 생성이 나쁘다고 보고 |
| 2406.02900 | Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms (Rafailov 외) | DAA도 KL 예산이 큰 곳에서 RLHF와 비슷한 과최적화 저하를 보이며 한 에폭 전에 저하가 나타나기도 함 |
| 2309.06657 | Statistical Rejection Sampling Improves Preference Optimization (RSO, Liu 외) | 식 (4)의 최적 정책에서 표본을 기각 표집해 DPO와 SLiC의 오프라인 한계를 보완 |
| 2402.04792 | Direct Language Model Alignment from Online AI Feedback (OAIF, Guo 외) | 선호를 모델에서 온라인으로 받아 DAP의 오프라인 한계를 완화 |
| 2401.10020 | Self-Rewarding Language Models (Yuan 외) | 모델 자신을 LLM-as-judge로 삼아 반복 DPO |
| 2405.07863 | RLHF Workflow: From Reward Modeling to Online RLHF (Dong 외) | 온라인 반복 RLHF(오프라인 대비 큰 차이로 우월하다는 보고의 공개 재현) |

## 3. 자료 표 (GitHub API, 2027-01-02)

| 저장소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `eric-mitchell/direct-preference-optimization` | Apache-2.0 | 약 2.9k | 2024-08-11 | 공식 참조 구현. 이 폴더는 HEAD `f8b8c0f`를 `repo/`에 얕게 clone(284 KB)해 `trainers.py`의 `preference_loss`, `_get_batch_logps`를 정적으로 읽었고 실행하지 않음. `label_smoothing`(conservative DPO)과 `ipo` 분기를 더 가짐 |
| `huggingface/trl` | Apache-2.0 | 약 2.0만 | 2026-12-31 | 제3자 구현(DPOTrainer). 메타데이터만 확인했고 코드는 읽지 않음 |

저자 논문 v3과 코드의 차이는 `04` D1–D5에 있습니다.

## 4. 이 저장소 안에서의 위치

- `instructgpt/`(66번): 식 (2)의 KL 벌점 목적과 그 최적해 π_ref exp(R/β)를 **같은 어휘 3, 길이 3 마르코프 표 토이**(27개 시퀀스, 시드 0의 참조 표와 보상)에서 검산했습니다. 이 폴더의 `minimal_impl.py`는 같은 토이에서 같은 최적해를 쓰고, InstructGPT `03` §3 표의 J(π*) = β log Z 세 값(1.0765, 0.2282, −0.0970)이 소수 넷째 자리까지 맞습니다(`03` §1.1, 테스트 `test_same_toy_same_optimum_as_instructgpt_table`). InstructGPT가 "DPO의 출발점"이라고만 적은 자리가 여기서 닫힌 식과 한 스텝 방향으로 채워졌습니다.
- `ppo/`: PPO의 클립 목적은 정책 변화를 제한하려는 장치인데 DPO에는 클립도 신뢰 영역도 없고 KL은 손실이 아니라 암묵 보상의 정의 안에만 있습니다. `ppo/` `03` §4의 "클립은 비율을 가두지 못한다"와 이 폴더 `03` §6의 "결정적 라벨에서 마진이 끝없이 자란다"는 서로 다른 메커니즘이지만, 둘 다 KL 제약이 목적식 밖에서 보장되지 않는다는 공통점이 있습니다.
- `gkd/`: GKD는 토큰 단위 발산을 학생의 온정책 표본 위에서 줄이고 역 KL이 모드를 추구함을 열거로 보였습니다. DPO의 RL 쪽 표현 J(π) − β log Z = −β KL(π‖π*)(`03` §1.3)는 같은 역 KL 투영입니다. 반면 DPO의 손실 자체는 π*로의 KL이 아니라 **쌍에 대한 교차 엔트로피**이고 표본을 오프라인 쌍에서 받습니다.
- `gae/`: DPO는 가치 함수나 GAE가 필요 없습니다. `03` §5의 "정규화 항이 분산을 줄인다"는 주장은 GAE가 하는 기준선 역할과 같은 자리를 다룹니다.
- `reward_hacking_definition/`: 식 (3)의 KL은 보상 과최적화 장치입니다. DPO에서는 보상 모델이 없어 "대리 보상 대 참 보상"이 암묵 보상과 사람 선호의 관계로 옮겨가고(정리 1은 BT 라벨일 때의 일치를 말함), Rafailov 외 2024(arXiv:2406.02900, 초록 수준)가 DAA에서도 과최적화가 나타남을 보입니다(`04` C7).
- `dr_grpo/`: GRPO 계열의 길이·표준편차 정규화 편향과 DPO의 길이 착취(Park 외, 초록 수준)는 같은 종류의 문제(시퀀스 로그 확률이 길이에 비례해 자라는 것)가 다른 목적식에서 나타난 것입니다. `deepseekmath_grpo/`(68번)가 생기면 그쪽 02·04가 이 폴더의 통합 패러다임(기울기 계수) 절을 인용하도록 권합니다.
