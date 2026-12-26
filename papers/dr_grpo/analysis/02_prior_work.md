# 02. 계보와 관련 연구

## 1. 계보

- **정책 기울기와 기준선:** REINFORCE의 기준선은 행동과 무관하면 불편입니다(부록 A의 $\mathbb E[\nabla\log\pi\,B]=0$). leave-one-out 기준선(Kool 외 2019, "Buy 4 REINFORCE samples")과 RLOO(Ahmadian 외 2024, arXiv:2402.14740)가 직접 선행입니다. 이 논문의 Dr. GRPO는 **RLOO의 $\frac{G}{G-1}$ 배**라는 것이 부록 A의 한 줄 증명입니다(`03` §1에서 기호로 검산).
- **PPO와 GRPO:** PPO(Schulman 외 2017)의 토큰 합 목적(식 2)에서, GRPO(Shao 외 2024, DeepSeekMath)가 가치 모델을 그룹 평균으로 바꾸면서 **응답 길이 나눔과 std 나눔**을 넣었습니다(식 3). 이 논문은 그 두 나눔이 PPO 목적에서 나온 것이 아님을 짚습니다.
- **R1-Zero와 재현:** DeepSeek-R1-Zero(Guo 외 2025, `deepseek_r1/`), TinyZero(Pan 외), SimpleRL-Zero(Zeng 외), Open-Reasoner-Zero(Hu 외), 같은 저자들의 선행 블로그 "There May Not Be Aha Moment in R1-Zero-like Training"(Liu 외 2025b, 이 논문 §2.3이 DeepSeek-V3-Base로 확장). Demystifying Long CoT(Yeo 외 2025, arXiv:2502.03373)가 기반 모델의 반성 키워드 존재를 먼저 지적했습니다.
- **구성 요소 출처:** 평가 벤치마크 AIME24·AMC(NuminaMath), MATH500(Hendrycks 외), Minerva(Lewkowycz 외), OlympiadBench(He 외). 검증기 Math-Verify(HuggingFace), 프레임워크 Oat(Liu 외 2025a), 연속 사전학습 데이터 FineMath(Allal 외, SmolLM2), NuminaMath-1.5.

## 2. 이후 문헌 (arXiv API로 제목·초록 확인, 2026-12-26)

초록 수준 확인이고 본문 표는 읽지 않았습니다.

| arXiv | 제목 | 이 논문과의 관계 |
|---|---|---|
| 2503.14476 | DAPO | 같은 달(2025-03-18) 공개된 GRPO 변형 레시피. 이 저장소 186번에서 따로 분석 중(손실 정규화 방식의 차이는 그쪽에서 확인). 두 논문은 길이 정규화를 서로 다르게 다룹니다 |
| 2507.18071 | Group Sequence Policy Optimization (GSPO) | 토큰 단위 중요도 비율 대신 시퀀스 우도 비율과 시퀀스 단위 클리핑(초록). GRPO의 토큰·시퀀스 단위 처리 문제를 다른 방향에서 다룸 |
| 2508.08221 | Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning | RL 기법을 표준 지침 없이 쓰는 문제를 체계적으로 비교(초록 앞부분만 확인) |
| 2506.10947 | Spurious Rewards: Rethinking Training Signals in RLVR | 무작위 보상으로도 Qwen2.5-Math-7B의 MATH-500이 21.4%p 오른다고 보고(초록). A2의 "Qwen 사전학습 편향" 가설과 같은 방향의 증거 |
| 2504.13837 | Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? | RLVR의 이득이 기반 모델의 pass@k 범위 안일 수 있다는 분석(초록). A1의 "RL 전에 이미 능력이 있다"와 같은 방향 |
| 2503.01307 | Cognitive Behaviors that Enable Self-Improving Reasoners | 같은 3B에서 Qwen이 Llama보다 RL 이득이 큰 이유를 기반 모델의 인지 행동(검증, 되돌림 등)으로 설명(초록). A3·A8과 이웃 |
| 2503.18892 | SimpleRL-Zoo | 다양한 기반 모델에서 zero RL 조사(초록). A8(Llama RL)과 같은 질문 |


## 4. 자료 표

| 자료 | 위치 | 라이선스 | 별 | 마지막 push(2026-12-26 확인) |
|---|---|---|---|---|
| 논문 코드 `sail-sg/understand-r1-zero` | github.com/sail-sg/understand-r1-zero (커밋 dfca49d, 2025-08-27) | MIT | 1,296 | 2025-08-27 |
| 학습 프레임워크 `sail-sg/oat` | github.com/sail-sg/oat (손실 코드가 여기 있음. 이 분석은 main 8697066, 2026-01-29를 정적으로 읽음) | Apache-2.0 | 682 | 2026-01-29 |
| 모델 | Hugging Face `sail/Qwen2.5-Math-7B-Oat-Zero` 등(저장소 README의 목록. 받지 않음) | 확인하지 않음 | | |
| 논문 | arXiv:2503.20783v2, OpenReview COLM 2025 (id 5PAF7PAY2Y) | CC BY 4.0 | | |

- 코드 저장소는 15 MB(API 기준), clone 56 MB(평가·학습 질문 데이터셋 40 MB 포함). 학습 손실은 이 저장소가 아니라 `oat-llm`(핀 0.1.3.post1)에 있고, 분석에는 main의 `oat/algorithms/ppo.py`와 `oat/utils/ops.py`를 읽었습니다(핀 버전과 같은지는 확인하지 않음, `04` §1).
- README에 "ICML 2025 AI for Math 워크숍 Best Paper Honorable Mention"(2025-07-18)이 적혀 있습니다(저장소 자체 서술, 워크숍 공식 페이지는 확인하지 않음). 같은 제목의 AI4Math@ICML25 포스터가 OpenReview에 따로 있습니다.
