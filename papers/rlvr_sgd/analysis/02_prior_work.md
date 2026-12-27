# 02. 계보와 관련 연구

## 1. 계보

- **SGD는 트랜스포머에 약하다는 통념.** 이 논문이 반박 대상으로 드는 근거는 네 갈래입니다(§3, §8.3). 무거운 꼬리 잡음(Zhang 외 2020), 방향 샤프니스(Pan·Li 2023), 큰 배치에서 격차가 커짐(Kunstner 외 2023, arXiv:2304.13960), 블록 이질성(Zhang 외 2024, 이 저장소 `why_adam_hessian/`). Zhao 외(2025)는 SGD만 사전학습에서 뒤진다고 보였고 이 저장소 `optimizer_comparison/`이 그 그림을 재계산했습니다(SGD의 최적 손실이 비-SGD 최고보다 0.058–0.105 높음). 이 논문은 같은 통념이 **RLVR에서는 성립하지 않는다**는 반례를 냅니다. 모두 SFT·사전학습 결론이라는 점이 논지입니다.
- **RL 갱신의 희소성.** 같은 1저자의 선행 연구 Mukherjee 외(2025, arXiv:2505.11711, "RL Finetunes Small Subnetworks")가 RL 후 갱신된 파라미터가 약 5–20%라고 보였고, Zhu 외(2025, arXiv:2511.08567, "The Path Not Taken")가 RL 갱신이 주성분 밖 방향에 몰린다고 보였습니다. 이 논문은 그 갱신 희소성을 SGD로 0.02% 수준까지 낮춘 것으로 읽힙니다. 두 선행 연구도 bf16 반올림을 희소성의 한 요인으로 언급합니다(§7 서술).
- **RL의 비정상성과 모멘텀.** Bengio 외(2021, arXiv:2106.03955)의 TD 모멘텀 보정, Asadi 외(2023)의 옵티마이저 재설정, Ellis 외(2024, arXiv:2412.17113)의 상대 Adam 시간 단계가 "RL에서 모멘텀이 낡은 지형을 기억한다"는 논거의 출처입니다(§3).
- **RL의 정보량.** "에피소드당 O(1) 비트"는 Schulman·Thinking Machines(2025)에서 옵니다(§1, §2). 이 논문의 SGD 선택은 그 논거에 기대 있지만 정량적 연결(정보량과 필요한 학습률 해상도)은 없습니다.
- **RL 알고리즘 계열.** GRPO(Shao 외 2024), PPO(Schulman 외 2017), RLVE(Zeng 외 2025, 적응형 난이도 환경). 이 저장소의 `dr_grpo/`(GRPO 목적의 길이·표준편차 나눔 편향), `ppo/`, `gae/`, `dapo/`가 같은 계열입니다.

## 2. 구성 요소별 출처

| 구성 | 출처 |
|---|---|
| 학습 프레임워크 | verl(volcengine/verl) |
| 수학 학습 데이터 | NuminaMath-CoT(LI 외 2024) 35K 추출 |
| 코드 학습 데이터 | Cui 외(2025, PRIME) 후속 학습 데이터의 코드 분할 25K(APPS, CodeContests, TACO, Codeforces) |
| 평가 | MATH-500, AMC, AIME24·25, OlympiadBench(OE_MM_MATHS_EN_COMP 675문항), GPQA Diamond, HumanEval(+), MBPP(+) |
| 모델 | Qwen3-1.7B, Qwen3-8B, Llama-3.1-8B-Instruct |
| SFT 대조군(부록 D·E) | OpenCodeInstruct(Ahmad 외 2025), Qwen3-1.7B |

## 3. 이후 문헌

이 분석에서는 후속 문헌을 체계적으로 찾지 않았습니다(웹 검색 1회, arXiv API 확인 몇 건). 찾은 것은 아래뿐이고 초록 수준입니다.

| arXiv | 제목 | 관계 |
|---|---|---|
| 2602.03839 | Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL | 분산 RL에서 가중치 갱신 희소성을 다루며 bf16 흡수 문턱을 언급한다고 검색 결과에 소개됨. 가정이 Adam이고 SGD 희소성은 검증하지 않았다고 적혀 있음(검색 결과 요약, 본문 미확인). `03` §6의 bf16 모형과 같은 방향 |

## 4. 이웃 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `optimizer_comparison/` (Zhao 외 2025) | 사전학습에서 SGD가 가장 나쁘고 마지막 층·LayerNorm의 적응성이 필요하다는 결론. 이 논문은 RL에서 SGD가 문제없다고 보여 대비됩니다. 두 논문의 SGD 학습률 단위가 다릅니다(그쪽은 감쇠 없는 heavy-ball, 학습률 고정) |
| `why_adam_hessian/`, `fantastic_optimizers/`, `wd_lr_transfer/`, `schedule_free/`, `soap/` | 사전학습·SFT 규모에서 옵티마이저 비교의 튜닝 예산 점검 기준(`03` §3에서 재사용) |
| `adamw/` | AdamW의 감쇠는 스텝당 lr·wd 비율입니다. 이 논문의 설정(lr 1e-6, wd 0.01)에서는 스텝당 상대 1e-8이라 bf16 갱신 판정에 영향이 없습니다(`03` §6) |
| `dr_grpo/`, `ppo/`, `gae/`, `dapo/`, `negative_only_po/` | 같은 RLVR 설정의 알고리즘 쪽. 옵티마이저와 알고리즘 효과를 따로 보는 점검의 짝 |

## 5. 자료 표

| 자료 | 위치 | 라이선스 | 별 | 마지막 push(2026-12-28 확인) |
|---|---|---|---|---|
| 논문 코드 `SagnikMukherjee/sgd_adam_rlvr` | github.com/SagnikMukherjee/sgd_adam_rlvr, 커밋 9e93235(유일한 커밋) | 없음(README 1바이트, 코드 없음) | 5 | 2026-01-29 |
| 학습 프레임워크 `volcengine/verl` | 논문이 사용, 이 분석은 읽지 않음 | 확인하지 않음 | | |
| 논문 | arXiv:2602.07729v2, PMLR v306 mukherjee26c | CC0 1.0 | | |
| 학회 | ICML 2026 구두(공식 JSON id 71027), 포스터 항목 id 60553 | | | |

- 저장소는 논문 링크가 가리키는 곳이지만 **코드가 없습니다.** 그래서 `04`는 논문 대 코드 대조가 아니라 주장 검증입니다.
