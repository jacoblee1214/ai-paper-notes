# 02. 계보, 가까운 대안, 이후 문헌, 자료

이후 문헌의 서술은 2027-01-02에 arXiv API로 받은 **제목·날짜·초록(앞부분)·코멘트**만 읽은 것입니다(본문은 읽지 않음). 같은 저장소에 분석 폴더가 있는 논문은 그 폴더의 분석을 근거로 씁니다.

## 1. 계보: GRPO는 무엇의 변형인가

| 구성 요소 | 출처 | GRPO에서의 쓰임 |
|---|---|---|
| 클립한 확률비 목적 | PPO(Schulman 외 2017, arXiv:1707.06347, `ppo/`) | 식 (3)의 min(ρÂ, clip(ρ)Â). 학습이 탐색마다 한 번 갱신이면 ρ = 1이라 클립이 작동하지 않음(`03` §4) |
| 어드밴티지를 GAE와 가치 함수로 | GAE(arXiv:1506.02438, `gae/`) | **버림**. 대신 그룹 보상의 (r − 평균)/표준편차 |
| 같은 질문의 여러 표본 평균을 기준선으로 | REINFORCE의 기준선 계열. 동시기에 RLOO(Ahmadian 외, arXiv:2402.14740, 2024-02-22, "Back to Basics", 초록 수준): RLHF에는 PPO의 복잡성이 필요 없고 REINFORCE 계열이면 충분하다고 주장 | 평균 기준선은 자기 표본을 포함해 기대 기울기가 (G−1)/G배로 줄어든다(`03` §2). RLOO는 자기 표본을 빼는 판 |
| KL을 보상이 아니라 손실에 | InstructGPT는 토큰별 KL 벌점을 보상에(식 2, `instructgpt/`) | GRPO는 손실 항으로 옮김. 추정량은 Schulman(2020)의 k3 |
| 결과·과정 감독 | Lightman 외(arXiv:2305.20050), Math-Shepherd(Wang 외, arXiv:2312.08935, 같은 저자 그룹) | 과정 감독 이점(§4.1.3)은 Math-Shepherd의 자동 주석 PRM을 씀 |
| 규칙 기반 보상으로 RFT | Yuan 외 2023(arXiv:2308.01825) | 통합 패러다임에서 RFT와 Online RFT의 보상 |
| 직접 선호 최적화 | DPO(arXiv:2305.18290, `dpo/`) | 통합 패러다임의 한 행. 이 저장소 같은 토이로 `03` §6에서 한 표로 묶음 |
| 반복 RL | 이전 반복의 정책을 참조로 삼고 보상 모델을 재학습(알고리즘 1) | 이후 R1 계열이 참조 모델을 주기적으로 갱신(`deepseek_r1/`) |

## 2. 이후 문헌이 GRPO의 무엇을 바꿨나 (04의 C·D에서 근거로 씀)

| 논문 | arXiv | 바꾼 것(초록 수준) | 이 저장소 분석 |
|---|---|---|---|
| DeepSeek-R1 | 2501.12948 | 보상 모델 없이 규칙 보상만으로 GRPO, KL 계수 0.001과 참조 모델 주기 교체 | `deepseek_r1/` |
| Kimi k1.5 | 2501.12599 | LLM 강화학습 규모 확장 보고(초록 앞부분만 읽음). GRPO와의 관계는 확인하지 못함 | 분석 없음 |
| REINFORCE++ | 2501.03262 | 질문 단위 정규화 대신 전역 이점 정규화(제목). 초록의 "GRPO, RLOO 같은 critic 없는 계열은 보통 ...에 의존한다"는 문장이 잘려 있어 무엇에 의존한다고 적었는지는 확인하지 못함 | 분석 없음 |
| Dr. GRPO (Liu 외) | 2503.20783 | 길이 정규화와 표준편차 정규화가 편향이라 제거 | `dr_grpo/` |
| DAPO (Yu 외) | 2503.14476 | 토큰 단위 손실 집계, 비대칭 클립(Clip-Higher), 동적 표집, 긴 응답 처리(Overlong) | `dapo/` |
| On a few pitfalls in KL divergence gradient estimation for RL (Tang, Munos) | 2506.09477 | "KL 추정량을 손실로 미분하는 구현은 일반적으로 올바른 KL 기울기를 주지 않는다" | 이 폴더 `03` §5가 토이에서 확인 |
| On the Design of KL-Regularized Policy Gradient Algorithms for LLM Reasoning | 2505.17508 | KL 방향(정방향·역방향), 정규화 여부, 추정량 k1/k2/k3를 체계적으로 비교. 코멘트: ICLR 2026 게재 | 분석 없음 |
| GSPO | 2507.18071 | 토큰 단위 중요도 비율 대신 **시퀀스 우도 기반 비율과 시퀀스 수준 클립** | 분석 없음 |
| Does RL Really Incentivize Reasoning...? | 2504.13837 | 큰 k에서 pass@k가 기반 모델에 역전됨. DeepSeekMath 그림 7의 "Pass@K 불변" 서술을 더 큰 k와 여러 모델로 확장 | `rl_incentivize_reasoning/` |
| Spurious Rewards | 2506.10947 | 무작위 보상으로도 Qwen-Math이 오름, 클립 편향 설명 | `spurious_rewards/` |
| DeepSeekMath-V2 | 2511.22570 | 같은 그룹의 후속. "정답 보상만으로는 한계", 자기 검증 가능한 수학 추론(초록 수준) | 분석 없음 |

## 3. 가까운 대안과의 경계

- **RLOO**(자기 표본 제외 평균): 기대 기울기가 정확히 참 기울기(불편)입니다. GRPO의 평균 기준선은 (G−1)/G배로 축소되고 표준편차 나눔이 질문 사이 가중을 바꿉니다(`03` §2). Dr. GRPO와 RLOO의 동치는 `dr_grpo/`가 확인했고 이 폴더의 `03` §2.1이 같은 식을 다른 토이로 재확인합니다.
- **PPO**(GAE + 가치 모델): 토큰마다 다른 이점을 줍니다. GRPO의 결과 감독은 시퀀스의 모든 토큰에 같은 이점을 주므로 신용 할당이 없습니다. 과정 감독은 PRM 점수의 꼬리 합으로 토큰별 이점을 흉내 내는데, PRM 점수가 접두사 성공 확률이면 이 합은 정책 기울기의 이점이 아닙니다(`03` §3).
- **RFT / Online RFT**: 이진 보상·고정 길이에서 **기댓값의 방향은 GRPO와 같고**(코사인 1), 음의 계수는 기댓값에서 기준선일 뿐 분산 쪽의 이점입니다. G ≥ 4에서 잡음/신호가 낮아지지만 G = 2–3에서는 오히려 높습니다(`03` §2.3, §6).
- **DPO**: 같은 통합 표에서 한 행이고, 이 저장소 `dpo/`의 토이와 같은 참조 표를 씁니다. 이진 보상·한 스텝에서 방향은 같고 배율만 다릅니다(`03` §6).

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 규모·날짜 | 메모 |
|---|---|---|---|---|
| 논문 | https://arxiv.org/abs/2402.03300 | arXiv 비독점 배포(nonexclusive-distrib 1.0) | v1 2024-02-05, v3 2024-04-27, 30쪽 | 논문 그림 게시 불가 |
| 공식 저장소 | https://github.com/deepseek-ai/DeepSeek-Math | 코드 MIT, 모델은 별도 Model Agreement | 별 3,536, 마지막 push 2024-04-15, 저장소 크기 약 98 MB | `evaluation/`(평가 스크립트, 데이터, 결과 요약, `outputs.zip` 100 MB), 이미지, `replicate/`. **RL 학습 코드와 코퍼스 분류기 코드는 없음** |
| 로컬 clone | `repo/`(gitignore) | | 커밋 `b8b0f8ce093d80bf8e9a641e44142f06d092c305`, sparse checkout(evaluation의 코드·설정·few-shot만, `outputs.zip`은 clone에 포함하지 않고 2027-01-02에 따로 받아 `data/`(gitignore)에서 읽음) | 정적으로만 읽음 |
| 공개 체크포인트 | Hugging Face `deepseek-ai/deepseek-math-7b-{base,instruct,rl}` | Model Agreement(상업 사용 허용) | 컨텍스트 4096 | 받지 않음 |

## 5. 이 저장소의 다른 분석과의 관계

- `instructgpt/`(66), `dpo/`(67): 같은 어휘 3·길이 3 마르코프 표(시드 0의 참조와 보상)를 씁니다. `03` §6이 세 폴더를 한 표(SFT, RFT, DPO, PPO, GRPO의 기울기 계수와 한 스텝)로 잇습니다. `instructgpt/`가 토큰별 KL 벌점을 보상에 넣는 형태(식 2)를, 이 폴더가 손실에 넣는 k3 형태를 확인합니다.
- `rl_incentivize_reasoning/`(64): 큰 k의 pass@k 교차. `03` §7에서 논문 그림 7의 값을 다시 읽어 Maj@K와 Pass@K의 RL − Instruct 격차를 64의 교차와 맞춥니다.
- `spurious_rewards/`(65): GRPO 클립 편향(식 2). 이 논문은 탐색마다 갱신 한 번이라 클립이 작동하지 않는 설정을 썼으므로 65가 다룬 μ > 1 설정과 다릅니다(`03` §4).
- `dr_grpo/`: 길이·표준편차 정규화 편향의 정량. 이 폴더는 같은 현상을 **전수 열거**한 다른 토이(고정 길이와 종료 토큰이 있는 잎 15개)로 확인하고, 이진 보상에서 표준편차 나눔의 닫힌 식 배율 c(p, G)를 냅니다.
- `dapo/`, `deepseek_r1/`, `ppo/`: 후속 알고리즘과 기준점.
