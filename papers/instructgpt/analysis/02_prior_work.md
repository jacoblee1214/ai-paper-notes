# 02. 계보와 관련 연구

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 사람 선호에서 보상 학습 | Christiano 외 2017(arXiv:1706.03741) | RLHF의 원형(시뮬레이션 로봇, Atari). 쌍 비교와 BT 형태의 손실 |
| 언어 모델에 RLHF | Ziegler 외 2019(arXiv:1909.08593) | §3.1이 "방법론을 따른다"고 한 출발점: 문체 이어쓰기 |
| 요약에서 RLHF | Stiennon 외 2020(arXiv:2009.01325) | RM 손실의 쌍 비교 교차 엔트로피, KL 벌점, 라벨러 협업 방식의 직접 출처 |
| 책 요약 | Wu 외 2021(arXiv:2109.10862) | 어려운 평가 과제에서의 RLHF. SFT 과적합 관찰 |
| 정책 최적화 | PPO, Schulman 외 2017(arXiv:1707.06347) | 3단계의 RL. 이 저장소 `ppo/` |
| 이점 추정 | GAE, Schulman 외 2016(arXiv:1506.02438) | 부록 C.4에서 할인 없이 사용. 이 저장소 `gae/` |
| 기반 모델 | GPT-3, Brown 외 2020(arXiv:2005.14165) | 1.3B, 6B, 175B. 이 저장소 `gpt3/` |
| 정렬의 정의 | Askell 외 2021(arXiv:2112.00861) | helpful, honest, harmless |
| 명령 튜닝 기준선 | FLAN(Wei 외 2021), T0(Sanh 외 2021) | §3.5와 부록 C.5의 비교 대상 |
| 평가 | TruthfulQA(Lin 외 2021, arXiv:2109.07958), RealToxicityPrompts, Winogender, CrowS-Pairs | §4.2 |

이 논문이 직접 한 것은 새 알고리즘이 아니라 **위 부품들을 넓은 분포와 큰 모델에 규모를 키워 엮고, 라벨러 체계와 ptx 항을 더한 것**입니다.

## 2. 이후 문헌 (arXiv API로 제목·초록 확인, 2027-01-02)

모두 **초록 수준**입니다. 본문과 표는 읽지 않았고, 판정은 `04`에 있습니다.

| arXiv | 제목 | 이 논문과의 관계 |
|---|---|---|
| 2204.05862 | Training a Helpful and Harmless Assistant with RLHF (Bai 외) | 같은 시기 Anthropic의 RLHF. 주 단위로 갱신하는 반복 온라인 학습, RL 보상과 KL 제곱근 사이의 대략 선형 관계 보고 |
| 2210.10760 | Scaling Laws for Reward Model Overoptimization (Gao 외) | 고정 "금" 보상 모델을 사람 대신 쓰는 합성 설정에서 대리 RM을 과최적화하면 금 보상이 떨어지는 곡선을 RL과 best-of-n에서 측정. 곡선의 함수형이 최적화 방식에 따라 다르고 계수가 RM 크기에 매끄럽게 의존 |
| 2212.08073 | Constitutional AI (Bai 외) | 사람 라벨 대신 AI 피드백을 쓰는 변형(초록 미확인, 제목만 확인) |
| 2305.18290 | Direct Preference Optimization (Rafailov 외) | 보상 모델의 새 매개화로 최적 정책이 닫힌 식으로 나옴을 보이고 RL 없이 학습. 식 (2)의 KL 제약 최적해를 그대로 이용 |
| 2307.15217 | Open Problems and Fundamental Limitations of RLHF (Casper 외) | RLHF의 결함 체계화. 사람 피드백, 보상 모델, 정책 각 단계의 한계 |
| 2307.04964 | Secrets of RLHF Part I: PPO | RLHF에서 PPO를 쓸 때의 보상 설계와 학습 비용 장벽을 다루는 보고(초록 앞부분만 확인) |
| 2310.03716 | A Long Way to Go: Length Correlations in RLHF (Singhal 외) | 보상 향상의 상당 부분이 응답 길이 증가로 설명된다고 보고. 순수 길이 보상만으로 RLHF 이득 대부분을 재현 |
| 2312.09244, 2310.02743 | Reward Model Ensembles (Eisenstein 외, Coste 외) | RM이 과소 규정되어 분포 이동 시 서로 다른 보상을 주고, 앙상블이 과최적화를 줄이지만 없애지는 못한다고 보고 |
| 2310.12036 | IPO, A General Theoretical Paradigm (Azar 외) | RLHF와 DPO의 두 가정(쌍 선호를 점별 보상으로 대체, RM의 일반화)을 분석하고 ΨPO를 도입 |
| 2402.01306 | KTO (Ethayarajh 외) | 쌍 선호 대신 이진 신호로 전망 이론 기반 효용을 최대화 |
| 2402.14740 | Back to Basics: REINFORCE style optimization for RLHF (Ahmadian 외) | RLHF에서 PPO의 많은 요소가 불필요하다며 REINFORCE 계열이 PPO를 능가한다고 보고 |
| 2403.17031 | The N+ Implementation Details of RLHF with PPO (Huang 외) | TL;DR 요약에서 규모에 따른 RLHF 거동을 공개적으로 재현하고 20개 넘는 구현 세부를 열거 |
| 2403.13787 | RewardBench (Lambert 외) | 보상 모델 자체의 평가 벤치마크 |
| 2405.14734 | SimPO (Meng 외) | 참조 모델 없이 평균 로그 확률을 암묵 보상으로 쓰고 목표 마진 도입 |
| 2402.03300, 2503.20783 | DeepSeekMath(GRPO), Dr. GRPO | 가치 함수와 RM 없이 그룹 상대 이점을 쓰는 RL. 이 저장소 `dr_grpo/`가 길이·표준편차 정규화 편향을 분석 |
| 2501.12948 | DeepSeek-R1 | 검증 가능한 보상을 쓰는 RL. 이 저장소 `deepseek_r1/` |

## 3. 자료 표 (GitHub API, 2027-01-02)

| 저장소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `openai/following-instructions-human-feedback` | 없음(GitHub가 라이선스 미표기) | 약 1.26k | 2022-12-11 | 모델 카드(`model-card.md`)와 공개 NLP 과제의 모델 출력 표본(CSV 8개, `automatic-eval-samples/`)만 있고 **학습 코드, 데이터, 가중치는 없음**. 이 폴더는 HEAD `5c0534c`(2022-01-27 커밋)를 `repo/`에 얕게 clone해 파일 목록만 확인했고 실행하지 않음 |

README는 API 분포용 라벨링 지침과 독성 라벨링 지침을 구글 문서 링크로만 제공합니다(내용은 받지 않음).

## 4. 이 저장소 안에서의 위치

- `ppo/`: PPO 클립 목적의 기울기 성질. 이 논문의 RL 단계는 그 목적에 **토큰별 KL 보상과 RM 보상**을 넣은 것입니다. `ppo/`의 "클립은 비율을 가두지 못한다"는 발견이 이 논문의 PPO 단계에도 그대로 적용됩니다(`03` §4).
- `gae/`: 이 논문은 부록 C.4에서 GAE에 할인을 쓰지 않는다고만 적고 λ는 적지 않았습니다. `gae/`의 유한 구간·절단 처리 논의가 여기서는 "응답 끝에서 에피소드가 끝나는 밴딧"이라 절단 문제가 없습니다.
- `reward_hacking_definition/`: 식 (2)의 KL 벌점은 RM(대리 보상)을 과최적화하지 못하게 하는 장치입니다. 그 폴더의 정의 1(해킹 불가능)은 "대리 보상과 참 보상의 정책 순서가 같은가"를 묻고, 이 논문의 대리(RM)와 참(사람 선호)은 정책 집합 전체에서 그 조건을 만족한다는 증거가 없습니다(`04` C9).
- `gpt3/`: 기반 모델과 계산량 기준(3,640 petaflops/s-일)의 출처.
- 이 저장소에 `dpo/`는 아직 없습니다. DPO와의 관계는 `03` §3(최적해)에서 닫힌 식으로만 연결했고, `dpo/`가 생기면 그쪽 02·04에서 식 (2)의 최적해를 인용하도록 권합니다.
