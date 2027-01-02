# 02. 계보, 이후 문헌, 자료

## 1. 계보

| 줄기 | 출처 | 이 논문이 가져온 것 |
|---|---|---|
| pass@k 추정량 | Chen 외 2021(Codex, arXiv:2107.03374) | 식 2의 불편 추정량과 "k개 중 하나라도 통과" 정의. 논문은 이를 코드에서 검증 가능한 모든 과제로 넓혔습니다(§2.2) |
| 반복 표집의 coverage | Brown 외 2024(Large Language Monkeys, arXiv:2407.21787) | 큰 k로 표집하면 coverage가 계속 오른다는 관찰, 수학 우연 정답 점검 방식(§3.1에서 "Following Brown et al.") |
| RLVR과 zero-RL | Lambert 외 2024(Tulu 3), DeepSeek-R1(arXiv:2501.12948), DeepSeekMath(arXiv:2402.03300, GRPO) | 정답 일치 보상, 기반 모델에 SFT 없이 바로 RL하는 zero 설정(§2.1). 평가 대상 체크포인트는 SimpleRLZoo, Oat-Zero, DAPO, Code-R1, DeepCoder, EasyR1 |
| RL이 기존 능력을 증폭한다는 선행 관찰 | Liu 외 2025a(Oat-Zero 블로그), Zhao 외 2025b, Shah 외 2025(사전학습 중 반성), DeepSeekMath | 반성 행동이 기반 모델에서 나온다는 관찰(§6). 논문은 "반성만이 아니라 **모든** 추론 경로가 기반에 있다"로 확장합니다 |
| 다양성 붕괴 | Dang 외 2025("Assessing diversity collapse in reasoning") | pass@k가 RL 뒤 떨어진다는 관찰(0.5B, GSM8K, 한정). 논문은 기반 대 RL 쌍으로 체계화했다고 주장합니다(§6, 부록 B) |
| RL 알고리즘 | PPO, GRPO, RLOO, ReMax, Reinforce++, DAPO | 여섯 알고리즘을 VeRL에서 같은 설정으로 비교(§4.3) |

## 2. 가까운 대안과 이후 문헌

2027-01-02에 arXiv API(curl)로 제목·초록·코멘트를 확인했습니다. **아래 표는 초록 수준의 확인입니다. ProRL, CoT-Pass@K, Invisible Leash 세 편은 같은 날 PDF의 곡선·표를 읽어 `03` §9에서 검산했습니다(본문 전체 정독은 아님).**

| arXiv | 제목 | 이 논문과의 관계(초록 기준) |
|---|---|---|
| 2505.24864 | ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models | **반박.** KL 제어, 참조 정책 재설정, 다양한 과제로 오래 학습하면 기반이 아무리 표집해도 못 푸는 경우를 포함해 pass@k에서 기반을 일관되게 앞선다고 주장. 이 논문이 §4.4에서 "RL 스케일링은 미래 과제"라고 남긴 부분에 직접 답합니다 |
| 2506.14245 | Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs | **측정 비판.** pass@k 실험을 다시 해 RLVR이 경계를 넓힌다고 주장. 최종 답이 아니라 추론 과정까지 맞아야 성공으로 세는 CoT-Pass@K를 도입. 이 논문의 우연 정답 문제(`03` §5)와 정면으로 닿습니다 |
| 2507.14843 | The Invisible Leash: Why RLVR May or May Not Escape Its Origin | **지지와 정밀화.** 문항별로 검증된 성공의 "지지 집합"을 맞춰, 평가한 모델 수준 집계에서 잃는 문항이 얻는 문항보다 많다고 보고. 이 논문의 집합 분석(표 2)을 체계화한 형태 |
| 2508.10751 | Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models | **처방.** pass@k 자체를 보상으로 학습해 탐험 능력이 좋아진다고 보고. 이 논문이 제안한 "표본 효율 대 능력 경계" 구분을 학습 목적으로 바꿈 |
| 2507.13266 | QuestA: Expanding Reasoning Capacity in LLMs via Question Augmentation (ICLR 2026) | **처방.** 학습 중 부분 풀이를 주어 난이도를 낮춰 pass@1과 pass@k를 함께 올린다고 보고. 이 논문 v5가 인용함(Li 외 2025) |
| 2505.22756 | Decomposing Elements of Problem Solving: What "Math" Does RL Teach? | **기제.** GRPO는 이미 아는 문제의 실행 안정성을 높이는 "temperature distillation"이고, 새 문제에서는 계획 능력 부족으로 "coverage wall"에 막힌다고 보고. 이 논문의 §5 논의와 같은 방향 |
| 2509.06941 | Outcome-based Exploration for LLM Reasoning | **처방.** 결과 기반 RL이 학습 집합에서도 생성 다양성을 줄이고 그 손실이 풀지 못한 문제로 번진다고 분석하고, 최종 결과 기준 탐험 보너스를 제안 |
| 2504.07912 | Echo Chamber: RL Post-training Amplifies Behaviors Learned in Pretraining (COLM 2025) | **지지.** 처음부터 학습한 모델에서 RL이 사전학습 혼합물의 지배적 출력 분포로 수렴해 그 패턴을 증폭한다고 보고 |
| 2507.10532 | Reasoning or Memorization? Unreliable Results of RL Due to Data Contamination (AAAI 2026) | **교란.** Qwen2.5가 MATH-500, AMC, AIME 같은 널리 쓰는 벤치마크에 오염돼 있다고 보고. 이 논문의 기반은 Qwen2.5가 대부분이라 **기반의 큰 k 곡선이 암기로 부풀려졌을 가능성**과 RL이 그 암기를 꺼내는지 여부가 남는 질문 |
| 2506.10947 | Spurious Rewards: Rethinking Training Signals in RLVR | **교란(같은 계열의 분석).** 무작위·틀린·형식 보상으로도 Qwen2.5-Math의 MATH-500이 오른다고 보고하며, 이 논문의 기반 곡선과 같은 Qwen2.5가 사전 행동(코드 추론)에 기대 큰 이득을 낼 수 있음을 뜻합니다. 별도 분석(`../spurious_rewards/`)에서 그림 1의 큰 증분은 견고하지만 기반 프롬프트 기준선이 결과를 좌우함을 확인했습니다 |

이 표에서 **ProRL, CoT-Pass@K, 오염 논문**이 이 논문의 결론을 가장 크게 흔든다고 초록은 말합니다. **ProRL, CoT-Pass@K, Invisible Leash의 곡선과 표를 같은 방법(끝 격차의 문항 수 환산, 쌍 검정 범위)으로 검산한 결과(2027-01-02, `03` §9):** 세 편 모두 수학에서 이 논문의 방향(Minerva·Olympiad 같은 큰 벤치마크에서 RL이 기반을 못 넘는 견고한 패널이 있음)을 확인하고, 반박은 수학이 아니라 기반이 형식에서 실패하는 Reasoning Gym 과제(ProRL)와 LLM 검증자가 기반 풀이를 기각하는 CoT-Pass@K의 격차에서 옵니다. AIME24의 1–4문항 끝 격차는 논문 사이에서 부호가 바뀝니다(같은 Qwen2.5-32B 대 DAPO-Qwen-32B에서 Yue 외 기반 +2문항, Wen 외 RL +1문항). 오염 논문(2507.10532)은 읽지 않았습니다.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 평가 코드 | SimpleRL-Zoo 저장소(hkust-nlp/simpleRL-reason, MIT)의 평가 코드가 기반(저장소 README 감사의 글). 채점기는 `grader.py`의 `math_equal` |
| 체크포인트 | SimpleRLZoo(GRPO), Oat-Zero-7B(sail), DAPO-Qwen-32B(BytedTsinghua-SIA), Code-R1, DeepCoder-14B-Preview, EasyR1 Qwen2.5-VL, Magistral-Medium-2506(API) |
| 코드 평가 | DeepCoder 평가 스크립트(rllm, verl 기반. 저장소 `code/DeepCoder/`) |
| RL 학습 | VeRL(HybridFlow, arXiv:2409.19256). 학습 스크립트와 설정은 공개 저장소에 없습니다(`04` D6) |


## 5. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2504.13837, 제출 2025-04-18(v1 본문 표기 2025-04-21)–v5 2025-11-24. 분석 판 v5(31쪽). 라이선스 CC BY 4.0(abs 페이지 `creativecommons.org/licenses/by/4.0/`, 2027-01-02 확인) |
| 학회 | NeurIPS 2025 구두. 공식 JSON `neurips-2025-orals-posters.json`에서 제목 일치 항목 3개(구두 2, 포스터 1). 구두는 id 119945(`/virtual/2025/oral/119945`, sourceurl NeurIPS.cc/2025/Conference)와 id 130319(멕시코시티 현장 항목), 포스터 119944, decision은 모두 "Accept (oral)". arXiv 코멘트에는 "ICML 2025 AI4MATH workshop best paper"가 있으나 공식 목록으로 확인하지 못했습니다 |
| 공식 코드 | github.com/LeapLabTHU/limit-of-RLVR, 커밋 `79c348f`(2026-07-27), 별 358, 포크 22, 크기 21.9 MB(PDF·GIF 포함). **저장소 자체의 LICENSE 파일 없음**(GitHub API license: null). `code/DeepCoder/verl/LICENSE`만 있음. 2025-04-21 생성 |
| 저장소 구성 | `math/`(평가 스크립트, 수학 벤치마크 데이터, `pass@k.py`), `code/DeepCoder/`(평가 스크립트, rllm 기반), README, 논문 v2 PDF(2025-05-19 판) |
| 공개되지 않은 것 | 문항별 정답 여부, 표본 출력, 학습 스크립트·설정(표 3·4, 그림 5·6·8·14–16·18), 체크포인트 사본(기존 공개 체크포인트를 가리킴) |
| 프로젝트 페이지 | limit-of-RLVR.github.io (본문 초록·요약 수준, 이 분석은 열지 않음) |
