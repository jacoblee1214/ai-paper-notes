# 02. 계보, 이후 문헌, 자료

## 1. 계보

| 줄기 | 출처 | 이 논문이 가져온 것 |
|---|---|---|
| RLVR과 GRPO | Lambert 외 2024(Tulu 3), DeepSeekMath(Shao 외 2024, GRPO), DeepSeek-R1(Guo 외 2025) | 정답 일치 보상과 그룹 상대 이점. 논문은 이 보상만 바꾸고 나머지를 고정합니다(§2.1, 부록 A.1) |
| 약한 감독 | Zuo 외 2025(TTRL: 테스트 시점 다수결 보상), Zhao 외 2025b, Prasad 외 2024(ScPO), Zhang 외 2025(EMPO) | 다수결·일관성을 보상으로 쓰는 계열. 논문은 여기서 정보를 더 뺀 형식·무작위·틀린 라벨 보상으로 한계를 밉니다(§2.2, §6) |
| 적은 라벨 | Wang 외 2025b(1-shot RLVR) | 라벨 하나로 오른다는 결과. 같은 모델들에 다시 돌려 Qwen 외 모델에서 약함을 보입니다(그림 15, 부록 E) |
| "RL은 기존 능력을 끌어낸다" | Liu 외 2025, Gandhi 외 2025, Yue 외 2025(`../rl_incentivize_reasoning/`), AI 외 2025 | 본문이 이 가설의 "더 극단적인" 증거로 자기 결과를 놓습니다(§2.2 끝) |
| 클리핑의 탐험 억제 | Yu 외 2025(DAPO, `../dapo/`) | 정답 라벨에서 클리핑이 탐험을 줄이고 활용을 늘린다는 직관. 논문은 이를 무작위 보상에 적용합니다(§4 끝) |
| 기반 모델의 사전 행동 | Dr. GRPO(Liu 외 2025, `../dr_grpo/`: Qwen2.5가 RL 전에 이미 질문 응답·반성을 보임) | "코드 추론" 같은 사전 행동이 RL 결과를 좌우한다는 같은 방향의 가설 |

## 2. 가까운 대안과 이후 문헌

2027-01-02에 arXiv API(curl)로 제목·초록·코멘트를 확인했고 ICML 2026 공식 JSON으로 학회를 확인했습니다. **아래 표는 초록 수준의 확인입니다. 세 후속 논문의 PDF를 같은 날 받아 수치가 나오는 표·그림만 같은 방법(문항 수 환산, 정확 검정 범위)으로 검산했습니다(`03` §11, 본문 전체 정독은 아님).** 요약: (1) 2507.10532는 같은 Qwen2.5-Math-7B의 MATH-500이 디코딩 설정에 따라 48.8%에서 72.2%까지 움직임을 보여 이 논문의 기반 기준선(49.4, 52.6)이 낮은 쪽이고, 최선 기준선 72.2보다 이 논문의 무작위 보상 끝값(70.8)이 7문항 낮음을 뜻합니다. 접두 40%로 문제를 복원하는 문항이 Qwen2.5-Math-7B 196/500, Llama3.1-8B 3/500입니다. (2) 2512.16912는 같은 설정의 독립 실행 6개씩에서 클리핑 켬과 끔의 끝 - 시작이 +3.7점 대 +4.6점(p = 0.41)으로 구별되지 않아 이 논문의 "클리핑이 원인"을 재현하지 못했고, 시작점이 65–67%라 이득이 작습니다. (3) 2601.11061의 표 1은 산술이 맞고(85.16% = 109/128), "wrong→right" 선택이 표집 잡음과 섞이는 한계가 있습니다.

| arXiv | 제목(학회) | 이 논문과의 관계(초록 기준) |
|---|---|---|
| 2507.10532 | Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination (AAAI 2026) | **교란 주장.** 무작위·틀린 보상의 이득이 Qwen2.5에서만 나오는 것은 Qwen2.5가 MATH-500, AMC, AIME 같은 널리 쓰는 벤치마크에 오염됐기 때문일 수 있다고 주장하고, 누출 없는 산술 문제 생성기(RandomCalculation)에서는 정확한 보상만 기반의 경계를 넘고 무작위·틀린 보상은 넘지 못한다고 보고. 이 논문 결론을 가장 직접 흔드는 후속이며, 이 분석의 오염 확인(`03` §9.2: 학습 집합과 MATH-500의 정확 일치 3문항)은 학습 집합 쪽 한 경로일 뿐 사전학습 오염은 확인하지 못합니다 |
| 2512.16912 | Exploration vs Exploitation: Rethinking RLVR through Clipping, Entropy, and Spurious Reward (ICLR 2026) | **기제 지지와 수정.** 스푸리어스 보상에서 클리핑 편향이 정책 엔트로피를 낮춰 더 확신 있는 출력을 낳지만 엔트로피 최소화만으로는 이득이 없다고 보고하고, 오염된 설정을 넘어서는 이득을 설명하는 보상 불일치 모형을 제안. 이 논문의 §4 가설(클리핑 편향)을 받아 엔트로피 쪽으로 정밀화한 형태 |
| 2601.11061 | Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts in LLMs (ICML 2026 포스터, 공식 JSON id 63951) | **기제 대안.** 스푸리어스 RLVR이 답 토큰 perplexity는 낮추고 프롬프트 쪽 일관성은 떨어뜨린다는 "Perplexity Paradox"를 보이고, 중간 층(L18–20)의 기억 회로(Anchor-Adapter)를 경로 패칭으로 찾아 MLP 키를 조절하면 성능이 양방향으로 움직인다고 보고. 이 논문의 "코드 추론" 설명과 다른 "기억 지름길" 설명 |
| 2504.13837 | Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (NeurIPS 2025 구두) | 같은 쟁점의 평가 쪽 논문. 이 저장소 64번(`../rl_incentivize_reasoning/`)이 분석했습니다 |

- 이 논문은 v2의 참고문헌에서 Yu 외 2025(DAPO)와 TTRL, 1-shot RLVR을 직접 잇습니다. 위 세 후속 논문은 v2 참고문헌에 없습니다(본문 텍스트에서 제목 "Reasoning or Memorization"과 번호 2507.10532를 찾아 0건). v2 본문에서 "contamination"은 부록 D의 한 문장과 그림 13 캡션에만 나옵니다. AIME25가 모든 모델의 출시 뒤에 만들어진 시험이라 오염을 통제하는 자원이라는 서술입니다. 곧, 저자는 MATH-500에서의 사전학습 오염 가능성을 직접 다루지 않았습니다.
- Qwen2.5-Math의 MATH-500 오염 의혹을 다룬 후속은 위 2507.10532와 2601.11061입니다(후자는 기억 회로). 검색어는 `abs:"spurious rewards" AND abs:RLVR`, `abs:"random rewards" AND abs:Qwen`, 제목 검색 두 번이며 arXiv API 호출은 다섯 번입니다. 웹 검색은 하지 않았습니다.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 학습 프레임워크 | TTRL 저장소(PRIME-RL/TTRL)에서 갈라졌고 그 바탕은 OpenRLHF입니다(저장소 README 감사의 글). 비동기 평가 등을 더했습니다 |
| 학습 데이터 | DeepScaleR(Luo 외 2025), 40,315행. 다수결 라벨 자료는 모델별로 저장소에 포함(`code/data/DeepScaleR_mv_labeled_*`) |
| 평가 집합 | MATH-500 500문항(`MATH-TTT`), AMC 83문항, AIME24·AIME25 각 30문항(`code/data`의 test.json, `04` D6) |
| 채점기 | `ttrl/verifier/qwen/`의 Qwen 평가 파서·`grader`(SimpleRL 계열) |
| 공개 체크포인트 | Hugging Face 컬렉션 `stellalisy/spurious-rewards`(README 링크. 이 분석은 열지 않음), W&B 재현 기록 `rx31/SpuriousRewardRLVR`(열지 않음) |


## 5. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2506.10947, 제출 2025-06-12, v2 2026-02-25(41쪽). 라이선스 **CC BY-NC-SA 4.0**(abs 페이지 `creativecommons.org/licenses/by-nc-sa/4.0/`, 2027-01-02 확인) |
| 학회 | **ICML 2026 포스터.** 공식 JSON `icml.cc/static/virtual/data/icml-2026-orals-posters.json`(2027-01-02 받음)에서 제목이 일치하는 항목 1개: id 61082, `/virtual/2026/poster/61082`, decision "Accept (regular)", eventtype Poster, OpenReview `tqTNOpkP5j`. 같은 JSON에 2601.11061도 있음(id 63951) |
| 공식 코드 | github.com/ruixin31/Spurious_Rewards, 커밋 `33b9f85d5b09`(2025-06-13), 별 373, 포크 21, 만든 날 2025-05-27, GitHub `pushed_at` 2025-07-29. **LICENSE 없음**(GitHub API license: null). GitHub 표시 크기 16.7 MB, 얕은 clone은 256 MB(`code/data`가 241 MB) |
| 저장소 구성 | `code/ttrl/`(학습·평가 코드), `code/scripts/`(학습 스크립트 4개, 평가 `eval_checkpoint.py`, 다수결 라벨링), `code/data/`(DeepScaleR, 다수결 라벨 자료 16종, AIME·AMC·MATH 평가 집합), `figs/`, `paper/` |
| 공개되지 않은 것 | 클리핑 제거 변형과 γ 변형, 복합 보상, 그림 10의 시드별 설정 스크립트, 실행별 문항 정답 여부, 학습 로그(W&B는 링크만) |
| 프로젝트 페이지 | README의 Notion 사이트(열지 않음) |
