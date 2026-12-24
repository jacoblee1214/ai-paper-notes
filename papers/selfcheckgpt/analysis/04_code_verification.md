# 04. 논문 ↔ 코드 대조(D1–Dn)와 주장 판정(C1–Cn)

공식 코드: github.com/potsawee/selfcheckgpt, 커밋 `19b492a`(2024-06-26), MIT. 패키지(`selfcheckgpt/`: BERTScore, MQAG, n-gram, NLI, LLMPrompt, API prompt)와 데모 노트북이 전부이고, 표 2를 만드는 전체 평가 스크립트와 방법별 점수 파일은 없습니다. **정적으로만 읽었고 실행하지 않았습니다.** 모델 가중치, 의존 패키지(spaCy, transformers, bert_score)는 받지 않았습니다.

## 1. 대조 D1–D9

| # | 논문 | 코드 | 판정 |
|---|---|---|---|
| D1 | §5.4: premise = 표본 S^n, hypothesis = 문장 r_i("표본에 문장을 이어 붙임") | `SelfCheckNLI.predict`가 `batch_encode_plus([(sentence, sample)])`로 **문장을 첫째 입력, 표본을 둘째 입력**으로 넣음(`modeling_selfcheck.py` 369행 부근). README도 "the sentence and a sampled passage" | **순서가 반대일 가능성.** 논문 실험 시점의 코드와 같은지 알 수 없음. 순서를 바꿔 점수 변화를 보는 것이 R3 |
| D2 | 식 9: 3-class MNLI 모델에서 entailment와 contradiction logit만 softmax | `potsawee/deberta-v3-large-mnli`를 쓰고 "neutral is already removed", `probs[0][1]`을 P(contradict)로 읽음 | 가중치를 받지 않아 이 2-logit 헤드가 원 3-class의 두 logit과 같은지 확인 못 함. 식은 일치 |
| D3 | §5.5 프롬프트: "...Answer Yes or No:" | `SelfCheckLLMPrompt` 기본 템플릿은 "Answer Yes or No.\n\nAnswer: ", API 예제(`openai_gpt3_prompt.py`)는 "Answer Yes or No: "(논문과 같음). 표본의 개행을 공백으로 바꿈 | 논문과 같은 템플릿은 예제 스크립트뿐. 개행 치환은 논문에 없음. 매핑 Yes 0.0, No 1.0, 그 밖 0.5는 일치 |
| D4 | 판정 LLM은 GPT-3(davinci-003)과 ChatGPT(gpt-3.5-turbo)만 | README 표에 Llama2-7B/13B-chat, Mistral-7B-Instruct-v0.2 결과(89.05–91.91 NonFact, Pearson 61.5–75.4) 추가 | 논문 밖의 저자 보고 수치. 논문 표 2에 없고 구간·설정이 README에 없음. 인용 시 "공식 README" 표기 필요 |
| D5 | 식 1: BERTScore B(., .) 종류 미지정 | F1, `rescale_with_baseline=True`, 표본 문장 중 길이 3 토큰 이하는 제외 | 논문에 F1·재스케일·필터 기술 없음(재현 시 결과가 달라질 수 있음) |
| D6 | §5.2·부록 B: 문장당 문항 수 미지정, β1=β2=0.8, α 기반 soft count | `num_questions_per_sent=5`(예제 기본), `bayes_with_alpha`가 식 21(`gamma1=β2/(1−β1)`, `gamma2=β1/(1−β2)`)과 일치 | 식은 일치. 문항 수 5는 논문에 없음(읽은 범위: `method_bayes_with_alpha`, `method_simple_counting`) |
| D7 | 식 7, 8: n-gram을 표본 + R로 학습하고 R은 +1 | `SelfCheckNgram`이 `add(passage)`와 `add(sample)`을 하고 평활 `k=0`, 소문자, spaCy 토큰. `max_neg_logprob`은 문장의 최소 log p | 일치. **토큰화(spaCy 단어 + 구두점, 소문자)는 논문에 없음.** 우리 정규식 근사가 표 2의 비사실 85.63을 그대로 재현(`03` §4) |
| D8 | AUC-PR(표 2) | 데모 노트북: sklearn `precision_recall_curve`, `auc(R, P)`(사다리꼴), 비사실* = 평균 라벨 0.99 미만 문단의 major(>0.99) 양성 | 우리 구현의 사다리꼴 면적이 sklearn과 일치(차이 0). 비사실*의 정의가 코드에서 확인됨 |
| D9 | 자료 공개 | HF 카드: 238 문단, 문장·표본·주석 포함. v3(2023-05-05)에 238 ID. v1은 65 ID(Drive 목록) | 주석자별 라벨과 201 문장의 이중 주석 표시가 없음(κ 재계산 불가). GPT-3 토큰 확률도 없음(grey-box 행 재계산 불가) |

- 결과 파일 크기(`data/`): `dataset.json` 5.1 MB 하나. 공식 코드 clone 1.6 MB.
- 저장소 오탈자·정리: 데모 노트북 4개와 README 표가 논문 표 2와 같은 수치를 인용함. 릴리스 6개(0.1.4–0.1.7), 마지막 push 이후 2년 가까이 갱신 없음.

## 2. 주장 판정 C1–C9

| # | 주장(위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | SelfCheckGPT가 grey-box(GPT-3 확률)보다 문장 수준에서 낫다, Prompt와 NLI는 크게(§7.1 3), 표 2) | **지지(NLI, Prompt)**, 부분(BERTScore, QA, Unigram) | NLI·Prompt가 grey-box 최고 대비 NonFact +5.0, +5.9, 사실 +12.1, +13.1(5/5 열 이김). BERTScore, QA는 NonFact에서 grey-box 최고(87.51)보다 낮고 Unigram도 −1.9. "대부분의 설정에서"는 어느 grey-box 행과 비교하느냐에 따라 3/5–4/5(`03` §1, §7) |
| C2 | 모든 변형이 문단 순위에서 다른 기준선보다 "훨씬" 낫다(§7.2) | **BERTScore, QA에 대해 약함** | BERTScore Pearson +1.1(최고 grey-box 대비 +0.35, r12 전 범위에서 p ≥ 0.5), QA는 r12 ≤ 0.8에서 구분 안 됨(`03` §7) |
| C3 | 대리 LLM은 grey-box보다 눈에 띄게 나쁘다, 다른 대리는 무작위 근처(§7.1 2), 표 8) | 부분 | AUC-PR은 맞으나 문단 상관은 36행 중 23행이 음수, 17행은 유의한 음수(무작위가 아니라 반대 방향, `03` §6) |
| C4 | 변형 순서 Prompt > NLI > Unigram > QA > BERTScore가 모든 열에서 성립(암묵) | 부분 | 비사실*에서 BERTScore(45.96)가 NLI(45.17)와 Unigram(41.04)보다 높음. 비사실 이웃 격차 일부는 반폭(±3–6) 안(`03` §4) |
| C5 | 표본이 많을수록 좋고 이득이 줄어든다(그림 7, 8) | **지지**(unigram 변형) | 비사실 AP 76.9(N=1) → 83.4(N=4) → 85.7(N=20), 사실 AP는 N=20까지 오름(`03` §5). 변형별 곡선은 모델이 필요해 확인 못 함 |
| C6 | 자기 표본이 외부 참고 문단만큼 좋다(BERTScore, QA, §7.3) | 부분 | 점추정은 비슷하나 구간이 없음. NLI·Prompt는 참고 문단이 문단 상관을 +4.7–7.6 올림. 참고 문단은 WikiBio 첫 문단뿐이라 외부 지식의 상한이 아님(`03` §6) |
| C7 | GPT-3가 자기 글을 자기가 점검할 수 있다(표 4) | 부분 | N=4에서 73.11/74.69가 unigram N=20(64.71/64.91)보다 높음. 그러나 표 2의 최고치는 **다른 모델**(ChatGPT)이 판정한 것이고, ChatGPT 대비 차이는 r12 ≤ 0.9에서 구분 안 됨(`03` §6) |
| C8 | 주석 신뢰도가 moderate–substantial(κ 0.595, 0.748, §6) | 약함 | 201 문장(10.5%)에서 재고 근사 구간 ±0.10. 나머지 89.5%는 한 사람. 불일치를 더 나쁜 라벨로 정해 비사실 쪽으로 치우침. 원자료 없어 재계산 불가 |
| C9 | 첫 zero-resource black-box 환각 검출이며 일반 LLM 응답의 환각을 처음 분석(§1) | **판정 불가(우선권 주장)** | 같은 저자 Manakul 2023(MQAG)이 일관성 평가의 원형이고 Kadavath 2022가 같은 해 자기 평가를 보였으나(이 저장소 `lm_know_what_they_know/`), 그쪽은 로짓이 필요. 인용 시 "to the best of our knowledge"를 유지 |

## 3. 인용 판정

- **인용해도 됨:** 표 2의 상대 순위 중 "Prompt와 NLI가 GPT-3 확률 기반 grey-box와 대리 LLM보다 크게 앞선다"(WikiBio-GPT-3 238 문단, 개인 전기 문단 한정). 공개 주석 자료의 기준률 72.96 / 29.72 / 27.04와 문장 수(761/631/516).
- **쓰지 말 것:** "모든 변형이 문단 순위에서 훨씬 낫다", "Prompt가 NLI보다 convincingly best", "대리 LLM은 무작위 수준", 표 2의 소수점 한 자리 차이에 기대는 변형 순위.
