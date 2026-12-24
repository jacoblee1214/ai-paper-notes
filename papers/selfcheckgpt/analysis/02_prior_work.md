# 02. 계보와 관련 분석

## 1. 계보

- **토큰 확률로 확신을 재는 흐름(grey-box):** 이 논문의 기준선입니다(Yuan et al. 2021 BARTScore, Fu et al. 2023 GPTScore, Xiao & Wang 2021, Malinin & Gales 2021, §2.2). 말로 확신을 내게 하거나 값 헤드로 정오를 예측하는 쪽은 `lm_know_what_they_know/`(P(True), P(IK))와 `uncertainty_in_words/`(말한 확률)입니다.
- **일관성·다수결 흐름:** 자기 일관성 디코딩(Wang et al. 2023, `self_consistency/`)이 같은 문제를 여러 번 풀어 다수결을 취합니다. SelfCheckGPT는 이를 자유 서술의 **문장 단위 점검**으로 옮겼고 표본 간 불일치를 환각 신호로 씁니다. 바로 뒤에 같은 아이디어를 의미 군집 엔트로피로 정리한 것이 Semantic Uncertainty(Kuhn et al., ICLR 2023, 이 저장소에는 아직 폴더가 없습니다. 153번 예정)입니다. 이 논문 §2.2도 Kuhn et al.을 인용합니다.
- **사실성 평가:** 외부 증거를 찾는 사실 검증(Thorne et al. 2018, Guo et al. 2022, §2.3), 일관성 평가용 문항 생성·답변(MQAG, Manakul et al. 2023, 같은 저자), 요약의 NLI 기반 충실도(Maynez et al. 2020). 이 논문이 쓴 부품은 대부분 기존 도구입니다: RoBERTa BERTScore, T5 문항 생성과 Longformer 답변, DeBERTa-v3 MNLI, n-gram 개수 모형, 프롬프트.
- **이후:** FActScore(Min et al. 2023, 원자 사실 분해, 이 논문이 한계에서 후속으로 지목), 공식 README에 Llama2, Mistral 판정자의 Prompt 결과가 추가됨(`04` D4), 의미 엔트로피의 Nature 2024 판(Farquhar 외). 이 저장소 안에서 이후 문헌을 직접 확인하지는 않았습니다.

## 2. 구성 요소별 출처

| 요소 | 출처 | 이 논문에서의 변경 |
|---|---|---|
| BERTScore | Zhang et al. 2020 계열, RoBERTa-Large | 문장을 표본 문장과 최대 일치로 맞추고 1에서 뺌 |
| MQAG | Manakul et al. 2023(같은 저자) | 베이즈 + 답변가능성 soft count(식 19–21) 추가 |
| n-gram | 표준 언어 모형 | 표본 + R(+1)로 학습, 최대 −log p |
| NLI | Maynez et al. 2020 요약 충실도 | contradiction 확률, 문장 x 표본 쌍 평균 |
| Prompt | Luo et al. 2023(ChatGPT 일관성 평가) | 문장 단위 Yes/No 점수 |
| 데이터 | WikiBio(Lebret et al. 2016), GPT-3 생성 | 238 문단 문장 단위 주석 새로 만듦(공개) |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `lm_know_what_they_know/` | 자기 평가의 다른 길(P(True), 같은 질문의 자기 표본 5개를 함께 보는 변형 포함). 그쪽 03 §4가 보인 "구분력은 있으나 기저율 상수보다 Brier가 나쁜 과제가 있다"는 점검이 여기서는 AUC-PR 기저율 바닥(`03` §1)과 같은 종류입니다. P(True)를 쓰는 변형의 구분력은 AUC-PR과 Brier로 다르게 읽힙니다 |
| `consistency_dilemma/` | "생성할 때와 평가할 때 같은 개념을 같게 적용하는가"를 재는 설계의 약점(극성, 문항 군집, 모델 수준 상관 9개)을 보였습니다. 여기서는 문단 군집(ICC 0.33)과 평가자 극성(Prompt의 Yes/No 편향 GPT-3 55.3% 예 대 ChatGPT 46.5% 예, `03` §6)이 같은 계열의 점검 항목입니다 |
| `uncertainty_in_words/` | 모델이 자기 확신을 말하는 방식. 보정 지표(MSE, MAD)와 기준률 상수 대비 기술 점수를 쓴 것과 같은 식으로 여기서도 AUC-PR의 기술 점수를 냅니다(`03` §1) |
| `self_consistency/` | 같은 아이디어(여러 표본의 일치)를 정답 있는 추론에 쓴 원형. 표본 수 곡선의 수확 체감을 여기서도 확인합니다(`03` §5) |
| `verbal_confidence/`, `rmcb_confidence/`, `confidence_dichotomy/` | 말한 확신 계열의 기준률 바닥·보정 점검. 이 논문의 평가는 AUC-PR만 쓰고 보정은 재지 않습니다 |
| `dead_salmons/` | 통제 입력이 없으면 신호를 읽은 것인지 알 수 없다는 관점. SelfCheck 평가에 문단 정보만 가진 오라클과 문장 위치·길이 기준선이 없는 점을 같은 관점으로 봅니다(`03` §3, §4) |
| `semantic_self_verification/`, `judge_reporting/` | 판정자(NLI, ChatGPT)의 민감도·특이도를 점수에 넣는 보정. SelfCheck는 판정자 오류를 보정하지 않습니다 |


## 4. 자료 표

| 자료 | 주소 | 라이선스 | 규모 | 마지막 갱신 |
|---|---|---|---|---|
| 공식 코드 | github.com/potsawee/selfcheckgpt | MIT(LICENSE 파일, `gh api` 2026-12-24) | 별 633, 크기 1.2 MB, 릴리스 6개 | 마지막 push 2024-06-26(커밋 19b492a) |
| 주석 자료 | huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination | CC BY-SA 3.0(카드, 위키백과 유래) | 238 문단, dataset.json 5.1 MB, parquet 2.6 MB | v3 2023-05-05 |
| 논문 | arXiv:2303.08896v3(CC BY 4.0), Anthology 2023.emnlp-main.557 | arXiv CC BY 4.0, Anthology 판 ©ACL(Anthology 사이트 하단은 2016년 이후 CC BY 4.0) | 14쪽 | 2023-12-07 |

- 받은 것: `dataset.json`(5.1 MB)과 카드(`data/`, gitignore). 공식 코드는 `repo/`에 얕게 clone(1.6 MB)하고 정적으로만 읽었습니다.
- 데이터에는 문장·표본 텍스트와 사람 라벨만 있고 **방법별 점수(NLI, Prompt 등)와 GPT-3 토큰 확률은 없습니다.** 그래서 표 2의 방법 점수는 모델을 돌려야 얻을 수 있고(R 항목), 이 맥에서는 단어 개수만 쓰는 unigram 변형만 다시 구현했습니다.
