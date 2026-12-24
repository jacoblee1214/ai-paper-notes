# 02. Semantic Uncertainty: 계보와 관련 연구

## 1. 이 논문이 서 있는 곳

| 구성 요소 | 출처 | 이 논문이 한 일 |
|---|---|---|
| 예측 엔트로피 PE(식 1), 분산·상호정보 | Gal 2016, Kendall & Gal 2017(§2) | 그대로 쓰고 기준선으로 둠. 상호정보는 안 씀(§2) |
| 길이 정규화 로그 확률 | Murray & Chiang 2018, Malinin & Gales 2020(§2, §3.3) | 단일 모델 판으로 기준선 구현(앙상블 없음). 길이 정규화를 "표현 길이와 불확실성의 독립 가정"으로 해석(§3.3) |
| 자기 평가 p(True), P(IK) | Kadavath 외 2022, Lin 외 2022a(§2) | p(True)를 OPT 30B에 10-shot으로 구현(원 논문은 52B 비공개 모델 20-shot). 학습이 필요한 방법은 비교에서 제외(§5) |
| 어휘 유사도 | Fomicheva 외 2020(§6) | 표본 간 평균 Rouge-L을 기준선으로 구현 |
| 양방향 함의로 의미 동치 | 텍스트 함의·패러프레이즈 계열(Androutsopoulos 2010, Padó 외 2009 등, §5) | **새로운 점**: 이것을 군집화 단위로 삼아 표본 확률을 군집 단위로 합산(식 2). 논문이 "처음 적용"이라고 밝힘(부록 B.2) |
| NLI 모델 | DeBERTa(He 외 2020a), MNLI(Williams 외 2017)(§4) | 문맥(질문) 포함 두 방향 분류 |
| 정답 예측의 AUROC | Filos 외 2019(§6) | 교정 지표(Brier, ECE) 대신 사용: 의미 확률을 못 구하므로(§6) |

핵심 신규성은 둘입니다. (1) 확률 질량을 의미 군집 단위로 합산하는 정의(식 2–3). (2) 그것을 단일 모델, 비지도, 수정 없는 모델에서 쓰는 군집화 절차. 엔트로피라는 틀과 NLI 모델은 기존 것입니다.

## 2. 이후 문헌이 바꾼 것 (Nature 2024 판 포함)

**Farquhar, Kossen, Kuhn, Gal. "Detecting hallucinations in large language models using semantic entropy." Nature 630, 625–630 (2024-06-19; Crossref DOI 10.1038/s41586-024-07421-0, CC BY 4.0).** 같은 그룹의 후속이고 공식 코드는 새 저장소(`jlko/semantic_uncertainty`)로 옮겨졌으며 구 저장소 README가 "deprecated"라고 밝힙니다(2024-06). 아래 비교는 Nature 본문(2026-12-24에 내려받아 읽음)과 ICLR 판 v3·구 저장소 코드를 대조한 것입니다. Nature의 부록·보충 자료와 신 저장소 코드는 읽지 못했습니다.

| 항목 | ICLR 2023 (이 논문) | Nature 2024 | 근거 |
|---|---|---|---|
| 엔트로피 추정량 | 식 4: 서로 다른 군집 ∣C∣개에 대해 −(1/∣C∣)Σ log p(C_i) | 식 5: **Rao–Blackwell화** −Σ P(C_i) log P(C_i), P(C_i) = 군집 질량 / Σ 군집 질량(합 1로 정규화) | Nature "Computing the semantic entropy" |
| 정규화 | 없음. 길이 정규화 확률이면 군집 질량이 1을 넘을 수 있음 | "정규화를 안 하면 길이 정규화 때문에 군집 확률이 1을 넘어 퇴화한다"고 명시 | 같은 절, 우리 `03` §4 |
| 불편성 주장 | 식 4를 "불편 추정량"이라 서술 | 해당 서술 없이 식 5를 주 추정량으로 사용 | 우리 `03` §3: 식 4는 M ≥ 3에서 편향 |
| 이산 의미 엔트로피 | 없음 | 있음: 군집별 표본 비율로 계산해 토큰 확률이 필요 없음(GPT-4 실험에 사용) | Nature "discrete" |
| 군집화 규칙 | Algorithm 1(인쇄본은 break 없음), NLI는 문맥 포함 | 이미 만든 군집의 **첫 구성원**과만 비교("추이성 덕분"), 군집 없으면 새 군집 | Nature "Clustering by semantic equivalence" |
| NLI | DeBERTa-large-MNLI | DeBERTa-large-MNLI 또는 범용 LLM(GPT-3.5 등)의 함의 판정 | 같은 절 |
| 생성 단위 | 짧은 구(TriviaQA, CoQA) | 문장 길이(평균 96±70자) 답, 문맥 없는 질의, 모델은 지시 튜닝(LLaMA 2 Chat 7–70B, Falcon Instruct 7·40B, Mistral Instruct 7B) 및 GPT-4(FactualBio 전기) | Nature "Tasks" |
| 자료 | TriviaQA, CoQA | TriviaQA, SQuAD 1.1, BioASQ, NQ-Open, SVAMP, FactualBio | 같은 절 |
| 표집 | 다항 표집, 질문당 10개, 온도 0.5(그림 3b에서 최적) | 온도 1, nucleus 0.9, top-K 50. 정확도 평가용 답은 온도 0.1 한 개 | Nature "Generating" |
| 지표 | AUROC | AUROC와 **AURAC**(점수가 높은 질문에 답하지 않을 때의 정확도 곡선 아래 면적) | Nature "Detecting confabulations" |
| 헤드라인 | OPT 30B에서 AUROC 0.83(TriviaQA) | 모델·자료 평균 0.78–0.81 안정 범위를 보고(본문) | Nature "Semantic entropy performs well..." |
| 용어 | 불확실성 추정 | "confabulation"(틀리고 임의적인 생성)만 겨냥. 일관되게 틀린 답은 대상 밖 | Nature Abstract·Main |

이 노트의 최소 구현이 두 판을 모두 담는 이유가 이 표입니다: `se_eq4`가 ICLR 식 4, `se_shannon`이 Nature 식 5, `se_discrete`가 이산 판, `se_official_code`가 ICLR 구 저장소의 실제 계산입니다.

## 3. 같은 문제를 다르게 푼 이후 연구 (초록 수준으로만 읽음)

| 연구 | 한 줄 | 이 논문과의 관계 |
|---|---|---|
| Lin, Trivedi, Sun (arXiv:2305.19187, TMLR 2024) | 블랙박스 LLM의 UQ를 불확실성(입력당 분산)과 신뢰(특정 응답)로 구분, 여러 측정 제안 | 같은 "표본 간 일관성" 계열, 확률 접근 불필요 |
| Duan 외 SAR (arXiv:2307.01379, ACL 2024) | 의미에 기여하는 토큰에 더 큰 가중을 주어 UQ | 이 논문이 한계로 둔 "토큰 중요도 불균일"(§4.1)을 직접 다룸 |
| Xiong 외 (arXiv:2306.13063, ICLR 2024) | 말한 확신, 표집, 집계 세 요소 틀로 블랙박스 확신 도출 방법을 비교 | 의미 군집 대신 정답 일치 기반 집계 |
| Nikitin 외 KLE (arXiv:2405.20003) | 의미 유사도 커널과 von Neumann 엔트로피. 군집 간 쌍 의존성 반영 | 하드 군집(0/1 동치)을 부드러운 유사도로 대체: 비추이 문제를 우회 |
| Qiu & Miikkulainen 의미 밀도 (arXiv:2405.13845, NeurIPS 2024) | 응답별로 의미 공간 밀도를 이용한 신뢰도 | 프롬프트 수준이 아닌 응답 수준 점수 |
| Aichberger 외 SDLG (arXiv:2406.04306, ICLR 2025) | 의미적으로 다양하되 그럴듯한 대안을 유도해 의미 불확실성을 추정 | 이 논문이 지적한 "정확도와 다양성의 절충"(§6.2)을 표집 단계에서 다룸 |
| Kossen 외 SEP (arXiv:2406.15927) | 한 번의 생성의 은닉 상태에서 의미 엔트로피를 근사해 표집 비용 제거(Nature 판 SE의 5–10배 계산 비용 지적) | 이 논문 "단일 모델·비지도" 장점의 비용 측면을 해소하는 지도 근사 |
| Tao 외 (arXiv:2505.23854) | 80개 모델의 단일 패스 방법(토큰 확률, 수치·언어 말한 확신) 비교 | 표집 기반 의미 엔트로피와는 다른 클래스 비교(초록에는 이 논문 방법이 등장하지 않음) |

이 표는 04에서 주장 C1–C8의 "이후 문헌이 확인·수정·반박한 것"으로 쓰되, 이후 논문의 결과 수치는 직접 읽지 않았으므로 인용하지 않습니다.

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `selfcheckgpt/`(149) | 같은 무리의 표본 일관성 환각 검출. SelfCheckGPT는 문장 수준 라벨과 문단 군집 구조(ICC 0.33)가 문제였고, 이 논문은 문항 수준(CoQA는 지문당 여러 문항, `03` §6) 군집 문제가 같은 구조로 있음. SelfCheck-NLI의 입력은 문장 대 표본 함의 확률이고 이 논문은 표본끼리의 양방향 함의 군집 |
| `lm_know_what_they_know/` | 이 논문의 p(True) 기준선의 출처(Kadavath 외). 이 논문이 학습이 필요한 P(IK)를 비교에서 뺀 이유를 설명(§5) |
| `uncertainty_in_words/`(148) | 말한 확신(Lin 외 2022a). 이 논문이 "학습·라벨이 필요하고 분포 이동에 약하다"고 비교 대상에서 분리(§2, §5) |
| `consistency_dilemma/` | 생성자-평가자 일치의 문제. 일관성이 정확성을 보장하지 않는다는 점에서 이 논문의 한계(§7 "기만하는 모델은 못 막음")와 이어짐 |
| `self_consistency/` | 정답 있는 다수결 일관성. 의미 엔트로피는 정답 없는 일관성 측정이라는 점이 다름 |
| `verbal_confidence/`, `confidence_dichotomy/`, `rmcb_confidence/`, `calibration_without_gt/` | 확신 신호의 다른 클래스(말한 확신, 에이전트 확신, 추론 모델 확신, 라벨 없는 보정). 표집 일관성 신호는 이들과 직교하는 접근성 칸(블랙박스, 비지도) |

## 5. 자료 표

| 항목 | 값 (2026-12-24 확인) |
|---|---|
| ICLR 판 공식 코드 | `github.com/lorenzkuhn/semantic_uncertainty`, MIT, 별 189, 마지막 push 2024-06-20, **deprecated**(README). 이 노트가 읽은 커밋 `20e0ee1` |
| Nature 판 코드 | `github.com/jlko/semantic_uncertainty`, BSD-3-Clause-Clear, 별 432, 마지막 push 2024-04-12(`gh api` 메타데이터만 확인, 코드는 읽지 않음) |
| 논문 | arXiv:2302.09664v3, CC BY 4.0 |
| 사람 라벨 자료 | 저자가 "TriviaQA·CoQA에서 뽑은 수동 라벨 의미 동치 자료"를 MIT로 공개했다고 적음(재현성 문단). 공식 저장소에서 찾지 못해 받지 않음 |
| 함의 모델 | `microsoft/deberta-large-mnli`(config 확인: 24층, 은닉 1024, 라벨 0 모순 / 1 중립 / 2 함의). 가중치는 받지 않음 |
