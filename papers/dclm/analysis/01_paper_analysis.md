# 01. 논문 분석: DataComp-LM (arXiv:2406.11794)

*DataComp-LM: In search of the next generation of training sets for language models* (Li, Fang, Smyrnis, Ivgi 외 50여 명, Apple·UW·TRI 등). 분석 판은 arXiv v4(2025-04-21, 최신, 본문 10쪽 + 부록 89쪽). NeurIPS 2024 Datasets and Benchmarks 트랙 포스터. 위치 표기는 논문 번호(§, 표, 그림, 부록)입니다.

## 1. 문제와 기여

**문제.** 데이터 선별(필터링, 중복 제거, 혼합) 제안은 많지만 모델 구조·계산량·하이퍼파라미터가 제각각인 모델끼리 비교해서, 어떤 방법이 정말 좋은지 알 수 없습니다(§1). 학습 데이터 자체도 공개되지 않는 경우가 많습니다.

**기여(§1).**
1. **DCLM-Pool**: 2013–2022년 Common Crawl 전체를 resiliparse로 다시 추출한 240T 토큰(문서 200B개, gzip 370TB. 부록 E는 340TB)(§3.1).
2. **벤치마크 틀**: 모델 구조·학습 레시피·평가를 고정하고 데이터만 바꾸는 5개 경쟁 규모(§3.2, 표 1)와 필터링·혼합 두 트랙(§3.3), 53개 평가(§3.5).
3. **규모 간 전이 조사**: 400M-1x 같은 작은 규모의 순위가 7B-1x를 예측한다는 주장(§3.2, 그림 3).
4. **416개 기준선 실험**(§1, 부록 D)으로 만든 DCLM-Baseline(3.8T 토큰). 핵심 결론은 "모델 기반 필터링이 열쇠"이고, fastText 이진 분류기(OH-2.5 + ELI5 양성 예시, 상위 10% 유지)가 가장 좋았습니다(§4.4, 표 4, 5).
5. **최종 모델**: DCLM-Baseline에 StarCoder·ProofPile2를 섞은 4.1T 토큰으로 7B 모델을 2.5T 토큰(+장문맥 0.1T) 학습해 MMLU 64%(표 8).

## 2. 벤치마크 설계

### 2.1 경쟁 규모(표 1)

| 규모 | 파라미터 N | 학습 토큰 D | 6ND FLOPs | H100 시간 | 풀 크기 |
|---|---|---|---|---|---|
| 400M-1x | 412M | 8.2B | 2.0e19 | 26 | 469B |
| 1B-1x | 1.4B | 28.8B | 2.4e20 | 240 | 1.64T |
| 3B-1x | 2.8B | 55.9B | 9.4e20 | 740 | 3.18T |
| 7B-1x | 6.9B | 138B | 5.7e21 | 3,700 | 7.85T |
| 7B-2x | 6.9B | 276B | 1.1e22 | 7,300 | 15.7T |

- D = 20 · N · (Chinchilla 배수). 풀 크기는 학습 토큰의 57배로 일정해서, 필터가 데이터를 2% 안팎만 남기는 것까지 허용합니다(§3.3). 풀이 학습 토큰보다 충분히 커야 "필터링"이 의미 있다는 설계입니다(부록 C.2).
- 아키텍처는 OpenLM의 decoder-only Transformer(SwiGLU, qk-LayerNorm, z-loss), 시퀀스 길이 2048, GPT-NeoX 토크나이저 50k(부록 F, 표 10). 학습률은 400M·1B·3B가 3e-3, 7B가 2e-3(표 10). 문서 사이 attention 마스크 없음.

### 2.2 트랙(§3.3, 부록 C)

- **필터링 트랙**: 지정한 풀 부분집합만 쓰고 외부 데이터 불가. 외부 데이터로 학습한 모델(분류기, 패러프레이저)은 쓸 수 있되 평가 데이터 유입은 금지.
- **혼합 트랙**: 풀 외 어떤 출처든 허용. 공개 가능, 평가 데이터 미포함.
- 공통 규칙: 토큰화·셔플 스크립트 고정, 학습·평가 코드 변경 금지, 평가 데이터를 평가·오염 제거 외 용도로 쓰는 것 금지(부록 C.1).
- 오염 제거는 풀에 적용하지 않고 도구만 제공, 제출 시 보고서 요구(§3.1).

### 2.3 평가(§3.5, 부록 G)

- 53개 평가(LLM-Foundry 기반). 세 가지 지표: MMLU 5-shot, **CORE**(22개 과제의 중심화 정확도), **EXTENDED**(53개 전체의 중심화 정확도).
- 중심화 정확도 = (정확도 - 무작위 기준선) / (1 - 무작위 기준선). 논문 본문은 "0이 무작위 추측, 1이 만점"이라고 서술(§3.5). 기준선 값은 논문에 없고 코드 `eval/eval_meta_data.csv`에 있습니다(`03` §2, `04`).
- CORE 22개(부록 G.1): AGI Eval LSAT-AR, ARC-Easy·Challenge, Big-Bench 6개(QA Wikidata, Dyck, Operators, Repeat Copy Logic, CS Algorithms, Language ID), BoolQ, CommonsenseQA, COPA, CoQA, HellaSwag 0-shot·10-shot, Jeopardy, LAMBADA, OpenBookQA, PIQA, SQuAD, Winograd, Winogrande. 문항 수는 32(Repeat Copy Logic)에서 20,321(QA Wikidata)까지.
- 선정 사유: "작은 규모에서도 분산이 낮은 신호"(§3.5, 부록 G.1). 사유를 뒷받침하는 분산 측정은 논문에 없습니다(§6은 "run-to-run variation을 충분히 못 살폈다"고 인정).

## 3. DCLM-Baseline을 만든 과정(§4)

| 단계 | 비교한 것 | 선택 | 근거 표 |
|---|---|---|---|
| 기존 데이터 평가 | C4, RedPajama, Dolma-V1, RefinedWeb (7B-1x) | RefinedWeb의 휴리스틱 필터 채택 | 표 2 |
| 텍스트 추출 | resiliparse, trafilatura, WET (1B-1x) | resiliparse(WET보다 CORE +3.4, trafilatura와 비슷하고 8배 빠름) | 표 3, 표 16 |
| 중복 제거 | MinHash(+접미사 배열), Bloom 필터(BFF) | BFF(min n-gram 13, 10샤드) | 표 17, 18, 19 |
| 모델 기반 필터 | PageRank, SemDedup, BGE 선형 분류기, AskLLM, perplexity, top-k logits, fastText (1B-1x) | fastText | 표 4 |
| fastText 변형 | 양성 데이터(Wikipedia, OWT2, GPT-3 근사, OH-2.5+ELI5), 임계값(10/15/20%), 특징(uni/bigram) (7B-1x) | OH-2.5+ELI5, 상위 10%, bigram | 표 5, 14 |
| 혼합 | RPJ 고품질 출처 섞기 (1B-1x) | **섞지 않음**(DCLM-Baseline에서는 섞으면 CORE -1.2) | 표 6, 24 |
| 오염 | MMLU·HellaSwag 중복 제거 후 재학습 (7B-2x) | 점수가 떨어지지 않음 | 표 7, 25 |

파이프라인 전체: DCLM-Pool(240T) → RefinedWeb 휴리스틱 필터(영어, URL, 길이, 반복 등, 그림 4) → Bloom 중복 제거 → fastText 상위 10% → **DCLM-Baseline 3.8T 토큰**(풀의 1.6%).

**fastText 분류기(부록 J.1).** 양성 20만, 음성 20만(RefinedWeb 재현판에서 무작위). 양성은 OpenHermes-2.5 10만 + ELI5(r/ExplainLikeImFive, 글 점수 ≥ 0, 최고 답변 점수 ≥ 5, 댓글 ≥ 3개) 10만. fastText 기본 설정, 단어 bigram만 추가. 문서 점수는 양성 확률, 임계값은 백분위.

## 4. 실험 결과 요약

| 표 | 내용 | 수치 |
|---|---|---|
| 2 (7B-1x) | 기존 데이터 CORE | C4 34.2, Dolma 35.0, RPJ 35.3, RefinedWeb 36.9 |
| 3 (1B-1x) | 추출기 CORE | resiliparse 24.1, trafilatura 24.5, WET 20.7 |
| 4 (1B-1x) | 필터 CORE | RW 재현 27.5, PageRank 26.1, SemDedup 27.1, BGE 27.2, AskLLM 28.6, perplexity 29.0, top-k 29.2, **fastText 30.2** |
| 5 (7B-1x) | 양성 데이터 CORE | OH-2.5+ELI5 41.0, Wikipedia 35.7, OWT2 34.7, GPT-3 근사 37.5 |
| 6 (1B-1x) | 혼합 효과 | C4 +2.2, RPJ-CC +1.7, RW +1.4, DCLM-Baseline -1.2 |
| 8 | 최종 비교 | DCLM-Baseline 7B 2.6T: CORE 57.1, MMLU 63.7, EXTENDED 45.4 |

표 8의 비교 대상은 Llama 3 8B(15T 토큰, CORE 57.6, MMLU 66.2), Mistral-0.3(CORE 57.0, MMLU 62.7), Gemma 8B(6T, 57.8, 64.3), MAP-Neo 7B(4.5T, 50.2, 57.1), OLMo-1.7(2.1T, 47.0, 54.0), Phi-3(61.0, 69.9) 등입니다.

## 5. 주장과 근거 위치 (P1–P14)

| 번호 | 주장 | 위치 |
|---|---|---|
| P1 | 400M–3B의 데이터 순위가 7B-1x를 예측한다(Pearson r = 0.838, 0.956, 0.982) | §3.2, 그림 3 |
| P2 | 데이터 개선과 하이퍼파라미터 개선은 직교하며 순위는 HP·구조 변경에도 유지 | 부록 H(표 12, 13), 부록 I(그림 6) |
| P3 | 엄격한 추출기(resiliparse, trafilatura)가 WET보다 CORE 2.5점 이상 높다 | §4.2, 표 3 |
| P4 | Bloom 필터와 MinHash+접미사 배열은 7B-2x에서 CORE 0.2점 안에서 비슷하고 Bloom이 10TB 이상으로 확장하기 쉽다 | §4.3, 표 17–19 |
| P5 | 모델 기반 필터링이 열쇠이고 fastText가 가장 좋다 | §4.4, 표 4 |
| P6 | 양성 예시로 OH-2.5+ELI5를 쓰면 다른 선택보다 CORE +3.5점 | §4.4, 표 5 |
| P7 | 상위 10%가 15%, 20%보다 낫다 | 표 5 |
| P8 | 사람 품질 판단은 필터 효과와 상관이 약하다(R² < 0.3) | 부록 N, 그림 9 |
| P9 | 성능 좋은 필터가 있으면 고품질 출처 혼합은 오히려 해롭다 | §4.5, 표 6, 24 |
| P10 | MMLU·HellaSwag 중복 제거는 점수를 떨어뜨리지 않는다(오염이 이득의 원인이 아니다) | §4.6, 표 7 |
| P11 | DCLM-Baseline 7B(2.6T)는 공개 데이터 모델 중 최고(MMLU 64%, MAP-Neo 대비 +6.6점, 계산 40% 적음) | §5, 표 8, 초록 |
| P12 | Llama 3 8B보다 6.6배 적은 계산으로 53개 평가 평균이 비슷 | 초록, 표 8 |
| P13 | 7B 280B 토큰 기준 필터 선택만으로 MMLU 35%에서 44% | §1 |
| P14 | OH-2.5로 필터해도 이후 지시 튜닝 이득을 막지 않는다 | §4.4, 부록 P(표 26) |

## 6. 논문이 밝힌 한계(§6)

- 설계 차원을 하나씩만 절제했고 모든 접근을 큰 규모에서 시험하지 못함, 7B 초과 모델 학습 못 함.
- **run-to-run 변동을 충분히 탐색하지 못함**(§6). 시드 반복·오차 막대가 어디에도 없습니다(`03` §5).
- 토크나이저 하나(GPT-NeoX)만 씀. 코드·수학 성능은 낮고(표 8의 최종 모델은 StarCoder·ProofPile2를 섞음), 다국어·공정성·안전은 부록 S 수준.
- 부록 U의 데이터시트: PII·민감 콘텐츠 별도 처리 없음, robots.txt 준수에 의존(부록 E).
