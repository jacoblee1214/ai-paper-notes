---
title: "GQA는 MQA만큼 빠르다는 주장을 식과 공개 config로 다시 확인한 기록: KV 캐시 산술, 변환의 수학, 표의 불일치"
date: 2026-12-03
venue: "EMNLP 2023"
venue_note: "EMNLP 2023 본 학회(Singapore), Proceedings pp. 4895-4901, DOI 10.18653/v1/2023.emnlp-main.298. ACL Anthology(2023.emnlp-main.298)와 Crossref에서 제목·서지를 확인했습니다. 분석한 본문은 arXiv v3입니다."
tags: [GQA, MQA, KV 캐시, attention, 디코딩 효율, 구현 모드]
paper: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv:2305.13245)"
code: "https://github.com/google/flaxformer"
summary: "GQA를 하나의 함수(그룹 수 G)로 짜서(pytest 40개, 학습 없음) MHA, MQA와의 동치, 그룹 반복 방식과 그룹별 명시 계산의 일치, KV 캐시 H/G배 감소를 확인했습니다. GQA는 그룹 안 K, V 투영을 묶은 MHA이고, 투영 평균은 한 head로 그룹을 근사하는 L2 최적입니다. 공개 config 7종의 KV 캐시를 세면 8 KV head 설정이 Llama 2 70B에서 32k 토큰 80 GiB를 10 GiB로 줄입니다. 논문 Table 1에서 MQA-XXL의 Average 46.6은 같은 줄 일곱 칸 평균 46.76과 반올림으로 설명되지 않는 0.157 차이가 납니다. 'GQA-8이 MQA에 가까운 속도'는 T5-XXL 측정으로 맞지만 단순 메모리 대역폭 산술(선형 또는 샤딩)이 그 크기를 설명하지 못합니다. uptraining과 품질 비교는 학습이 필요해 하지 않았습니다."
---

# GQA는 MQA만큼 빠르다는 주장을 다시 확인하며

GQA(Ainslie et al., EMNLP 2023)는 질의 head를 G개 그룹으로 나누고 그룹마다 키·값 head를 하나씩 둡니다. G = H이면 MHA, G = 1이면 MQA입니다. 이 글은 그 구조를 PyTorch로 짜서(`minimal_impl.py`, CPU, 학습 없음, 테스트 40개) 문장으로 된 주장을 식과 산술로 확인한 기록입니다. 논문에는 번호 붙은 식이 없습니다. 논문 그림은 쓰지 않았고 그래프는 직접 그렸습니다. 그림 값(Fig. 3–6)은 PDF에서 눈으로 읽은 근사입니다.

## 구조는 가중치를 묶은 MHA

K, V를 그룹 안 head 수만큼 반복해 MHA 식으로 계산하는 방식과 그룹마다 따로 계산하는 방식이 (H, G) = (8,8), (8,4), (8,2), (8,1), (12,3), (6,1)에서 1e-12로 같고, 독립으로 짠 head별 MHA와 MQA 참조, `scaled_dot_product_attention`과도 같습니다. G개 투영을 H개로 타일링한 MHA의 출력이 GQA와 같고, 공유된 K 투영의 기울기는 그 그룹 head들 기울기의 합입니다(autograd 값 한 번, 가중치 갱신 없음). 즉 GQA는 표현력을 가중치 공유로 줄인 MHA입니다. 캐시를 한 토큰씩 쌓는 디코딩은 한 번에 계산한 출력과 같고, 캐시 원소 수는 2 × 층 × KV head × head 차원 × 길이로 MHA보다 정확히 H/G배 작습니다.

## 변환(투영 평균)은 무엇을 최적화하나

§2.1의 변환은 그룹 안 K, V 투영 행렬을 평균합니다. 투영이 선형이라 "행렬의 평균"과 "각 head 키의 평균"이 같고(1e-12), 그룹 안 head가 같으면 변환이 정확합니다. 평균은 한 head로 그룹을 근사하는 L2 최적이므로 단일 head 선택이나 무작위 초기화보다 제곱오차가 작습니다. 무작위 초기화한 상관된 head에서 MQA로 바꾼 출력의 상대 오차(40 시드)는 head들이 공통 성분에서 벗어나는 정도 noise = 0.5에서 mean 0.49, first 0.69, random 1.42이고 순서가 논문 Fig. 4와 같습니다. 다만 이것은 무작위 가중치의 재구성 오차이고 학습된 모델의 품질이 아닙니다. 이후 문헌은 head를 정렬한 뒤 합치거나(arXiv:2412.20677) 학습된 가중치로 합치는 것(arXiv:2407.10855)을 제안하는데 둘 다 초록만 읽었습니다.

## 공개 config로 센 KV 캐시

![공개 config의 KV 캐시](images/own_kv_cache.png)

config.json 값만 썼고 가중치는 받지 않았습니다. 시퀀스 1개, 32,768 토큰, bf16에서 KV 캐시는 Llama 2 70B가 10 GiB(MHA였다면 80 GiB), Llama 3 8B가 4 GiB(16 GiB), Qwen2.5 7B가 1.75 GiB(12.25 GiB)입니다. 파라미터 산술은 알려진 총합과 일치합니다(Llama 2 70B 68,976,648,192 등). 파라미터 절감은 작습니다. Llama 2 70B를 MHA로 만들면 78.37B로 9.4B(13.6%) 더 큽니다. 이점은 파라미터가 아니라 KV 대역폭입니다. 배치 1에서는 KV가 가중치의 1–16%라 속도 이점이 거의 없고, 배치 32 문맥 4096에서 Llama 2 70B가 MHA였다면 한 걸음이 2.66배 느립니다(문맥 32,768이면 5.99배, 가중치와 같은 바이트를 읽는다고 둔 모델).

## "MQA에 가까운 속도"는 산술이 설명하지 못한다

한 걸음에 읽는 바이트를 가중치 W와 KV로 나누면 T(G)/T(H) = (1 + rG/H)/(1 + r)입니다(r = B·KV_MHA/W). T5-XXL(config: 64 head, 디코더 24층, d_model 4096)에서 샘플당 KV/가중치는 0.0711이고, Table 1의 MHA-XXL/MQA-XXL = 6.29배를 맞추려면 r = 5.87(유효 배치 약 83, 논문의 최대 256 안)입니다. 그런데 이 r로 GQA-8의 시간을 예측하면 0.381 s이고 관측은 0.28 s입니다. 관측으로는 MQA→MHA 시간 차이의 3.1%만 GQA-8에서 생기는데 선형 모델은 11.1%를 예측합니다. Fig. 6의 읽은 값도 G = 8에서 1%, 16에서 약 4%, 32에서 약 15%로 선형(11%, 24%, 49%)보다 훨씬 낮습니다. KV head를 8개 칩에 샤딩하면 칩당 head가 max(1, G/8)이라는 모델은 G ≤ 8의 평탄함을 설명하지만 G = 16, 32를 과대 예측합니다(0.75, 1.35 대 0.54, 0.76).

![Fig. 6 읽은 값과 두 모델](images/own_decode_time.png)

측정 사실(GQA-8은 MQA의 1.17배 시간, MHA의 1/5.4)은 맞지만 논문에도 이 크기를 설명하는 식이 없고 우리 단순 모델도 설명하지 못합니다. 파티셔닝을 모델마다 따로 최적화했다는 §3.1의 문장이 이유 후보인데 TPU 측정을 재현할 수 없어 확인하지 못했습니다.

## 논문 표를 다시 보면

Table 1의 MQA-XXL 줄은 Average 46.6인데 일곱 칸(43.0, 45.0, 46.9, 36.1, 46.5, 28.5, 81.3)의 평균은 46.757입니다. 각 칸이 소수 첫째 자리 반올림이면 평균 차이는 0.1 이내여야 하므로 반올림으로 설명되지 않습니다(GQA-8 줄은 47.157 대 47.1로 간신히 범위 안, MHA 두 줄은 일치). 부록 A는 불안정한 과제에 3회 평균을 보고한다고 하는데 어느 칸인지 적혀 있지 않습니다. 영향은 GQA-8이 MQA와 MHA-XXL 사이를 메우는 비율이 보고값으로 83%, 칸 기준으로 87.5%라는 것입니다. 그 밖에 보고 점수가 dev 집합이고 체크포인트도 dev 최고로 골랐으며, 시드·분산이 없는 단일 실행입니다. Fig. 5의 α = 0.05 값은 Table 1의 세 과제(CNN, MultiNews, TriviaQA) 평균과 일치합니다(GQA 57.43, MQA 56.93, MHA 57.53). Fig. 4의 축은 잘려 있어 Mean과 First의 약 0.1점 차이는 구별하기 어렵습니다.

## 공개 구현

논문이 구현 기반으로 인용한 `google/flaxformer`(Apache-2.0)에는 `dot_product_attention_multiquery`(KV head 1개)가 있지만 `num_kv_heads`, 그룹 수, 투영 평균 변환은 없습니다. GQA와 uptraining은 이 공개 코드로 재현되지 않습니다. 코드는 실행하지 않았고 읽기만 했습니다.

## 하지 않은 것

uptraining(α 곡선), 학습된 모델에서의 변환 방식 비교, 처음부터 GQA로 학습한 모델과의 비교, 디코더 전용 모델의 품질, TPU 시간 재현은 학습·가속기가 필요해 하지 않았습니다. 코드와 테스트는 `minimal_impl.py`, `test_minimal_impl.py`, `run_checks.py`에 있습니다.

## 자료

- [최소 구현](analysis/minimal_impl.py)
- [01. 논문 분석: GQA (arXiv:2305.13245)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 분석 (GQA, arXiv:2305.13245)](analysis/02_prior_work.md)
- [03. 식 유도 검산, 최소 구현, 표·그림 재계산, 공개 config 산술 (GQA, arXiv:2305.13245)](analysis/03_analysis.md)
- [04. 이후 문헌의 확인·수정·반박 (C1–C8)과 공식 구현 정적 대조 (D1–D2)](analysis/04_claim_verification.md)
