# 02. 계보와 관련 분석 - First-Token Attraction in Mamba Dynamics (arXiv:2611.08303)

이후 문헌 확인은 초록까지만 읽었다(본문 미확인은 표에 적음). 논문은 2026-11-05에 나와 이후 문헌이 거의 없다.

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 층 = 시간, 토큰 = 상호작용 입자 | Neural ODE(Chen et al. 2018), Geshkovski et al., "The emergence of clusters in self-attention dynamics"(NeurIPS 2023), "A mathematical perspective on transformers"(arXiv:2312.10794) | 구 위의 흐름(RMSNorm의 연속 극한)과 군집 현상의 틀 |
| 인과 마스크 어텐션의 군집, **첫 토큰이 특권** | Karagodin, Polyanskiy, Rigollet, "Clustering in Causal Attention Masking"(NeurIPS 2024, arXiv:2411.04990). 초록: 임의의 key-query 행렬과 항등 value 행렬에서 단일 군집으로 점근 수렴 | 이 논문이 "영감"이라고 밝힌 직접 선행(§1.1). 양의 스칼라 계수라는 구조를 쓴다 |
| 인과 어텐션 합의 | Abella, Silvestre, Tabuada, "Consensus is all you get"(ICML 2025). 본문 미확인 | 반구 기반 리아푸노프 |
| 위치 인코딩과 토큰 동역학 | Pham et al., NeurIPS 2026([66]). 본문 미확인 | 같은 연구 그룹 |
| **Mamba의 토큰 동역학 선행** | Vo, Pham, Tong, Nguyen, "Demystifying the Token Dynamics of Deep Selective State Space Models"(ICLR 2025, arXiv:2410.03292). 초록: 1차원에서 모든 토큰이 0으로 수렴하거나 모두 발산(매개변수 기준 제시), 발산 시 토큰별 속도 차이, 이를 근거로 모델 개선(수렴 시나리오 제외, 중요도 순 재정렬) | 이 논문은 그 "제한적 가정(정규화 없음, 1차원)"을 푼다고 주장(§1.1, 부록 A) |
| 은닉 어텐션(Mamba = 어텐션 유사) | Ali, Zimerman, Wolf, "The Hidden Attention of Mamba Models"(arXiv:2403.01590) | 식 (4)-(5)와 §5 측정이 이 관점. sink 측정이 올라타는 층 |
| attention sink 지표와 현상 | Xiao et al., StreamingLLM(`../streamingllm/`); Gu et al., "When Attention Sink Emerges"(ICLR 2025, `../attention_sink_emerges/`, 식 (37)-(40)의 임계값 지표 출처) | 지표를 Mamba 은닉 어텐션에 옮김 |
| 대상 모델 | Falcon Mamba 7B(arXiv:2410.05355) | |
| S6 층 정의 | Gu & Dao, Mamba(`../mamba/`) | 식 (1)-(3). 상태 차원 N, 채널별 a_{d,n}를 a_d 하나로 줄임 |

## 2. 가까운 대안과 차이

| 대안 | 하는 일 | 이 논문과의 차이 |
|---|---|---|
| Geshkovski 계열(양방향 어텐션) | 모든 토큰이 한 점으로 군집 | 이 논문은 인과 구조(첫 토큰만 자유)와 행렬 값 계수를 다룸 |
| Karagodin et al.(인과 어텐션) | 계수가 양의 스칼라(softmax) → 협력계 도구 사용 | Mamba의 U_ij 부호 부정부호. 이 논문의 기여는 U_ij > 0 영역의 불변성(양의 직교한)과 비일반적 평형의 안장 분석 |
| Vo et al. 2024(Mamba 1차원) | 1차원: 0 수렴 또는 발산 | 이 논문은 정규화 있는 구 위 흐름, D차원 |
| Gu et al. 2025(sink의 경험적 연구) | 사전학습·정규화·위치 등 조건별 sink 출현을 실험으로 규명 | 이 논문은 sink를 이론(첫 토큰 흡인)으로 연결하려 함. 정량 연결은 03 §8 |

## 3. 이후 문헌이 바꾼 것

| 문헌 | 초록 수준 내용 | 이 논문과의 관계 |
|---|---|---|
| Jiang & Zhang, "A Circuit, Not The Circuit: Non-Unique Causal Localisation of the Mamba-2 State Sink"(arXiv:2606.00930, 2026-05-30, CC BY 4.0) | 선택적 SSM의 **state sink**: Δ-게이트가 BOS, 줄바꿈 같은 경계 토큰에서 과도하게 발화. Mamba-2 헤드 수준에서 인과 집합이 유일하지 않고 표현이 기능을 따라가지 않음 | 이 논문(2026-11)보다 앞서 나온 문헌이라 "이후"가 아니라 **동시대**다. SSM의 sink를 은닉 어텐션 질량이 아니라 Δ 활성으로 정의한다. 이 논문의 §5 "첫 관찰" 주장과 정의가 다르다. 본문 미확인 |
| Sun et al., Spike, Sparse and Sink(arXiv:2603.05498, `../spike_sparse_sink/`) | 정규화가 massive activation과 sink를 잇는 다리 | 트랜스포머 쪽. 이 논문의 RMSNorm 구 위 흐름 가정과 같은 방향의 질문 |
| 이 논문 이후 직접 인용·재현·반박 | 검색(웹 3회, arXiv)에서 찾지 못함 | 04의 C 항목에 "이후 문헌 없음"으로 적음 |

## 4. 이 저장소의 다른 분석과의 관계

- `../mamba/`: S6 층의 정의와 식 (1)-(5)의 출처. 이 분석의 `minimal_impl.py`가 같은 재귀를 닫힌 꼴과 대조한다(`03` §1).
- `../attention_sink_emerges/`: sink 지표 Sink_ε의 정의 출처. 이 논문의 식 (37)-(40)은 그 지표를 채널(헤드 대신)·토큰 평균으로 바꾼 것이다.
- `../spike_sparse_sink/`, `../streamingllm/`, `../vit_registers/`, `../gated_attention/`: 트랜스포머의 sink와 완화책. 이 논문은 Mamba에서 같은 현상을 이론으로 설명하려는 시도.

## 5. 자료 표

| 항목 | 값 |
|---|---|
| arXiv | 2611.08303v1, 2026-11-05, CC BY 4.0 |
| 학회 | NeurIPS 2026 스포트라이트(공식 목록 id 149171, 2026-12-21 확인) |
| 코드 | 논문에 없음. GitHub 저장소 검색 결과 없음 |
| OpenReview | forum `sLpGI7l64r`(접속 200, 리뷰는 읽지 않음) |
| 원문 PDF | 7.7 MB, 37쪽 |
