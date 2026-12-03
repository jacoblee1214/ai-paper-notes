# 04. 이후 문헌의 확인·수정·반박 (C1–C8)과 공식 구현 정적 대조 (D1–D2)

범위: 구현 모드라서 논문 ↔ 코드 전수 대조 대신 (a) 논문의 핵심 주장을 이후 문헌과 우리 계산이 어떻게 다루는지(C), (b) 공개 구현을 정적으로 읽은 소견(D)을 적습니다. **이후 문헌은 모두 arXiv 초록까지만 읽었습니다**(본문 미확인). 모델 채택은 공개 config.json의 숫자로 확인했습니다. 웹 검색은 쓰지 않았고 arXiv API, Crossref API, ACL Anthology, GitHub API, Hugging Face config.json만 썼습니다. 공식 코드는 실행하지 않았습니다.

## C. 주장 검증

| ID | 논문 주장 (위치) | 이후 문헌 / 우리 검증 | 판정 |
|---|---|---|---|
| C1 | MQA는 KV 캐시와 로드량을 H배 줄이고 GQA는 G/H 비율을 유지한다(§2.2) | **우리**: 캐시 원소 수 공식이 실제 텐서와 일치(pytest), MHA 대비 정확히 H/G배(`03` §3). 공개 config 7종에서 KV head 4–8개로 최대 8배 감소(Llama 2 70B 80 GiB 대 10 GiB, 32k 토큰) | **확인**(산술) |
| C2 | 대형 모델은 head 수를 늘리므로 MQA가 더 공격적인 삭감이고 GQA는 비율을 유지한다. 큰 모델일수록 KV/가중치 비가 작다(§2.2) | **우리**: Llama 2 70B, Llama 3 70B, Qwen2.5 72B 모두 64 Q head / 8 KV head(비 1/8). Llama 2 7B에서 70B로 갈 때 토큰당 KV/가중치(MHA 동등)는 0.43배(d 2배의 단순 예측 0.5) | **확인**(방향, 크기는 근사). 단 채택된 설정은 KV head를 8개로 거의 고정한다: 7B급(Llama 3 8B, Mistral 7B)은 32/8로 비율 1/4, 70B급은 64/8로 1/8이라 논문의 "같은 비율 유지"와는 다르다 |
| C3 | 평균 풀링이 단일 head 선택과 무작위 초기화보다 낫다(§2.1, Fig. 4) | **우리**: 가중치 공간에서 평균은 한 head로 그룹을 근사하는 L2 최적(pytest), 상관된 head의 출력 재현 오차는 mean < first < random(`03` §2). **Align Attention Heads (arXiv:2412.20677, 초록)**: head들을 Procrustes로 정렬해 유사도를 높인 뒤 합치면 더 낫다고 주장. **Weighted GQA (2407.10855, 초록)**: 평균 대신 학습된 가중 조합 제안(T5, 초록만) | **조건부 확인**: 순서(mean이 낫다)는 L2 최적성으로 설명되지만 head 순열 정렬이라는 자유도를 평균 풀링은 쓰지 않으므로 "최적 변환"은 아니다(2412.20677 초록 수준) |
| C4 | GQA는 MHA에 가까운 품질이고 MQA에 가까운 속도다(초록, Table 1) | **우리**: 보고 Average 47.1 대 MHA-XXL 47.2(칸 평균 47.157 대 47.214). 시간 0.28 대 1.51(5.39배 빠름), MQA의 1.167배. 그러나 Table 1의 MQA 줄 Average는 일곱 칸과 0.157 불일치(`03` §5), 시드·분산 없음, dev 점수. 단순 대역폭 모델은 GQA-8 시간을 0.38로 과대 예측(관측 0.28, `03` §4) | **조건부 확인**: 관측은 맞지만 설명 식이 논문에도 우리에게도 없고, 인코더-디코더 T5 하나, 단일 실행이다 |
| C5 | MQA는 학습이 불안정하고 GQA는 안정적으로 보인다(부록 A) | **CLA (arXiv:2405.12981, 초록)**: MQA를 기준선으로 쓰고 "MQA와 거의 같은 정확도로 KV 캐시를 2배 더 줄인다"고만 말하며 MQA 불안정 언급은 초록에 없음. 이후 대형 모델이 GQA를 널리 채택(C6)했지만 안정성 비교 연구는 이 폴더에서 확인하지 못함 | **미확인**(논문 자체의 관찰이고 독립 확인 없음) |
| C6 | 디코더 전용 모델에서 GQA의 이점이 더 클 것으로 기대한다(Limitations) | **채택으로 확인**: Llama 2 70B(config: 64 Q, 8 KV), Llama 3 8B·70B, Mistral 7B v0.1, Qwen2.5 7B·72B가 모두 GQA(config.json). Llama 2 논문이 34B·70B에 GQA를 썼다는 점과 이 논문의 인용 여부는 본문을 읽지 않았고 두 논문 초록에는 GQA 언급이 없다. **Cost-Optimal GQA (2503.09579, 초록)**: 흔한 GQA 설정(Llama-3 등)이 장문맥에서 최적이 아니라고 주장하고 헤드 수를 줄이고 모델을 키우는 설정을 제안 | **확인(채택) + 수정(설정)**: 채택은 사실이나 G=8 고정 설정이 최적이라는 증거는 아니다 |
| C7 | 8 그룹이 좋은 절충이다(Fig. 6, §3.3) | **우리**: Fig. 6의 시간은 G ≤ 8에서 평탄하고 16 이후 증가(근사 읽기). 품질은 G=8 하나만 평가. 이후 채택은 8 KV head가 사실상 표준(C2). **Cost-Optimal GQA(초록)**: 컨텍스트 길이에 따라 최적 설정이 변한다고 주장 | **부분 확인**: T5-XXL의 시간 곡선으로는 맞고 다른 규모·문맥 길이로 일반화한다는 증거는 아니다 |
| C8 | KV 캐시 압축은 다른 방법들(양자화, 증류, FlashAttention 등)과 직교한다(§4) | **MLA (DeepSeek-V2, 2405.04434, 초록)**: KV를 잠재 벡터로 압축해 KV 캐시 93.3% 감소(DeepSeek 67B 대비). **TransMLA (2502.07864)·MHA2MLA (2502.14837), 초록**: GQA/MHA 모델을 MLA로 변환(Llama-2-7B KV 92–93% 감소, 6B 토큰 또는 데이터 0.3–0.6% 미세조정). **KIVI (2402.02750, 초록)**: KV 2비트 양자화. **CLA (2405.12981)**: 층 간 공유로 MQA 대비 2배 더 | **확인(직교) + 확장**: GQA는 head 방향 공유, MLA는 저랭크 압축, CLA는 층 방향 공유, KIVI는 비트 폭이라 서로 곱해질 수 있다. MLA와 GQA의 직접 비교는 본문을 읽어야 한다 |

## D. 공식 구현 정적 대조

대상: `google/flaxformer`(논문 §3.1이 구현 기반으로 인용, Apache-2.0, HEAD `399ea3a85e9807ada653fd0de1a9de627eb0acde`, 마지막 push 2024-04-12). **실행하지 않았고 import하지 않았습니다.** 논문이 가리키는 GQA 전용 저장소는 찾지 못했습니다.

| ID | 논문 | 코드 | 판정 |
|---|---|---|---|
| D1 | GQA(그룹 수 G)와 MHA→GQA mean-pool 변환 | `flaxformer/components/attention/dense_attention.py`에 `dot_product_attention_multiquery`(키·값 head 1개, 질의 head 여러 개)가 있고 `memory_efficient_attention.py`에도 같은 이름이 있다. **`num_kv_heads`, 그룹 수 인자, 평균 풀링 변환 코드는 없다**(전체에서 `num_kv_heads`, `kv_heads`, `GQA`, `uptrain` 검색 결과 없음). 논문이 인용한 Rabe(2023) 구현도 MQA 쪽이다 | **불일치(부재)**: 공개 코드는 MQA까지이고 GQA와 uptraining 변환은 공개되지 않은 것으로 보인다. 논문의 GQA는 이 공개 구현으로 재현할 수 없다 |
| D2 | T5의 로짓 스케일 | `dot_product_attention_multiquery`의 `rescale_logits` 기본값은 False이고 주석에 "T5 does not explicitly rescale the attention logits by 1/sqrt(depth_kq)! This is folded into the initializers"라고 적혀 있다. 우리 구현은 표준 1/√d 스케일 | 구조 성질에 영향 없음(`03`의 시험은 스케일과 무관). T5 체크포인트를 변환할 때는 스케일이 가중치 초기화에 들어 있다는 점을 알아야 함 |

참고: 논문의 변환(투영 평균)은 가중치 텐서에서 한 줄(`W.view(d, G, m, dh).mean(2)`)이라 공개 코드가 없어도 구현은 간단합니다. 어려운 부분은 uptraining 설정(T5 사전학습 레시피, 600 TPUv3 chip-days)입니다.
