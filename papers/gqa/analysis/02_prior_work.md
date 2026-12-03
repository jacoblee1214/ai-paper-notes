# 02. 계보와 관련 분석 (GQA, arXiv:2305.13245)

## 1. 구성 요소별 출처

| 요소 | 출처 (논문이 인용한 것) | GQA가 바꾼 것 |
|---|---|---|
| MQA (KV head 1개) | Shazeer 2019 (arXiv:1911.02150) "Fast Transformer Decoding: One Write-Head is All You Need" | 키·값 head를 1개에서 G개로 늘린 보간. 1과 H 사이를 설계 변수로 |
| 메모리 대역폭이 디코딩 병목 | Shazeer 2019, Pope et al. 2022 (arXiv:2211.05102), de Jong et al. 2022 (FiDO), Roofline (Williams 2009) | 같은 논리를 사용 |
| 큰 모델에서 MQA의 샤딩 복제 낭비 | Pope et al. 2022 (§2.2 인용) | GQA가 그 낭비를 없앤다고 주장(우리는 검증 못 함, `03` §5) |
| 체크포인트에서 이어 학습(uptraining) | Komatsuzaki et al. 2022 "Sparse upcycling"(MoE를 dense 체크포인트에서) | 같은 발상을 MHA→MQA·GQA에 적용 |
| 같은 방향의 독립 연구 | Rabe 2023: 공개 구현(flaxformer `memory_efficient_attention.py`) | 논문이 "독립적으로 GQA를 개발했다"고 인용. 코드는 `04` D1 |
| head 그룹화 일반 | Park 2020, Luo 2022, Ni 2023 | KV head에 한정하지 않은 그룹화이고 메모리 대역폭을 겨냥하지 않았다고 논문이 구분 |
| 다른 KV 줄임 | FlashAttention, 양자화(LLM.int8, GPTQ), 증류, layer-sparse cross-attention(de Jong 2022), speculative sampling | 직교한다고 §4가 정리 |

## 2. 이후 계보 (읽은 범위 표시)

| 논문 | arXiv | 무엇을 했나 (초록 기준) | 이 폴더 확인 |
|---|---|---|---|
| Llama 2 | 2307.09288 | 7B–70B 공개. 70B가 GQA를 쓴다는 것은 **config.json으로 확인**(num_key_value_heads 8, num_attention_heads 64). 34B도 GQA라는 점과 이 논문의 인용은 본문을 읽지 않음 | 초록, 공개 config |
| Mistral 7B | (논문 미확인) | config로 32 query head, 8 KV head 확인 | config만 |
| Llama 3 | 2407.21783 | config로 8B(32/8), 70B(64/8) 확인. 본문은 읽지 않음 | 초록, config |
| Qwen2.5 | (논문 미확인) | config로 7B(28/4), 72B(64/8) 확인 | config만 |
| DeepSeek-V2 | 2405.04434 | MLA: KV를 잠재 벡터로 압축해 KV 캐시 93.3% 감소(DeepSeek 67B 대비, 초록) | 초록만 |
| CLA (Cross-Layer Attention) | 2405.12981 | MQA·GQA에서 한 걸음 더 나가 인접 층끼리 KV를 공유해 KV 캐시를 2배 더 줄이고 MQA와 거의 같은 정확도, 1B·3B를 처음부터 학습(초록) | 초록만 |
| Weighted GQA | 2407.10855 | 키·값 head마다 학습 가능한 가중치를 두어 변환 시 평균 대신 학습된 조합(T5 디코더, 초록) | 초록만 |
| Align Attention Heads Before Merging (MHA→GQA) | 2412.20677 | Procrustes 정렬로 head 유사도를 높인 뒤 L0 정규화로 head를 제거. LLaMA2-7B의 KV head를 87.5%까지 압축(초록) | 초록만 |
| Cost-Optimal GQA | 2503.09579 | 컨텍스트 길이를 고려하면 흔한 GQA 설정이 장문맥에서 최적이 아니며, Llama-3의 GQA 대비 메모리와 FLOPs를 50% 이상 줄이는 설정 제안(초록) | 초록만 |
| TransMLA | 2502.07864 | GQA 사전학습 모델을 MLA 모델로 변환. LLaMA-2-7B에서 KV 캐시 93% 압축, 6B 토큰 미세조정(초록) | 초록만 |
| MHA2MLA | 2502.14837 | MHA/GQA에서 MLA로 데이터 효율적 전환(0.3–0.6% 데이터). Llama2-7B KV 캐시 92.19% 감소, LongBench 0.5% 하락(초록) | 초록만 |
| KIVI | 2402.02750 | KV 캐시 2비트 비대칭 양자화(초록) | 초록만 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../pagedattention/` | KV 캐시의 **배치**(블록 관리)를 다루고 GQA는 KV **크기** 자체를 줄이므로 직교한다. 두 폴더가 같은 산술을 쓴다: Llama-2-7B 512 KiB/토큰, Llama-3-8B 128 KiB/토큰이 우리 `03` §3의 값과 같다 |
| `../streamingllm/` | "어떤 K, V를 남기나"(롤링 캐시 + sink)이고 GQA는 "토큰당 K, V를 얼마나 만드나"라 곱해진다 |
| `../flashattention/` | 같은 어텐션을 I/O 인식으로 계산(학습·prefill 중심). GQA는 디코딩 KV 로드를 줄인다. 둘은 서빙 스택에서 함께 쓰인다 |
| `../speculative_decoding/` | 둘 다 디코딩의 메모리 대역폭 병목을 겨냥하지만 방법이 다르다. 논문 §4가 speculative sampling을 직교한 접근으로 언급 |
| `../gptq/`, `../awq/` | 가중치 양자화. KV 캐시 양자화(KIVI 등)와 GQA는 곱해진다 |

## 4. GitHub·자료 표

| 자료 | 라이선스 | 확인 |
|---|---|---|
| `google/flaxformer` (논문 §3.1이 인용한 구현 기반) | Apache-2.0, 별 371, 마지막 push 2024-04-12 | `repo/`에 `--depth 1` clone, HEAD `399ea3a85e9807ada653fd0de1a9de627eb0acde`(2.8 MB). 정적으로만 읽음 |
| GQA 전용 저장소 | — | 논문이 가리키는 별도 공개 저장소 없음. flaxformer에 `num_kv_heads`, GQA, mean-pool 변환 코드가 없다(`04` D1) |
| 공개 config(가중치 아님) | 각 모델 라이선스 | config.json만 받음: Llama-2-7B/70B, Llama-3-8B/70B(NousResearch 미러), Mistral-7B-v0.1, Qwen2.5-7B/72B |
