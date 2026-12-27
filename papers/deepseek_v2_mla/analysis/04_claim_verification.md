# 04. 주장 검증과 공식 코드 정적 대조

- **C1–C13**: 이후 문헌과 우리 재계산이 논문의 주장을 확인·수정·반박·보류한 기록입니다. 근거 수준을 표시합니다. **본문**은 내려받은 PDF에서 해당 문장을 읽은 것, **초록**은 arXiv API 초록만 읽은 것, **우리**는 03의 재계산입니다.
- **D1–D8**: 공식 모델 코드(Hugging Face `deepseek-ai/DeepSeek-V2`의 `modeling_deepseek.py`, `config.json`)와 논문의 정적 대조입니다. 실행하지 않았습니다. 공식 GitHub 저장소 `deepseek-ai/DeepSeek-V2`(커밋 `ec98ee3`)에는 소스 코드가 없고 README, 기술 보고서 PDF, 그림뿐입니다.
- 판정 표기: 확인, 수정(논문 문구가 넓거나 부정확), 반박, 보류(근거 부족), 약함(통계·설계가 약함).

## 1. 이후 문헌과 재계산 (C)

| 번호 | 논문의 주장 | 판정 | 근거 |
|---|---|---|---|
| **C1** | MLA는 MHA보다 성능이 좋고 KV 캐시는 14%(소)·4%(대)(부록 D.2 Table 9) | **캐시 크기는 확인, 성능 우위는 약함** | 우리 03 §6.1: 캐시 열은 구성에서 재현(110.6K, 15.6K, 34.6K, 860.2K는 n_h d_h = 7168 가정). 성능: 소형은 Holm 후 유의 칸 없음(평균 +0.70), 대형은 BBH·MMLU·CMMLU만 유의(평균 +2.18). 단일 실행, **MLA 모델의 활성 파라미터가 −4%, −14%**, 통제된 독립 재현은 찾지 못함. 간접 증거: V3와 Kimi K2가 규모에서 MLA를 채택(본문 C11) |
| **C2** | MLA는 GQA 2.25그룹 상당의 캐시로 MHA보다 강하다(Table 1) | **캐시 동치는 확인, 성능 문구는 수정** | 우리 03 §3.3: 2.25 = 512(G = 2의 캐시) + 64(RoPE 키)이고 비정수라 실제 GQA가 아님. **같은 캐시에서 MLA ⊇ GQA**: TransMLA가 증명(본문 부록 A: "임의의 GQA 층은 투영 행렬 하나를 더해 MLA 층으로 쓸 수 있고 역은 일반적으로 불가능")하고 우리가 5개 (H, G)에서 순전파로 구성을 확인(1e-15). 단 이는 모델 클래스의 포함이고 **학습된 품질 비교는 논문에 없음**(01 I2). 같은 캐시에서 직접 학습 비교는 후속(GLA, GQLA 등)이 하나 아직 읽지 않음(초록: GLA는 MLA와 품질 비교를 주장) |
| **C3** | **KV 캐시 93.3% 감소**(초록, 5절, Fig. 1(b)) | **수정: MLA만의 효과가 아님** | 우리 03 §6.2: 원소 수 82.2% 감소 × KV 6비트 양자화(3.2.3절) = 93.34%. 67B의 KV 정밀도 BF16 가정. MHA2MLA도 Llama2-7B의 92.19%를 Int4 KV 양자화와 결합한 값으로 제시(본문 초록과 Fig. 5의 Int4HQQ·Int4Quanto 설정), TransMLA 93%는 구성별로 다름(초록). **인용 시 "MLA 82.2%, 6비트 KV 양자화 포함 93.3%"로 분리해야 함** |
| **C4** | 최대 생성 처리량 5.76배(3.2.3절) | **단서: 조건 의존, 재현 안 함** | 비교가 67B(BF16 가정)와 V2(FP8 가중치 + KV 6비트 + 최적화된 내부 구현)로 구조 외 변수가 섞임. 우리 03 §6.4 어림은 메모리 용량만으로 약 12배(가정 의존)라 5.76배와 다름. 이후: **TP 샤딩 문제**를 MLRA(초록: 단일 잠재 head가 나뉘지 않아 각 장치가 전체 캐시를 읽음), GLA·GTA(초록), TPLA, GQLA가 지적하고 해법을 제안. 하드웨어 분석(arXiv:2506.02523 초록)은 MLA가 attention을 compute-bound 쪽으로 옮긴다고 함. 우리 03 §4.5: 흡수형 484–498 FLOPs/원소 |
| **C5** | RoPE는 저랭크 KV 압축·흡수와 양립하지 않아 **분리 RoPE**가 필요(2.1.3절) | **확인(수학), "필요"는 수정** | 우리 03 §5: 점수가 c_qᵀ M_{j−t} c_j이고 모음 {M_Δ}의 계수 = d_h(8, 수치 정확히)이며 단일 흡수 행렬은 상대 오차 1.01. 확인. 그러나 **다른 해법이 존재**: Kimi Linear는 MLA 층에 **NoPE**를 써서 순수 MQA로 바꾸고 YaRN 같은 조정을 없앤다고 씀(본문, 하이브리드 설정이라 단독 MLA의 증거는 아님). MHA2MLA는 기여가 작은 차원에서 RoPE를 제거하는 partial-RoPE를 씀(초록). DeepSeek-V3.2의 DSA는 분리 RoPE를 유지한 MLA의 MQA 모드 위에 구현(본문) |
| **C6** | 분리 RoPE의 설계(d_h^R = d_h/2, 모든 head가 공유하는 키 하나)가 성능에 문제없음 | **보류(절제 없음)** | 논문에 d_h^R 절제나 RoPE 없는 변형과의 비교가 없음. 우리 03 §5.3: 위치 정보 경로가 MQA 형태라 head별 위치 키가 불가. 이후: Kimi Linear의 NoPE MLA 층은 KDA가 위치 정보를 맡는 하이브리드 조건에서 성능 우위를 보고. 단독 MLA에서 RoPE 키 크기의 영향은 읽지 못함 |
| **C7** | (논문에 명시 없음) MLA와 QK 정규화의 양립 | **상충하는 후속: 보류** | Kimi K2: QK-Norm은 MLA의 키가 완전히 만들어지지 않으므로 적용할 수 없다고 씀(본문), QK-Clip 제안. QK-Normed MLA(arXiv:2606.16310)는 RMSNorm이 정적 가중치와 토큰당 스칼라로 분해돼 흡수 경로를 유지하며 정확히 동치라고 주장(초록, 400M). 우리 03 §4.4는 **업-투영 앞**의 잠재 RMSNorm만 확인했고 키 뒤 정규화는 확인하지 않음 |
| **C8** | W^UK를 W^Q에, W^UV를 W^O에 흡수해 키·값을 계산하지 않아도 된다(2.1.2절) | **수정: 이득은 디코딩에서만, 비용이 따름** | 우리 03 §4.3–4.5: 합쳐 저장하면 질의 쪽 3.0배, 출력 쪽 3.64배 파라미터. 흡수형 핵심 FLOPs가 펼친 K·V 대비 3.4–3.5배, 읽기는 71배 적음. 키 하나를 약 171개 이상 질의가 볼 때는 펼친 쪽이 연산 우위(인과 prefill은 N ≳ 341). V3.2 부록 A: V3.1-Terminus에서 **학습·prefill은 MHA 모드, 디코딩은 MQA 모드**(본문). TyphoonMLA(초록): 공유 prefix에서는 naive와 absorb를 섞는 쪽이 이득 |
| **C9** | 효율은 커널 최적화에 의존(3.1.3절 "개선된 FlashAttention-2") | **확인(후속 커널)** | FlashMLA(MIT, README: H800 compute-bound 작업 최대 660 TFlops), TyphoonMLA, SnapMLA(FP8 파이프라인), AMLA(초록). 이들의 수치는 읽지 못했고 존재만 확인 |
| **C10** | 총 236B, 활성 21B | **확인** | 우리 03 §7: 구성에서 총 235,741,434,880 = HF safetensors `total_size`/2 정확히 일치. 활성은 정의에 따라 20.33–21.38B(21B로 반올림). Lite 총 15,706,484,224 정확히 일치, 활성 2.45B(논문 2.4B, 0.05B 차이) |
| **C11** | (후속) MLA는 DeepSeek 계열에서 유지된다 | **V3, V3.2 확인. V4는 불명** | **V3(arXiv:2412.19437)**: 본문이 "MLA와 DeepSeekMoE를 채택", 하이퍼파라미터가 128 head, d_c 512, d_c' 1536, d_h^R 64로 V2와 같음(본문 4.2절, HF config로 재확인, 61층이라 캐시 토큰당 35,136원소). **V3.2(arXiv:2512.02556)**: DSA를 MLA의 MQA 모드로 구현(본문). **V4(arXiv:2606.19348)**: 초록이 CSA와 HCA를 쓴다고 하고 본문에서 "MLA"가 0회 나옴. CSA가 MLA를 대체한 것인지 포함하는지는 읽지 않아 판정하지 않음 |
| **C12** | (후속) 다른 모델의 채택 | **일부 확인** | **Kimi K2(arXiv:2507.20534)**: "DeepSeek-V3와 비슷한 MLA", 1.04T 총·32B 활성, **head 수를 128에서 64로 줄여** 추론 비용을 낮춤(본문). **Kimi Linear(arXiv:2510.26692)**: KDA:MLA = 3:1 하이브리드, MLA 층 NoPE(본문, 해당 논문은 같은 학습 설정에서 풀 MLA를 앞선다고 주장). Mistral 등 다른 채택은 이 분석에서 확인하지 못함 |
| **C13** | (논문 서술) MLA가 내용과 위치를 분리한다 | **의도는 구성으로 확인, 학습된 표현은 초록 수준** | 우리 03 §5.3: 구성상 c^KV와 q^C가 위치를 바꿔도 비트 단위로 같음(자명). 114M 모델의 해석 가능성 연구(arXiv:2607.23054 초록)는 c^KV가 내용을 98% 보존하고 위치를 버린다고 보고. 1개 규모·1개 모델 |

### 변환 연구가 보여 주는 것 (C1, C2와 연결)
MHA2MLA(ACL 2025), TransMLA, X-EcoMLA, CARE는 **사전학습된 MHA·GQA 모델을 MLA로 바꿔 소량 데이터(0.6–1% 또는 6B 토큰)로 성능을 복구**했다고 보고합니다(초록). 이는 (a) MLA의 클래스가 기존 모델 가중치를 충분히 근사한다는 증거이고 (b) **복구에 추가 학습이 필요**하다는 뜻이라 "그대로 갈아 끼우기"는 아닙니다. 저랭크 근사가 정확하지 않다는 점도 같은 방향입니다. 두 방향 모두 초록 수준입니다.

## 2. 공식 모델 코드와 논문의 정적 대조 (D)

대상: `repo/hf_v2/modeling_deepseek.py`(78 KB, Apache-2.0 머리글)와 `config.json`. `DeepseekV2Attention`(682행)과 `DeepseekV2FlashAttention2`(907행)를 읽었습니다.

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| **D1** | 캐시는 c^KV와 k^R만, 토큰·층당 (d_c + d_h^R) = 576 | `forward`가 `kv_b_proj`로 `k_nope`, `value_states`를 head별로 만들고 `past_key_value.update(key_states, value_states, ...)`에 **펼친 K·V**를 넣음(key는 n_h × (d_h + d_h^R), value는 n_h × d_v → 토큰·층당 40,960) | **다름.** 참조 구현은 MLA의 캐시 이득을 주지 않음. 논문의 캐시 크기는 내부·vLLM·SGLang 구현에서 성립. 공식 README가 HF 코드는 내부 코드보다 느리다고 밝히고 vLLM(PR 4650)과 SGLang을 권함 |
| **D2** | 가중치 흡수(2.1.2절, 부록 C) | 흡수 경로가 없음. `kv_b_proj`를 쓰는 원래형(naive) 하나 | **다름(참조 구현).** 흡수형은 vLLM·SGLang 쪽이고 읽지 않음 |
| **D3** | 식 (9)–(13)에 정규화 없음. 3.1.2절은 잠재 벡터 뒤 RMSNorm과 배율을 말함 | `q_a_layernorm`(`DeepseekV2RMSNorm(q_lora_rank)`), `kv_a_layernorm`(`DeepseekV2RMSNorm(kv_lora_rank)`)가 있음. 병목 **배율**은 찾지 못함 | RMSNorm은 확인, 배율은 불명. 흡수에는 영향 없음(03 §4.4) |
| **D4** | 식 (14)–(17): q^R은 head별, k^R은 head 공유, 점수에 d_h + d_h^R 사용 | `q_b_proj` 한 행렬이 head별 (qk_nope 128 + qk_rope 64) = 192를 내고 `split`으로 나눔(W^UQ와 W^QR를 합친 것과 동치). `k_pe`는 `view(bsz, q_len, 1, qk_rope_head_dim)`로 **head 1개**, 모든 head에 방송. `softmax_scale = q_head_dim ** -0.5` (192) | **일치** |
| **D5** | 3.1.4절: YaRN을 분리 키에만, 길이 배율 √t = 0.0707 ln s + 1 (s = 40) | `DeepseekV2YarnRotaryEmbedding(self.qk_rope_head_dim, ...)`로 **rope 차원에만** 적용. `softmax_scale`에 `mscale * mscale` 곱, `yarn_get_mscale(40, 0.707) = 0.1 × 0.707 × ln 40 + 1 = 1.2608`. 논문 식과 같고(0.1 × 0.707 = 0.0707) 점수에 √t 두 번 곱해 **logit이 t = 1.5896배**(`mscale`과 `mscale_all_dim`이 같아 cos·sin 캐시에 곱하는 배율은 1) | **일치.** 논문의 "√t"가 점수에는 제곱으로 들어가는 점은 코드를 봐야 보임 |
| **D6** | 3.1.2절: 장치 제한 라우팅 M = 3, D = 8 | config `topk_method: group_limited_greedy`, `n_group: 8`, `topk_group: 3`, `routed_scaling_factor: 16.0`(상위 k 게이트 값에 곱함, 467행) | 일치. 배율 16은 논문 본문에 숫자가 없음 |
| **D7** | 3.1.2절: 초기화 표준편차 0.006, 균형 인자 α1 0.003 | config `initializer_range: 0.02`, `aux_loss_alpha: 0.001`, `seq_aux: true` | **다름(config가 학습 설정이 아닐 가능성).** 추론용 기본값인지 확인하지 못함 |
| **D8** | 부록 B V2-Lite: 질의 압축 없음, 64 전문가 | Lite config `q_lora_rank: null`, 코드가 `if self.q_lora_rank is None: self.q_proj`, `n_routed_experts: 64`, `moe_intermediate_size: 1408` | 일치. V2 코드의 `topk_method == "gready"` 철자(Lite는 "greedy")는 V2 config가 `group_limited_greedy`라 영향 없음 |

## 3. 정리: 인용 시 붙일 것

- KV 93.3%는 **MLA 82.2% × KV 6비트 양자화**로 분해해서 인용합니다(C3).
- 5.76배는 조건(FP8, 6비트 KV, 내부 구현, 하드웨어)을 붙여 인용합니다(C4).
- "MLA > MHA"는 단일 실행·파라미터 불일치·소형에서 보정 후 비유의로 약합니다(C1).
- "GQA 2.25그룹"은 캐시 원소 수만의 동치입니다(C2).
- 공식 HF 코드는 MLA 캐시 이득을 구현하지 않았습니다(D1, D2).
