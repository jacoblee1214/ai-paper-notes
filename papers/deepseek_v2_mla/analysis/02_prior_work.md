# 02. 계보와 관련 분석: MLA는 무엇에서 왔고, 이후 무엇이 바뀌었나

범위 표시: 이후 문헌은 **초록 수준**(arXiv API)이거나, 내려받은 PDF의 해당 문장 수준(DeepSeek-V3, V3.2, V4, Kimi K2, Kimi Linear, TransMLA, MHA2MLA)입니다. 표본으로 읽은 곳을 `04`에서 주장별로 구분합니다.

## 1. 계보: KV 캐시를 줄이는 축은 무엇인가

KV 캐시 원소 수는 (토큰 수) × (층 수) × (토큰·층당 폭)입니다. 줄이는 방법은 어느 인자를 줄이느냐로 갈립니다.

| 줄이는 인자 | 방법 | 이 저장소의 분석 | MLA와의 관계 |
|---|---|---|---|
| **폭: KV head 수** | MQA(arXiv:1911.02150), GQA(arXiv:2305.13245) | [`../gqa/`](../gqa/) | MLA의 직접 대안. MLA는 head 수는 그대로 두고 head들이 공유하는 저차원 잠재 공간에서 KV를 만든다. GQA는 d_c = 2·G·d_h인 MLA의 특수한 경우다(03 §5.4, 순전파로 확인) |
| 폭: 저차원 투영 | 이 논문 | — | |
| **길이: 토큰 수** | 토큰 축출(H2O), 싱크+윈도(StreamingLLM) | [`../h2o_kv/`](../h2o_kv/), [`../streamingllm/`](../streamingllm/) | **직교**. MLA 캐시에도 토큰 단위 축출을 걸 수 있다. 다만 두 분석 모두 head별 키를 전제하는 부분이 있어 잠재 벡터 캐시에 그대로 쓰는지는 확인하지 않았다 |
| 길이: 읽는 양만 줄임 | 희소 attention(NSA) | [`../native_sparse_attention/`](../native_sparse_attention/) | NSA는 캐시를 줄이지 않고 읽는 양을 줄인다(캐시는 Full의 1.07배). DeepSeek-V3.2의 DSA는 MLA의 MQA 모드 위에 세웠다(04 C5). 즉 캐시 폭(MLA)과 읽는 길이(희소)는 곱해진다 |
| **정밀도: 비트 수** | KV 양자화, 변환 부호화 | [`../kv_transform_coding/`](../kv_transform_coding/) | V2 자체가 KV 6비트를 썼고(3.2.3절) 93.3%에 섞여 있다(03 §6). KVTC는 보관용 PCA 압축이라 대상이 다르다 |
| 메모리 관리(조각화) | PagedAttention | [`../pagedattention/`](../pagedattention/) | 직교. 토큰당 크기가 작아지면 블록당 토큰 수가 늘어 같은 블록 표를 쓸 수 있다. OPT-13B의 토큰당 800 KiB(그 분석 ④)에 비해 V2의 MLA는 토큰당 BF16 약 67.5 KiB(03 §6)다 |
| 커널 | FlashAttention | [`../flashattention/`](../flashattention/) | 논문 3.1.3절은 "개선된 FlashAttention-2 기반"으로 MLA를 최적화했다고만 쓴다. 후속 커널(FlashMLA, TyphoonMLA, SnapMLA, AMLA)은 04 C9 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| MHA 정의 | Vaswani 외 2017 | 2.1.1절 식 (1)–(8) |
| MQA, GQA | Shazeer 2019(arXiv:1911.02150), Ainslie 외 2023(arXiv:2305.13245) | 논문이 직접 인용하고 부록 D.1에서 MHA와 비교 |
| 저랭크 분해 | LoRA류 아이디어 | 논문이 출처를 따로 밝히지 않는다. 잠재 차원에서 헤드별 선형 복원이라는 점이 새롭다. 학습 가능한 병목 하나를 K와 V가 **함께** 쓰는 것(joint)이 핵심이다 |
| RoPE | Su 외 2024([`../roformer/`](../roformer/)) | 상대 위치만 쓰는 성질(roformer 분석 ①)이 분리 RoPE의 전제다. 03 §5에서 확인 |
| **분리 RoPE** | **이 논문** | head별 질의에는 RoPE 차원 d_h^R = 64를 따로 주고 키는 head 공유 하나만 둔다 |
| YaRN | Peng 외 2023(arXiv:2309.00071) | 3.1.4절. 분리 키 k^R에만 적용 |
| DeepSeekMoE | Dai 외 2024(arXiv:2401.06066) | 2.2절. 세밀 전문가 + 공유 전문가. GShard와 비교 |
| GRPO | DeepSeekMath(arXiv:2402.03300) | 4.2절 |

## 3. 이후 문헌이 바꾼 것 (계보의 아래쪽)

| 방향 | 논문 | 바뀐 점 (근거 수준) |
|---|---|---|
| **채택·유지** | DeepSeek-V3(arXiv:2412.19437) | MLA를 그대로 씀. 본문 식 (1)–(9)이 V2와 같은 구조이고 128 head, d_c 512, d_c' 1536, d_h^R 64(HF config, 본문 §4.2). 캐시 대상은 c^KV와 k^R(본문 문장 확인) |
| | Kimi K2(arXiv:2507.20534) | "DeepSeek-V3와 비슷한 MLA", **head 수를 128에서 64로 줄임**(디코딩 비용), QK-Norm은 MLA에 적용할 수 없다고 써서 QK-Clip을 제안(본문 문장 확인) |
| | Kimi Linear(arXiv:2510.26692) | KDA(선형)와 MLA 층을 3:1로 섞고, **MLA 층에 NoPE**를 씀. 이유로 NoPE MLA는 순수 MQA로 바꿀 수 있어 디코딩이 효율적이라고 씀(본문 문장 확인) |
| **희소화와 결합** | DeepSeek-V3.2(arXiv:2512.02556) | DSA를 "MLA의 MQA 모드" 위에 구현. 학습·prefill은 MHA 모드, 디코딩은 MQA 모드라고 부록 A에 씀(본문 문장 확인) |
| **MLA를 대체한 흔적** | DeepSeek-V4(arXiv:2606.19348) | 초록에 CSA와 HCA의 혼합 attention을 쓴다고 하고 **본문에서 "MLA"라는 글자가 한 번도 나오지 않음**(pdftotext 검색 0건). 이 문장만으로 V4가 MLA를 완전히 버렸다고 결론짓지 않음(CSA 설계가 MLA와 어떤 관계인지 읽지 못함) |
| **기존 모델을 MLA로 변환** | MHA2MLA(arXiv:2502.14837, ACL 2025) | partial-RoPE(기여가 작은 차원에서 RoPE 제거) + 키·값 결합 SVD로 사전학습 모델을 MLA로. 초록: 데이터의 0.6–1%로 복구, Llama2-7B에서 KV 92.19% 감소(KV 양자화와 결합한 수치), LongBench 약 1% 하락 |
| | TransMLA(arXiv:2502.07864. NeurIPS 2025 공식 목록에 "TransMLA: Migrating GQA Models to MLA with Full DeepSeek Compatibility and Speedup"이 있어 같은 논문의 학회판 제목으로 보이나 저자는 대조하지 않음) | GQA → MLA. 같은 KV 예산에서 MLA가 GQA보다 표현력이 엄격히 높다고 **증명**(부록 A). 초록: Llama-2-7B에서 KV 93% 압축, 8K에서 10.6배 가속, 6B 토큰 미세조정 |
| | X-EcoMLA(arXiv:2503.11132), CARE(arXiv:2603.17946, ICLR 2026) | 사후 증류, 공분산 인지 + 층별 랭크 할당으로 변환 품질을 높임(초록) |
| **MLA 변형** | GLA, GTA(arXiv:2505.21487) | 단일 잠재 head가 tensor parallel로 쪼개지지 않는 문제를 풀려 잠재를 여러 그룹으로 나눈 Grouped Latent Attention을 제안(초록) |
| | MLRA(arXiv:2603.02188, ICLR 2026), GQLA(arXiv:2605.15250), TPLA(arXiv:2508.15881) | 같은 TP 샤딩 문제의 다른 해법들(초록) |
| | MTLA(arXiv:2505.13544, NeurIPS 2025) | MLA 위에서 시간 축으로도 인접 KV를 합쳐 캐시를 더 줄임(초록) |
| | Thin Keys(arXiv:2603.04427) | 선택(Q·K)에는 낮은 차원이면 충분하다는 논리로 사전학습 모델의 키를 SVD 분해. GQA·MLA는 사전학습 전에 설계해야 한다고 구분(초록) |
| **분석** | Hardware-Centric Analysis(arXiv:2506.02523) | MLA는 attention을 compute-bound 쪽으로 옮기고, 잠재 행렬을 재사용하느냐 재계산하느냐 두 실행 방식이 있다고 분석(초록). 03 §4의 연산량 산술과 같은 방향 |
| | Through the Bottleneck(arXiv:2607.23054) | 114M 모델에서 c^KV가 내용 표현만 남기고 위치 정보를 버린다는 해석 가능성 연구(초록) |
| | QK-Normed MLA(arXiv:2606.16310) | RMSNorm의 정적 가중치를 질의 쪽 투영에 흡수하고 동적 통계는 토큰당 스칼라로 줄이면 QK 정규화가 MLA의 잠재 디코딩 경로와 정확히 같다고 주장(초록, 400M 실험). Kimi K2가 "적용 불가"라고 쓴 것과 상충해 보임 |
| **하드웨어·커널** | FlashMLA(`deepseek-ai/FlashMLA`, MIT), TyphoonMLA(arXiv:2509.21081), SnapMLA(arXiv:2602.10718), AMLA(arXiv:2509.25224) | 디코딩은 흡수(absorb) 커널, 학습·prefill은 naive 커널이 보통이라는 구분(TyphoonMLA 초록) |

## 4. 이 저장소 다른 분석과의 관계 (링크 확인: `ls`로 폴더 존재 확인함)

| 폴더 | 관계 |
|---|---|
| [`../gqa/`](../gqa/) | KV 캐시를 정확히 H/G배 줄이는 GQA의 순전파 검산. MLA는 같은 캐시 예산에서 더 일반적인 형태(03 §5.4에서 GQA ⊂ MLA를 순전파로 확인). gqa 분석 ③의 "공개 config로 센 KV 캐시"와 같은 방식을 03 §6에서 V2·67B에 적용 |
| [`../roformer/`](../roformer/) | 분리 RoPE가 필요한 이유의 뿌리. roformer 분석의 회전 행렬 R(p)^T R(p') = R(p' − p) 성질을 03 §5에서 흡수 가능성 판정에 씀 |
| [`../native_sparse_attention/`](../native_sparse_attention/) | 같은 DeepSeek 계열. NSA는 읽는 양, MLA는 캐시 폭. NSA 분석 ③("NSA는 KV 캐시를 줄이지 않는다")과 짝 |
| [`../h2o_kv/`](../h2o_kv/), [`../streamingllm/`](../streamingllm/) | 토큰 축 압축. 폭 축(MLA)과 곱해지는지는 확인하지 않음 |
| [`../pagedattention/`](../pagedattention/) | 메모리 관리. 토큰당 캐시가 작아지는 만큼 같은 메모리에 더 긴 문맥·더 큰 배치가 들어감(03 §6 어림) |
| [`../kv_transform_coding/`](../kv_transform_coding/) | KV의 압축 가능성(낮은 유효 랭크)을 사후에 PCA로 이용. MLA는 그것을 구조에 박은 것이라는 해석은 가능하나 두 분석이 같은 모델·지표를 쓰지 않아 직접 비교하지 않음 |
| [`../flashattention/`](../flashattention/) | 타일링·온라인 softmax. MLA 디코딩 커널도 그 위에 있다는 점은 논문 3.1.3절의 한 문장뿐 |
| [`../gated_deltanet/`](../gated_deltanet/) | Kimi Linear가 KDA(Gated DeltaNet의 세분화)와 MLA를 3:1로 섞음. 하이브리드에서 MLA가 전역 attention 층의 후보라는 점 |
| [`../mixture_of_transformers/`](../mixture_of_transformers/) | MoE 쪽 비교(전문가 라우팅 대 모달리티별 파라미터 분리). DeepSeekMoE는 이 분석의 범위 밖 |

## 5. 공식 자료 표 (확인일 2026-12-27)

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 공식 GitHub | `github.com/deepseek-ai/DeepSeek-V2` | 코드 MIT, **모델은 별도 DeepSeek 모델 라이선스(LICENSE-MODEL)** | 5,055 | 2024-09-25 | 커밋 `ec98ee3`. **소스 코드가 없고** README, 기술 보고서 PDF, 그림뿐입니다(저장소 크기 2.4 MB) |
| 모델 코드 | Hugging Face `deepseek-ai/DeepSeek-V2`의 `modeling_deepseek.py`(78 KB), `configuration_deepseek.py`, `config.json` | 파일 머리에 Apache-2.0 | — | — | 참조 구현. 속도는 내부 코드보다 느리다고 README가 밝히고 vLLM(PR 4650)·SGLang을 권함 |
| V2-Lite | `deepseek-ai/DeepSeek-V2-Lite` | 모델 라이선스 | — | — | config와 modeling 파일만 정적으로 읽음 |
| 커널 | `github.com/deepseek-ai/FlashMLA` | MIT | 13,386 | 2026-12-02 | 정적 확인(README), 현행 판은 V3·V3.2·V4.0과 Hopper를 지원에서 뺐다고 적음 |
| 변환 | `github.com/fxmeng/TransMLA`(별 0은 API가 돌려준 값), `github.com/JT-Ushio/MHA2MLA`(Apache-2.0, 별 217) | — | — | — | 읽지 않음 |
| 서빙 | vLLM(Apache-2.0, 별 99,670), SGLang(Apache-2.0, 별 40,233) | — | — | — | MLA 구현을 정적으로 읽음(`03` §4.3): 둘 다 흡수를 합친 가중치가 아니라 곱셈 순서 변경으로 구현 |

내려받은 것: `config.json` 세 개(V2, V2-Lite, DeepSeek 67B)와 V3 `config.json`, V2·V2-Lite `modeling_deepseek.py`, 라이선스 파일을 `repo/hf_*`에 두었습니다(모두 1 MB 미만). 가중치는 받지 않았고 safetensors 색인의 첫 150바이트(메타데이터 `total_size`)만 범위 요청으로 읽었습니다.
