# 02. 계보, 대안, 이후 연구

웹 검색은 3회(NeurIPS 발표문 1회 열람, 후속 문헌 검색 2회), 나머지는 arXiv API, `gh api`, Hugging Face 공개 API로 확인했습니다. 검색 결과로만 알게 된 항목은 "본문 미확인"이라고 적습니다.

## 1. 계보

| 연도 | 작업 | 이 논문과의 관계 |
|---|---|---|
| 1997–2015 | LSTM, Highway Networks, GRU | gate의 원형. 시간·깊이 방향 정보 흐름 조절 (서론) |
| 2020 | SwiGLU (Shazeer) | FFN의 gate. 이 논문은 attention 쪽 gate (§5.1) |
| 2022–2024 | FLASH, RetNet, Lightning Attention, Mamba, Gated DeltaNet | 선형 attention·SSM의 출력 gate. softmax attention이 아닌 계열 (§5.1) |
| 2023 | Quantizable Transformers (Bondarenko et al., arXiv:2306.12929, NeurIPS 2023) | **가장 가까운 선행 연구.** BERT·ViT에서 gated attention과 clipped softmax가 outlier와 극단적 attention 집중을 줄임. 양자화가 목적 (§5.1) |
| 2023 | StreamingLLM (arXiv:2309.17453) | sink 발견. 폴더 `streamingllm/` |
| 2024 | Massive Activations (Sun et al.), Switch Heads (Csordas et al.) | sink와 massive activation의 연결. Switch Heads는 sigmoid 라우팅이 포함된 attention MoE이고 이 논문의 부록 A.1이 "전문가 1개"로 줄이면 value gate와 같아져 이득이 남음을 보임 |
| 2025-03 | Forgetting Transformer (arXiv:2503.02130) | softmax attention 출력에 forget gate. 이 논문이 "비슷한 효과"로 인용 (§5.1) |
| 2025-04 | Softpick (arXiv:2504.20966) | 정류 softmax로 sink와 massive activation 제거. 대안 구조 (§5.2) |
| 2025 (ICLR) | When Attention Sink Emerges (arXiv:2410.10781) | sink 출현 조건 실험. softmax 정규화를 없앤 sigmoid attention에서 sink가 사라짐. 폴더 `attention_sink_emerges/` |
| **2025-05** | **이 논문** | head 전용 SDPA 출력 sigmoid gate를 위치·단위·활성 축으로 대규모 비교 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| `Y ⊙ σ(XW_θ)` 형태의 곱셈 gate | LSTM·Highway 계열, GLU (Dauphin et al., Shazeer 2020) |
| attention 출력에 gate | Forgetting Transformer, RetNet의 group norm 출력, Quantizable Transformers |
| 저랭크 W_V W_O 논거 | 이 논문 식 (6)–(8). "비선형이 표현력을 늘린다"는 Montufar et al. (2014) 인용 |
| sink = 남는 attention의 쓰레기통 | Xiao et al. 2023, Miller 2023, Gu et al. 2025 (§5.2) |
| 희소 gate가 sink를 없앤다 | 이 논문의 주장. 상관 증거 (`03` §3) |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `attention_sink_emerges/` (2410.10781) | 그 논문은 sink를 "key bias"로 보고 softmax 정규화가 원인이라고 봄. 이 논문의 gate는 **softmax는 그대로 두고 출력을 가려** 같은 결과(sink 소멸)를 얻는다는 점에서 대조. 그 논문도 모든 표가 실행 1회 |
| `spike_sparse_sink/` (2603.05498) | **독립 재현 성격의 증거.** 7B 100B 토큰 학습의 표 7에서 입력 조건부 SDPA gate 3종이 sink를 46.0%에서 4.5–31.2%로, spike를 186–316으로 줄이고 비조건부 gate는 그렇지 않음(그 폴더 `01`, `03` (d)). 방향은 이 논문과 같지만 그것도 시드 1개이고 "완전 제거"가 아니라 90% 안팎 감소. 이 논문의 "sink-free"보다 약한 서술이 맞다는 근거 |
| `streamingllm/` (2309.17453) | sink 원전. gate 모델에서는 첫 토큰 KV를 남겨야 하는지가 열린 질문 |
| `flashattention/` | gate 곱은 FlashAttention 출력 뒤에 붙으므로 커널 변경이 필요 없다는 점이 채택에 유리 (Qwen3-Next 구현도 SDPA 뒤 곱, `04` D6) |


## 4. 이후 채택과 후속 문헌

| 항목 | 내용 | 확인 수준 |
|---|---|---|
| **Qwen3-Next** | 공식 코드 README(2025-09-10 항목)가 Qwen3-Next-80B-A3B에 통합되었다고 적음. Hugging Face transformers의 `modular_qwen3_next.py`에서 q_proj를 query와 gate로 쪼개 `attn_output * torch.sigmoid(gate)`를 적용하는 것을 직접 읽음(elementwise형). 모델 config: 48층, `full_attention_interval=4`(4층에 1층만 이 softmax attention, 나머지는 Gated DeltaNet), 헤드 16, KV 헤드 2, head_dim 256 | 코드·config 직접 확인. 모델 품질에 gate가 기여한 몫은 공개 자료로 분리 불가 |
| Spike, Sparse and Sink (2603.05498, ICML 2026) | 위 표 | 우리 분석 폴더 |
| Value-State Gated Attention (arXiv:2510.09017) | gate를 입력이 아닌 value 상태에서 계산해 sink 생성 순환을 끊는다고 주장 | 제목·요약만(검색), 본문 미확인 |
| Sink-Aware Training (arXiv:2602.01203) "Attention Sink Forges Native MoE in Attention Layers" | vanilla, GPT-OSS식 sink(분모의 학습 가능한 bias), Qwen3-Next식 gated attention을 비교하며 sink 가중치가 암묵적 gate에 해당한다고 논함 | 제목·요약만, 본문 미확인 |
| Affine-Scaled Attention (arXiv:2602.23057) | softmax 정규화를 바꾸는 대안과 gated attention을 대비 | 제목·요약만 |
| A Unifying View of Attention Sinks (arXiv:2606.08105) | 출력 gate를 "null token으로 보내지 않고 no-op을 구현하는 방법"으로 위치시킴 | 제목·요약만 |
| Gated Sparse Attention (arXiv:2601.15305) | 희소 attention에 gate를 결합 | 제목만 |
| "Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention" (NeurIPS 2026 포스터) | gate가 outlier 질량을 낮추고 유효 랭크를 높인다고 분석 | 검색 결과 요약만, 본문 미확인 |

- **반박 문헌:** 이 논문의 주요 주장(sink 소멸, 성능 향상)을 직접 반박하는 논문은 검색 3회 안에서 찾지 못했습니다. 찾지 못했다는 것이 없다는 뜻은 아닙니다. 독립 재현으로 보이는 것은 `spike_sparse_sink`의 표 7 하나입니다.
- **빠진 대조:** gpt-oss의 학습 가능한 sink 항(softmax 분모에 헤드별 logit 하나)은 이 논문에서 비교되지 않았습니다. 같은 문제(남는 attention의 처분)를 푸는 가장 가벼운 구조라 gate와의 직접 비교가 없는 것이 가장 큰 공백입니다. 2602.01203이 이 비교를 하는 것으로 요약에 나오지만 본문은 확인하지 못했습니다.

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 규모·시점 |
|---|---|---|---|
| 공식 코드 | github.com/qiuzh20/gated_attention | MIT | 별 993, 마지막 push 2025-12-20, 분석 커밋 `f4c2a5f`. Qwen3 수정 모델링 파일, config, demo 하나. 학습·평가 코드 없음 (`04`) |
| 공개 가중치 | huggingface.co/QwQZh/gated_attention | 라이선스 필드 없음(API 응답 null) | 1B_baseline, 1B_gate_headwise, 1B_gate_elementwise (파일 3벌, 2025-05-10). 학습 토큰 수 미기재 |
| 논문 | arxiv.org/abs/2505.06708 | arXiv 비독점 배포 라이선스(`arxiv.org/licenses/nonexclusive-distrib/1.0`) | v1 하나 |
| 학회 | proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html | | NeurIPS 2025 구두 |
