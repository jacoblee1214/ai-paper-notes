# 02. 계보, 가까운 대안, 관련 분석, 자료

이 문서의 "읽은 범위"는 각 줄에 적었습니다. 이후 문헌 중 §3에서 "본문 확인"이라고 표시한 6편은 본문까지 읽었고 나머지는 arXiv 초록까지입니다(`04`에서 판정에 쓰는 범위도 같습니다). 웹 검색은 2회, arXiv API(curl)와 `gh api`로 나머지를 확인했습니다.

## 1. 계보

```
사인 절대 위치(Vaswani 2017) ─┐
상대 편향(Shaw, T5), ALiBi ───┤
                              ├─ RoPE (RoFormer 2021/2024) ── base 키우기(Code Llama, Llama 3: θ = 500k)
NoPE(Haviv 2022, Kazemnejad 2023)┘        │                    PI / NTK / YaRN (문맥 확장)
                                          └─ partial rotary (GPT-NeoX 2022, DeepSeek-V2의 분리 RoPE)
                                                    │
        Round and Round (2024.10) ── 주파수별 사용 분석 + p-RoPE ──┬─ Gemma 4 global 층의 p-RoPE (구현 문서)
                                                                    ├─ partial RoPE의 수렴 연구, 학습 가능한 주파수(LeRoPE), head별 주파수(AdaRoPE)
                                                                    └─ RoPE/NoPE 혼합 구조(Cohere, SWA+NoPE)와 그 기계적 분석
```

- **RoPE 원전**: 내적이 상대 위치에만 의존하도록 쿼리·키를 회전합니다. 이 저장소의 `roformer/`가 식과 "장거리 감쇠" 주장을 다시 검산했습니다. 이 논문은 그 감쇠 주장을 정면으로 반박하는 후속입니다(`roformer/`의 `04` C1은 이 논문을 초록으로만 읽고 "수정"으로 판정했습니다. 본문으로 확인한 결과는 이 폴더의 `03` §2와 `04` C1입니다).
- **NoPE 계열**: 인과 마스크만으로 위치를 배운다는 결과(Kazemnejad 외, arXiv:2305.19466)입니다. 이 논문은 NoPE가 한 head 안에서는 대각·이전 토큰 패턴을 만들 수 없다는 명제 5.2로 NoPE와 RoPE가 상보적이라고 주장합니다. 명제 5.2는 한 head를 고립시킨 표현력 결과이고 Kazemnejad의 보편 근사 증명과 모순이 아닙니다(논문 부록 A.2도 같은 말을 합니다).
- **base를 키우는 흐름**: Code Llama(arXiv:2308.12950)가 처음 제안했고 Llama 3(arXiv:2407.21783)가 500,000을 씁니다. 이 논문은 "감쇠를 늦춰서"가 아니라 "낮은 주파수가 더 느려져 의미 채널이 길게 유지돼서"로 설명합니다(§2.2, §6).
- **partial rotary**: 논문 부록 D가 lucidrains/x-transformers 이슈 #40(2021-05-10, 닫힘, 제목 "Reason for doing partial rotary embedding?"), GPT-NeoX(Black 외, 2022), DeepSeek-V2(Liu 외, 2024)를 앞선 사례로 들고 "p-RoPE가 더 동기가 분명하다"고 말합니다. 즉 p-RoPE의 새로움은 "일부만 회전한다"가 아니라 **"어느 주파수를 남기고 어느 것을 버리나(낮은 쪽을 버림)"를 분석으로 정한 것**입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 |
|---|---|---|
| RoPE 정의, 식 (3) | Su 외, Neurocomputing 2024 | 그대로 사용, ρ(g)^i = ρ(ig)로 정리 |
| 거리 감쇠 통념 | Su 외 2024 §3.4.3, Xiong 외 2023, Code Llama | 반박 대상 |
| 정렬된 q, k 대 무작위 q, k | 이 논문의 그림 2 | 새 관찰. 주석 5가 정렬 가정을 직접 지적 |
| 주파수별 노름으로 사용량 측정 | Cauchy–Schwarz 상한 | 새 지표(노름 ≠ 기여, `04` C3) |
| 위치형 head(대각, 이전 토큰) | induction head 계열(Olsson 외 2022) 등. 논문은 "아마 이미 알려짐"이라고 §B.1에 적음 | 구성과 NoPE 불가능성 증명이 새 부분 |
| apostrophe head | 논문이 "아는 한 처음 식별"(§B.1) | 새 사례 |
| 낮은 주파수의 한계(정리 6.1) | 무리수 회전의 조밀성(Masur–Tabachnikov 2002) | d = 2 증명 |
| p-RoPE | partial rotary(GPT-NeoX 이슈 #40) | 남기는 주파수 선택 기준을 분석으로 제시 |
| 무작위 위치(Ruoss 2023)의 재해석 | 부록 B.3 | 낮은 주파수 사용을 유도한다는 추측(검증 안 함) |

## 3. 가까운 대안과 이후 흐름 (표시한 6편은 본문, 나머지는 초록 수준)

| 논문 | 번호 | 판 | 요지(초록) | 이 논문과의 관계 |
|---|---|---|---|---|
| Fractional Rotation, Full Potential? Partial RoPE | arXiv:2603.11611 | EMNLP 2026 메인 숏페이퍼 | 차원의 약 10%만 회전해도 수렴이 full RoPE와 같고 RoPE 캐시 10배 절감 | p-RoPE의 "일부만 써도 된다"를 여러 구조·길이·데이터에서 검증한 쪽(본문 확인). 앞쪽 K% 차원만 회전하고 어느 주파수를 남기는지는 본문에도 정의가 없어 p-RoPE와 같은 정의인지 불명. 주 실험 단일 시드(`04` C6) |
| LeRoPE: Learnable RoPE Frequencies | arXiv:2607.10134 | arXiv(학회 미확인) | 주파수 스칼라를 학습, 52M–2.5B, 높은 노름의 위치형 대역이 나타남, RoPE는 같은 성능에 3.4% 더 많은 FLOPs 필요 | 주파수 선택을 학습에 맡김(본문 확인). baseline에 p-RoPE(p = 0.75)를 두었고 RoPE와의 차이가 시드 잡음 이하(−0.0006 nat 안팎)라 낮은 주파수 제거의 이득은 작다는 쪽(`04` C6) |
| AdaRoPE: Not All Attention Heads Should Rotate and Scale Equally | arXiv:2607.19363 | ICML 2026 | head 역할마다 다른 주파수 범위·스케일이 필요, partial RoPE와 NoPE baseline보다 낫다 | 이 논문의 "head마다 주파수 용도가 다르다"의 일반화(본문 확인). p-RoPE(PRoPE)를 baseline으로 비교. p-RoPE 대 RoPE는 백본마다 부호가 섞임(`04` C6) |
| Rope to Nope and Back Again | arXiv:2501.18795 | arXiv | RoPE, NoPE, QK-Norm의 attention 패턴 분석과 전역·국소 혼합 구조 | NoPE와 RoPE가 상보적이라는 방향 |
| Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval | arXiv:2609.38530 | arXiv | 22개 모델에서 RoPE 모델은 위치형 검색, RoPE/NoPE 혼합은 의미형 검색으로 이동 | 위치형 대 의미형 이분법의 모델 규모 측정 |
| Massive Values in Self-Attention Modules... | arXiv:2502.01563 | ICML 2025 | Q, K의 특정 영역에 큰 값이 집중하고 RoPE가 원인 | 낮은 주파수 대역의 큰 노름과 같은 현상으로 보임(본문 확인). 이 값을 교란하면 맥락 과제만 무너지나 "의미"와 "상수 bias"를 가르지는 못함(`04` C3, C5) |
| Massive Spikes in LLMs are Bias Vectors | arXiv:2606.02288 | arXiv | 스파이크 토큰이 상수 벡터이고 RoPE에서 낮은 주파수 대역("회전 안정 구역")에 보존됨 | 낮은 주파수 큰 노름이 의미 채널이 아니라 bias일 수 있다는 쪽(본문 확인, LLaMA-2-7B 한 모델의 sink 채널 분석, `04` C5) |
| On the token distance modeling ability of higher RoPE attention dimension | arXiv:2410.08703 | EMNLP 2024 Findings | 차원별 기여를 재어 장거리 정보에 쓰이는 "Positional Heads"를 식별 | 같은 달의 병행 연구(본문 확인). 이쪽의 "높은 차원"은 **낮은 주파수**이고 "Positional Heads"는 낮은 주파수가 장거리 위치를 가르는 head라 이 논문의 위치형(높은 주파수)과 다른 개념(`04` C4) |

- **Gemma 4의 p-RoPE (모델 카드·config 확인, 2026-12-27)**: Hugging Face `google/gemma-4-31B-it` 모델 카드가 "global layers ... apply Proportional RoPE (p-RoPE)"라고 적고(Apache 2.0), `config.json`(31B, 12B, E4B, 26B-A4B 네 크기 모두)의 `full_attention` 층이 `rope_type: proportional`, `partial_rotary_factor: 0.25`, `rope_theta: 1e6`, `global_head_dim: 512`(head_dim 256과 별도), `sliding_attention` 층은 `rope_type: default`, `rope_theta: 1e4`입니다. 층 배치는 슬라이딩 5층 다음 전역 1층이고 마지막 층이 전역입니다(31B 60층, 12B 48층, 26B 30층, E4B 42층). vLLM `gemma4_rope` 문서는 정의를 "주파수 지수의 분모가 head_dim(rotary_dim이 아님)이고 회전하지 않는 차원은 0으로 채운다(cos=1, sin=0)"로 설명하며 논문 부록 D의 코드와 일치합니다(`03` §6). 해석 주의: Gemma 4의 보존 비율은 0.25(가장 느린 75% 주파수를 회전하지 않음)이고 이 논문 표 2의 0.75와 다릅니다. 이 설정이 논문의 결과에서 나왔다는 설명은 모델 카드에 없습니다(기술 보고서는 찾지 못함). 이것이 p-RoPE가 실제 모델에 채택됐다는 가장 직접적인 증거입니다.

## 4. 이 저장소·이웃 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `roformer/` | RoPE 원전의 식·감쇠 주장 검산. 이 논문은 감쇠 주장을 반박합니다. 그쪽의 `04` C1이 이 논문을 초록으로만 읽고 "수정"으로 판정했으므로 이 폴더의 본문 확인이 그 증거 수준을 올립니다. 그쪽의 후속 읽기 항목(R4)이 정확히 이 일입니다 |
| `attention_sink_emerges/` | sink를 key bias로 규정. 이 논문의 낮은 주파수 큰 노름 대역(BOS를 가리키는 상수 벡터)은 같은 현상의 위치 인코딩 쪽 얼굴일 수 있습니다(추측, `04` C5). 그쪽은 위치 임베딩(RoPE 등)을 바꿔도 sink가 생긴다고 보고합니다 |
| `massive_activations/` | 거대 활성이 입력 무관 상수 bias로 작동. 낮은 주파수 q, k 대역이 상수 벡터라는 이 논문의 E.1과 겹칩니다(추측) |
| `streamingllm/` | 윈도 attention이 첫 토큰을 잃으면 깨짐. RoPE에서는 캐시 안 순번으로 위치를 매기는 방식이어서, "낮은 주파수 대역이 BOS를 가리키는 채널"이라는 이 논문의 E.1과 같은 메커니즘이 문맥 길이에서 깨지는 조건(`03` §5)과 이어집니다 |
| `gqa/`, `transformer/` | 비교 기준(attention 구조, head 수). 이 논문의 head 단위 분석은 GQA의 키 공유와 별개 |

## 5. GitHub와 자료 표 (확인 2026-12-27)

| 자료 | 링크 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2410.06205 | CC BY 4.0 (abs 페이지) | v3 분석 |
| ICLR 2025 페이지 | iclr.cc/virtual/2025/poster/30251 | - | 공식 목록 JSON에서 제목 일치 |
| 공식 코드 | 없음 | - | 논문이 링크한 것은 부록 D의 `apply_p_rope` 코드 조각뿐(jax). `gh search repos`에서 공개 저장소를 찾지 못함 |
| partial rotary 이슈 | github.com/lucidrains/x-transformers/issues/40 | 저장소 MIT | 2021-05-10 생성, 닫힘. 저장소 별 약 5,970, 마지막 push 2026-12-26 |
| Gemma 4 RoPE 구현 문서 | docs.vllm.ai `gemma4_rope` | 문서 | 위 §3 |
| Gemma 4 모델 카드·config | huggingface.co/google/gemma-4-31B-it 외 3개 | 모델 카드 | 위 §3 |

- **Gemma 7B, Llama 3.1 8B 가중치**는 받지 않았습니다. 이 논문의 주파수 사용 분석을 다시 하려면 가중치가 필요하고 GPU 작업이라 이번 분석에서는 하지 않았습니다.
