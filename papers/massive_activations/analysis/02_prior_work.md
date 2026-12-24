# 02. 계보와 관련 분석

로봇 쪽 분석 저장소에는 같은 논문(arXiv:2402.17762)이 없습니다(README 전수 grep, 2026-12-24).

아래에서 "이 논문이 말한 것"은 논문 §6과 본문 인용에 근거하고, "이후"는 이 저장소의 다른 분석(README 인용 카드와 02)에서 가져온 것이며 제가 원문을 읽은 것은 아닙니다.

## 1. 계보

| 시기 | 연구 | 이 논문과의 관계 |
|---|---|---|
| 2019–21 | Clark 외 2019, Kovaleva 외 2019, Bondarenko 외 2021(BERT의 [SEP]에 attention 집중) | attention 집중 패턴의 선행. 이 논문 §6이 인용 |
| 2021 | Timkey와 van Schijndel(GPT-2 끝에서 둘째 층의 "rogue dimension", 크기 약 3,000), Kovaleva 외 2021 BERT Busters(LayerNorm 가중치 이상치) | 거대 크기 차원의 선행. 이 논문은 LLaMA2-13B의 LayerNorm 이상치 차원(2100)이 거대 활성 차원과 같다고 지적(§6) |
| 2022 | Dettmers 외 LLM.int8()의 outlier feature | 겉보기 유사 현상. 이 논문은 둘이 다르다고 주장하고 겹침이 없음을 보임(§2.3) |
| 2023 | Xiao 외 StreamingLLM의 attention sink | 이 논문은 sink를 시작 토큰에서 구분자·약한 단어까지 넓히고 원인을 거대 활성으로 설명. 이 저장소 `streamingllm/` |
| 2023 | Darcet 외 ViT registers, Miller의 softmax-off-by-one, Bondarenko 외 2023 | 이 논문이 register를 "학습된 bias"로 재해석하고(§5) off-by-one을 변형으로 시험(그림 40). 이 저장소 `vit_registers/` |
| **2024-02** | **이 논문** | 존재와 위치의 정리, 상수 bias 해석(개입), attention과의 연결, 명시적 bias 처방, ViT 확장 |

## 2. 이 논문의 새 것과 새롭지 않은 것

- **새 것으로 주장하는 것:** (i) 거대 활성이 (토큰, 특징) 스칼라로서 극소수이고 고정 차원에 있다는 정리, (ii) 평균 대체 개입으로 "입력 무관한 상수"를 가리킴, (iii) 식 2의 분해로 value 갱신이 거의 같다는 관찰, (iv) k', v'를 넣어 학습하면 사라진다는 처방, (v) register를 bias로 보는 대안 해석.
- **새롭지 않은 것:** attention 집중 자체(BERT [SEP], StreamingLLM), 큰 크기 차원의 존재(rogue dimensions), 값 갱신이 공통 상수라는 아이디어의 일부는 Bondarenko 외 2023의 "head가 아무것도 하지 않기 위해 outlier를 만든다"와 이어집니다(논문 §6이 인용만 하고 비교하지 않음).
- **개념적 선행으로 보이는 대안:** softmax의 합이 1이어야 해서 남는 attention을 버릴 자리가 필요하다는 StreamingLLM의 설명. 이 논문은 "버릴 자리"(sink)가 아니라 "상수 bias를 만드는 자리"로 해석을 옮깁니다. 둘이 같은 현상의 다른 서술인지는 이 논문이 구별하지 않습니다.

## 3. 이후 문헌과 이 저장소의 분석과의 관계

| 분석 | 관계 | 이 논문의 주장에 대한 함의 |
|---|---|---|
| `attention_sink_emerges/` (Gu 외, ICLR 2025) | 60M 모델을 직접 학습하며 sink 출현 조건을 정리. sink를 key bias로 규정. 학습 가능한 K bias를 두면 sink가 bias 위치로 옮겨 가고 V bias는 영향이 없다고 보고(표 4) | 이 논문의 그림 40(QK bias, V bias는 거대 활성을 못 없앰)과 방향이 맞고 규모와 변수 범위가 넓음. 단 그쪽 모든 표가 실행 1회 |
| `spike_sparse_sink/` (ICML 2026) | massive activation(spike)과 sink가 함께 생기는 것은 pre-norm이 이어 주는 구조적 우연이라고 보고, 7B를 100B 토큰으로 학습한 ablation으로 각각 따로 억제 가능하다고 주장 | 이 논문의 "거대 활성이 attention 집중을 일으킨다"(§4.1)는 인과 서술을 약화. 우리 분석은 그쪽 억제 정의(임계값)가 없음을 지적 |
| `gated_attention/` (Qiu 외, NeurIPS 2025) | head별 sigmoid gate가 첫 토큰 attention과 massive activation을 크게 줄임. value gate 변형에서 sink가 남은 채 M-Act 125 | massive activation은 sink의 필요조건이 아니라는 반례. 이 논문의 처방(k', v')과 다른 처방이 같은 결과를 냄 |
| `vit_registers/` (Darcet 외, ICLR 2024) | 고노름 토큰이 전역 정보를 저장한다고 해석. register를 더하면 밀집 예측과 LOST가 좋아짐 | 이 논문의 §5 해석이 대립하는 대상. 이 논문의 시험은 ImageNet 분류 하나이고 Darcet 외의 이득 과제(분할, 깊이, 객체 발견)는 시험하지 않음(`03` §7) |
| `streamingllm/` | sink 개념의 원전, KV 캐시 설계 | 이 논문은 sink 토큰을 앞에 붙인 GPT-2도 거대 활성이 남는다고 보임(그림 9, 10) |
| `mamba_first_token/` | Mamba 동역학에서 첫 토큰 방향으로 수렴을 증명 | 거대 활성이 attention 없이도 생기는지의 이론 쪽 짝. 직접 비교는 하지 않음 |
| `lvlm_attention_sinks/` | LVLM의 시각 sink를 층·과제별로 개입 | ViT/VLM 쪽 sink와 이 논문의 §5 관찰을 잇는 후속 |
| `dead_salmons/` | 해석 결과에 무작위 초기화 같은 영(null) 기준선을 요구하는 포지션 논문 | 이 논문의 개입에는 크기 맞춘 통제와 무작위 초기화·초기 체크포인트 기준선이 없음(`03` §8) |

**제목만 확인하고 읽지 않은 이후 논문(OpenReview 검색 결과, 2026-12-24):** "A Single Layer to Explain Them All: Understanding Massive Activations in Large Language Models"(ICML 2026), "Towards Understanding Massive Activations in Attention Sink Mechanism"(ICML 2026), "A Refined Analysis of Massive Activations in LLMs"(CoRR 2025, `spike_sparse_sink/` 02도 인용), "Where Massive Activations Come From: Causal Evidence from MLP Geometry"(ICLR 2027 제출). 제목만 근거이므로 주장 비교는 하지 않았습니다.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arxiv.org/abs/2402.17762 (v2, 2024-08-14) | arXiv 비독점 배포(nonexclusive-distrib/1.0) | - | - | 32쪽 |
| 공식 코드 | github.com/locuslab/massive-activations | MIT | 205 (2026-12-24) | 2024-03-04 | 커밋 `6521c05`(2024-02-27, 마지막 커밋 "update README"). 5.6 MB clone |
| 프로젝트 페이지 | eric-mingjie.github.io/massive-activations/index.html | - | - | - | 열어 보지 않음 |
| GPT-2 체크포인트 3개 | 코드 README의 Google Drive 링크(default, sink, attn_bias) | 명시 없음 | - | - | 받지 않음(가중치) |
| OpenReview | openreview.net/forum?id=F7aAhfitX6 | - | - | - | COLM 2024. 같은 제목의 ME-FoMo 2024(ICLR 워크숍) 구두 항목이 별도(`1ayU4fMqme`) |
| 로봇 쪽 대응 | 로봇 분석 저장소에 없음 | - | - | - | 가장 가까운 것은 attention 구조를 다룬 `radial_attention_vla`이나 직접 관계는 확인하지 않음 |
