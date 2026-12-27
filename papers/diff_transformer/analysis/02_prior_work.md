# 02. 계보, 이후 변형, 이 저장소의 다른 분석과의 관계

표기 약속: **읽음**은 본문이나 표를 직접 읽은 것, **초록**은 arXiv 초록(API)만 읽은 것, **요약**은 웹 페이지를 요약 도구로 읽은 것입니다. 이후 문헌의 판정(`04`)은 이 수준을 넘지 않습니다.

## 1. 구성 요소의 출처

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| softmax 점곱 attention | Vaswani 외 2017 (`../transformer/`) | 두 지도 각각 |
| 차분 증폭기, 잡음 상쇄 헤드폰 | 전자공학(Laplante 외 2018 인용) | 동기 비유(2.1절). 신호 처리 이론은 가져오지 않음 |
| 배율을 층에 따라 바꾸는 스칼라 | 이 논문 | λ_init = 0.8 − 0.6exp(−0.3(l − 1)) |
| 재매개변수화 exp(q·k) − exp(q·k) + init | 이 논문 | 두 지수 항이 학습 역학을 맞춘다는 주장(2.1절) |
| head별 RMSNorm | Zhang & Sennrich 2019, headwise 정규화로 Wang 외 2023, Qin 외 2022 인용 | 식 (3)의 LN. GroupNorm(Wu & He 2018)으로 그림 |
| LLaMA 레시피(RMSNorm, SwiGLU, 편향 없음) | Touvron 외 2023, Shazeer 2020 | 기준선 "Transformer"도 같음 |
| FlashAttention 재사용 | Dao 외 2022, Dao 2023 (`../flashattention/`) | 부록 A의 두 분해 |
| 스펙트럼·rank collapse 논거 | Naderi 외 2024 | v2에 추가된 한 문장(인용) |
| 바늘 검색, 다샷 ICL, 환각 프로토콜 | Kamradt 2023, LWM, Bertsch 외 2024, Chuang 외 2024 | 평가 틀을 그대로 씀 |

## 2. 가까운 대안 (논문 이전과 동시기)

- **StreamingLLM(`../streamingllm/`)과 attention sink 문헌**은 softmax의 합 1 제약 때문에 의미 없는 토큰(보통 첫 토큰)에 attention이 쏠린다고 설명합니다. 차분 attention은 그 쏠림을 두 번째 지도에서 빼서 없애는 **구조적 대안**으로 읽을 수 있으나 논문 본문은 이 연결을 쓰지 않습니다(§4).
- **음수 attention 가중치를 허용하는 다른 설계**(Integral Transformer 초록이 Cog Attention과 Diff를 "음의 attention 점수를 도입한 방법"으로 묶음)가 있습니다. Cog Attention은 이 저장소와 이 분석에서 읽지 않았습니다.
- **정규화를 바꾸는 방법**: sigmoid attention(`../attention_sink_emerges/` §7.4)은 합 1을 없애 sink가 사라진다고 보고합니다. Diff는 정규화를 두 번 쓰고 빼는 쪽입니다.
- **gate 방법**: `../gated_attention/`의 SDPA 출력 sigmoid gate는 head별로 출력을 줄여 첫 토큰 attention을 46.7%에서 4.8%로 줄입니다. 계산 관점에서 Diff는 지도 단계의 뺄셈, gate는 출력 단계의 곱셈입니다.

## 3. 이후 논문이 바꾼 것

| 변형·후속 | 출처, 수준 | 바꾼 것 |
|---|---|---|
| **DIFF V2** | `microsoft/unilm/Diff-Transformer/Diff-Transformer-V2/`(코드 읽음, 커밋 2026-01-20·22), 저자 블로그(Hugging Face 2026-01-20, 본문 읽음) | ① Q head를 2배로 늘리고 K·V head 수는 유지(attention 모듈 파라미터는 기준선보다 많고, 늘어난 Q2 몫은 모델의 다른 부분에서 빌려 온다고 씀) ② **head별 RMSNorm 제거**("대규모 사전학습 후반에 불안정") ③ **λ를 토큰별·head별 sigmoid 투영으로 대체**(exp 재매개변수화와 depth 초기화 제거) ④ 같은 GQA 묶음의 인접한 두 head(같은 K, V)를 빼서 표준 FlashAttention과 기준선 속도로 디코딩. 블로그는 1T 토큰 지점에서 LM 손실 격차 0.02–0.03을 보고하고 벤치마크 수치는 아직 없다고 함. 동기 설명은 잡음 상쇄가 아니라 softmax 크기 제약(context RMS 하한)과 sink 제거 |
| Shared DIFF Transformer | arXiv 2501.17900, 초록 | 두 지도가 따로 만들어 파라미터가 중복된다고 보고 공유 기저 행렬 + 저랭크 갱신 |
| DINT Transformer | arXiv 2501.17486, 초록 | Diff가 전역 문맥 모델링과 행 정규화가 없다는 두 한계가 있다고 보고 전역 중요도 점수를 합침. (arXiv 관리 메모가 본 논문과 텍스트 중복을 표시) |
| **DEX** (Understanding Differential Transformer Unchains Pretrained Self-Attentions) | arXiv 2505.16333v3, NeurIPS 2025, 본문 읽음 | 직접 학습한 0.4B Diff와 표준 모델 한 쌍의 관찰로 이득 요인을 (1) 음수 attention의 표현력, (2) head 중복 감소, (3) 학습 동역학으로 제안(인과 개입 없음). 두 지도가 비현저 토큰에서 강하게 상관하지만(그림 1) 차분 attention은 표준보다 덜 희소함(그림 2). 사전학습 모델의 head 출력에 선형 변환 O − λf_D(O)를 더하는 적응(적응 데이터 < 0.01%)이며, 이 변환은 추론 시 W_O에 흡수됨(`04` C10) |
| Integral Transformer | arXiv 2508.18387, EMNLP 2025 main, 초록 | 음수 점수가 유용한 정보를 버린다고 보고 logit 분포에서 표집한 신호를 적분해 잡음을 줄이고 특수 토큰의 기여를 유지 |
| **Grouped Differential Attention (GDA)** | arXiv 2510.06949, 초록. Motif-2-12.7B(arXiv 2511.07464, 초록)가 5.5T 토큰 모델에 채택 | 신호용 head와 잡음 제어용 head를 **불균형**하게 배분(Diff의 1:1이 경직이라고 봄), 잡음 제어 head를 GQA식으로 반복해 줄임 |
| Differential Mamba | arXiv 2507.06204, AACL 2025, 초록 | 차분 설계를 Mamba에 그대로 옮기면 부족해 구조 변경이 필요 |
| DiffCLIP, Differential Multimodal Transformers, DiffLoRA | arXiv 2503.06626, 2507.15875, 2507.23588, 초록 | CLIP, PaliGemma 미세조정(LoRA), LoRA 어댑터에 차분 적용. DiffLoRA는 대부분 과제에서 다른 PEFT보다 낮고 HumanEval에서 LoRA +11점 |
| Threshold Differential Attention (TDA) | arXiv 2601.12145, 초록 | "sink-free, 초희소": 행 극값 임계와 길이 의존 게이트로 초과분만 남기고, Diff에서 영감을 받아 억제 뷰를 빼서 표현력을 보강. 99% 이상이 정확한 0이고 sink가 사라진다고 주장 |
| 적대 강건성 분석 | arXiv 2510.00517, ICLR 2026, 초록 | 차분 구조의 음의 기울기 정렬이 민감도를 키워 적대 공격 성공률이 오른다고 보고 |
| NDT (Non-Differential Transformer) | arXiv 2603.20704, 초록(IEEE 제출 중) | 이득이 잡음 상쇄가 아니라 지도마다 다른 개념을 담당하는 다중화일 수 있다고 보고 **양의 가중합만** 쓰는 변형을 제안. 감성 분석 데이터에서만 평가 |
| 통제 비교 연구 | arXiv 2605.20798v1, 본문 읽음 | 20개 변형을 1.2B(일부는 3B), 같은 데이터·같은 레시피, 3시드 기준선 잡음으로 재비교. Diff-Attn은 1.2B에서만 학습했고 CLIMB-12 평균 −0.005(z −2.45, 시드 1개, Bonferroni·Holm 후 비유의, BH에서는 유의). 이 연구의 Diff 구현은 head마다 Q·K를 d_h/2 폭으로 나누고 V는 전체 폭을 쓴다고만 적혀 있어(부록 B.7) head 수 반감, (1 − λ_init) 배율, GQA 처리가 확인되지 않음(`04` C2) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../attention_sink_emerges/` (arXiv:2410.10781) | 같은 달에 나온 논문. sink가 softmax 정규화에서 나오며 sigmoid attention에서는 사라진다고 보고. Diff는 정규화를 유지한 채 두 지도 차로 sink를 상쇄할 수 있는지가 질문이고, 이 논문은 sink 비율을 재지 않았습니다. 이 분석은 Diff 모델에서 같은 sink 지표를 재는 것을 R로 제안합니다 |
| `../gated_attention/` (arXiv:2505.06708) | 출력 gate로 sink를 4.8%로 줄이는 같은 목적의 경쟁 설계. 학습 안정성과 큰 학습률을 장점으로 내세웁니다. 두 논문 모두 한 번 실행 표가 많아 서로 직접 비교할 자료는 없습니다 |
| `../massive_activations/` (arXiv:2402.17762) | Diff의 Table 5(상위 활성 값 감소)는 같은 현상의 측정입니다. 거대 활성을 상수 bias로 보는 해석과, Diff가 상위 값을 낮춘다는 보고가 어떻게 이어지는지는 이 자료로 알 수 없습니다 |
| `../spike_sparse_sink/` (arXiv:2603.05498) | sink와 spike가 pre-norm 구조의 우연적 결합이라는 분석. head 차원이 sink의 지배적 요인이라는 보고는 Diff가 head 차원 d를 유지하며 head 수를 줄이는 구성과 겹칩니다(해석은 추정) |
| `../lvlm_attention_sinks/` (arXiv:2604.03316) | VLM의 시각 sink. Differential Multimodal Transformers(위 표)가 PaliGemma에 차분을 얹은 시도이나 sink를 직접 재지는 않음 |
| `../streamingllm/`, `../h2o_kv/`, `../kv_transform_coding/` | KV 캐시 쪽. Diff의 KV 캐시는 표준과 같아(`03` §2.2) 직접 이득이 없고, 논문은 "희소해진 attention으로 KV 압축"을 미래 과제로만 둡니다 |
| `../gqa/`, `../flashattention/` | DIFF V2가 GQA 묶음 안의 인접 head 뺄셈을 쓰는 점, 부록 A의 두 커널 호출 구성이 FlashAttention의 제약에서 나온 점 |
| `../mamba/`, `../mamba2/` | Differential Mamba 초록의 "Mamba에서도 과할당 문제"의 대상 |
| `../roformer/`, `../transformer/` | 기준 구조(RoPE, LLaMA 레시피) |


## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2410.05258 (v2) | arXiv 비독점 배포 라이선스(CC BY 아님) | 21쪽 |
| 공식 코드 | github.com/microsoft/unilm/tree/master/Diff-Transformer | MIT(저장소 전체, `Copyright (c) Microsoft Corporation`) | 별 22,255, 마지막 push 2026-12-23(저장소 전체), V1 파일의 마지막 갱신 2025-03-03, V2 폴더 2026-01-20·22. 우리 clone은 `Diff-Transformer/`만(sparse), HEAD `0ad33e0a` |
| customized-flash-attention | aka.ms/flash-diff (논문 각주) | 확인하지 않음 | 부록 A의 처리량 측정에 사용 |
| DIFF V2 블로그 | huggingface.co/blog/microsoft/diff-attn-v2(본문 읽음, 2026-12-27), 저자 노션 | 확인하지 않음 | 2026-01-20, 실험 진행 중, 벤치마크 수치 없음 |
| 통제 연구 | arxiv.org/abs/2605.20798 | 확인하지 않음 | 2026-05, EMNLP 2026 심사 중(arXiv comment), 코드는 "camera-ready에 공개 예정"이라고 적음 |
