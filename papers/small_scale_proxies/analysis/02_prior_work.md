# 02. 선행 연구, 계보, 이후 논문과의 관계

표기: **[읽음]**은 이 저장소에서 deep-dive했거나 논문 본문으로 확인한 것, **[초록]**은 reading_list의 초록 수준 기록, **[기억]**은 이 분석에서 원문을 열어 보지 않은 것입니다. 이후 문헌의 결론은 [초록]과 [기억]이면 확정으로 쓰지 않습니다.

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 위치 |
|---|---|---|
| qk-layernorm | Dehghani 외, ViT-22B (arXiv:2302.05442) [읽음: 이 논문의 인용 맥락만]. 이 논문 각주 2는 Gilmer 외의 "아직 발표되지 않은 조사"에 기반한다고 적음 | 작은 모델에서 효과 재현, 헤드별 대 전체 차원 비교(E.8) |
| attention entropy collapse | Zhai 외 (arXiv:2303.06296) [인용 맥락만] | logit 성장의 결과로 서술(§3.1.1) |
| z-loss | Chowdhery 외, PaLM (arXiv:2204.02311) [인용 맥락만] | 계수 1e-4, 출력 logit 발산의 완화 |
| 독립(decoupled) weight decay | Loshchilov·Hutter, AdamW (진행 순서 83번, 예정) | PyTorch·Optax 기본 구현과의 차이를 LR 민감도로 측정(§3.2.2) |
| μParam | Yang 외, Tensor Programs V (진행 순서 84번, 예정) | "simple"(층별 LR만)과 "full"을 구분해 시험 |
| warm-up과 곡률 | Gilmer 외 (arXiv:2110.04369) [인용 맥락만], Edge of Stability(Cohen 외) | §4 관련 연구에서 spike 설명으로 소개 |
| 파라미터 노름 성장 | Merrill 외 (arXiv:2010.09697), Lee(블로그 노트) [인용 맥락만] | logit 제곱 의존 가설의 바탕(부록 C) |
| LR 대 손실 곡선을 크기별로 그리기 | Yang 외 (최적점 중심화 용도), Zhai 외 (LR을 두 배로 올려 불안정 유도) | 이 논문은 이를 불안정 진단 도구로 정식화(LR sensitivity) |

## 2. 이 저장소 안의 관계

| 논문 | 관계 |
|---|---|
| 79번 `muon_scalable/` (Muon is Scalable) | 둘 다 "AdamW의 하이퍼파라미터를 어떻게 다른 설정으로 옮기나"를 다룹니다. Muon 쪽은 **갱신 RMS를 0.2로 맞춰** 갱신 크기를 고정하고, 이 논문은 **기울기 RMS가 ε에 가까워지면 Adam 갱신이 작아진다**(그림 11–13)고 보여 줍니다. 두 서술은 "갱신 크기가 층·규모에 따라 변한다"는 같은 문제의 양면입니다. 단, 이 논문은 Muon을 다루지 않고 Muon 논문은 qk 불안정을 다루지 않으므로 직접 비교는 없습니다. |
| 80번 `fantastic_optimizers/` | 옵티마이저 비교에서 "조정 예산을 같게"를 강조합니다. 이 논문의 LR 민감도(범위 안 평균 손실 격차)는 그 조정 부담을 재는 척도로 읽을 수 있지만 직접 연결은 두 논문의 deep-dive 뒤 확인할 일입니다. |
| 82–85번 (Adam, AdamW, μP, Pre-LN, 이후 deep-dive 예정) | 이 논문의 §3.2.2(분리 weight decay)는 AdamW 논문의 처방을 규모 실험에서 재측정한 것이고, §3.2.4는 μP의 한 형태를 시험한 것이며 §3.4의 ε 서술은 Adam 논문의 ε과 편향 보정에 닿습니다. 85번 Pre-LN은 부록 C의 "마지막 layernorm 기울기가 입력 RMS로 줄어듦"과 같은 구조적 사실을 다룹니다. |
| `attention_sink_emerges/`, `gated_attention/`, `spike_sparse_sink/` | attention 출력의 "sink"와 massive activation을 다룹니다. 이 논문의 attention logit 성장(엔트로피 붕괴)과 현상은 다르지만(sink는 의도된 해, 이 논문은 발산) 둘 다 softmax 입력 크기가 열쇠입니다. 직접 비교하지 않았습니다. |
| `vit_registers/` | ViT-22B의 qk-layernorm 맥락과 같은 계열(대형 ViT 불안정)이지만 다른 주제입니다. |


## 3. 이후 문헌과의 관계 (모두 초록 수준 또는 기억, 읽지 않음)

| 이후 논문 | 이 논문의 주장과의 관계 | 수준 |
|---|---|---|
| Weight Decay may matter more than muP for Learning Rate Transfer in Practice (2510.19093) | 실제 학습에서 학습률 전이를 안정시키는 것은 μP보다 weight decay라는 주장. 이 논문의 C5(독립 weight decay가 민감도를 낮춤)와 C7(μP simple은 민감도를 낮추지 못함)과 같은 방향 | [초록] |
| On the Nonlinearity of Learning Rate Scaling for LLM Training (2606.29158) | 최적 학습률이 로그 선형 법칙에서 벗어난다고 보고. 이 논문 그림 1은 최적 LR(격자 최소)이 크기에 따라 1e-2(2.4M)에서 3e-3(1.9e7~3e8)을 거쳐 1e-3(1.2B)로 내려가는 모습을 보임(`03` §1) | [초록] |
| Scaling Exponents Across Parameterizations and Optimizers (2407.05872) | 매개변수화와 옵티마이저별 LR 스케일링을 대규모로 측정. C7과 같은 질문 | [초록] |
| Fantastic Pretraining Optimizers (2509.02046), 80번 | 옵티마이저 비교의 조정 공정성 | [초록] |
| QK-norm과 z-loss를 기본 구성으로 쓰는 이후 LLM 구성들, Muon 계열의 QK-clip | 이 논문의 처방이 대형 학습의 표준 구성이 되었다는 점은 [기억]이며 이 분석에서 개별 논문을 열지 않았습니다. 인용 전에 직접 확인해야 합니다. | [기억] |

## 4. 계보에서의 위치

Adam(2015) → AdamW(2019) → μP(2021–22) → ViT-22B의 qk-layernorm(2023) → **이 논문(2023, ICLR 2024 구두): 불안정을 작은 규모에서 재현하는 방법론과 LR 민감도 지표** → 이후의 LR 전이·옵티마이저 비교 논쟁. 이 저장소의 분류 축으로는 2축(학습 방법: 최적화·정규화·학습 동역학)과 3축(스케일링)에 걸칩니다.

## 5. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2309.14322 v2, 2023-10-16, Google DeepMind. 라이선스 arXiv 비독점 배포(`README`) |
| 공식 코드 | `google-deepmind/nanodo` (NanoDO: 논문 학습 인프라의 공개 판). Apache-2.0, 별 311개, 마지막 push 2024-07-15, 이 분석 커밋 `10aefde`(2024-06-04) |
| 코드의 범위 | 최소한의 JAX 디코더 전용 Transformer, optax AdamW, 분리 weight decay 옵션, 층별 LR 배율. **논문의 qk-layernorm, z-loss, RoPE, 논문 실험 설정은 없음**(`04`) |
| 프로젝트 사이트 | 확인하지 않음(검색 0회) |
| OpenReview | `https://openreview.net/forum?id=d8w0pmvXbZ` (ICLR 2024 공식 목록의 `paper_url`) |
