# 02. 계보, 구성 요소의 출처, 이후 논문이 바꾼 것, 자료

이후 문헌과 자료 표의 수치는 2026-12-27에 확인했습니다. 이후 문헌은 arXiv API로 받은 **초록까지만** 읽었습니다(웹 검색은 쓰지 않았습니다). 아래 폴더 이름은 이 저장소에 `ls`로 있는지 확인한 것만 적었습니다.

## 1. 계보

```
Widrow-Hoff 델타 규칙(1960) ─ 빠른 가중치 프로그래머(Schlag 2021, 선형 Transformer = FWP)
        │
선형 attention(Katharopoulos 2020) ─ 감쇠 추가: RetNet(고정 γ), GLA(채널별), Mamba2(스칼라 α_t, 2024)
        │                                          │
DeltaNet(Yang 2024, NeurIPS: WY 표현, 시퀀스 병렬화)     │
        └───────────────┬─────────────────────────┘
        Gated DeltaNet(이 논문, ICLR 2025): S_t = S_{t-1} α_t (I − β_t k kᵀ) + β_t v kᵀ
                       │
   ┌───────────────────┼─────────────────────────────────────────┐
   │                   │                                         │
 채널별 α로:        β 범위를 [0, 2]로 / 토큰당 여러 번:         지우기와 쓰기 분리:
 KDA·Kimi Linear    Grazzi 외(음의 고유값, ICLR 2025),         RWKV-7(제거 키 ≠ 대체 키),
 (2510.26692)       DeltaProduct(2502.10297)                    Gated DeltaNet-2(196, 2605.22791)
                       │
   채택: Qwen3-Next, Qwen3.5, Olmo-Hybrid(HF transformers에 모델 파일이 있음, §3)
   이론: 201 hybrid_expressiveness(`../hybrid_expressiveness/`, 2602.01763, 선형 attention 층을 아무리 쌓아도 full attention을 대신 못 함)
```

이 논문의 자리는 **"Mamba2의 스칼라 감쇠와 DeltaNet의 델타 규칙을 곱 꼴로 합치고 WY 청크 알고리즘에 얹은 것"**입니다. 델타 규칙, WY 표현, 스칼라 감쇠는 모두 앞선 연구의 것이고(§2) 이 논문의 기여는 합성(식 10), 감쇠를 얹은 청크 유도(3.3절, 부록 A), 상보성을 보이는 S-NIAH 사례 연구, H1·H2 하이브리드 구성입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 델타 규칙(읽고 빼고 쓰기) | Widrow-Hoff(1960), Schlag 외(2021) | 그대로 상속, 2.2절 |
| WY 표현, UT 변환으로 병렬화 | Bischof-Van Loan(1985), Joffrain 외(2006), Yang 외(2024b) | 감쇠 γ를 곱한 확장 WY(3.3절, 부록 A) |
| 스칼라 데이터 의존 감쇠 | Mamba2(Dao-Gu 2024), 같은 구조의 Gated RFA, xLSTM, Gated RetNet | α_t를 델타 규칙에 곱(식 10), 각주 4: Mamba2 매개변수화 |
| 청크 병렬 | Hua 외(2022), Sun 외(2023, RetNet), Yang 외(2024a, GLA) | 식 (1)의 ←, → 표기를 따라 확장 |
| 온라인 학습 해석 | Liu 외(2024, Longhorn), Sun 외(TTT) | 표 1: 각 모델을 온라인 목적의 최소해로 표 |
| L2 정규화 q, k | Yang 외(2024b, DeltaNet) | 안정성 목적(3.4절). 표 S.1에서 L1·ReLU 등보다 좋음 |
| 출력 정규화와 게이트 | Sun 외(2023a, RetNet) | 블록(3.4절) |
| 하이브리드(선형 + SWA) | Griffin, Samba | H1, H2(3.4절, 표 S.2) |
| 새로움 | 곱 꼴 갱신 α(I − βkkᵀ) + βvkᵀ와 그 청크 알고리즘, 상보성 사례 연구 | 식 (10), 3.3절, 3.2절 |

## 3. 이후 논문이 바꾼 것

### 3.1 직접 계승·확장 (arXiv API 초록 기준)

| 논문 | 바꾼 것 | 이 논문의 주장과의 관계 |
|---|---|---|
| **KDA / Kimi Linear**(2510.26692, 기술 보고서) | Gated DeltaNet에 **채널 단위 게이트**를 더한 Kimi Delta Attention. 특수한 DPLR 변형의 청크 알고리즘. KDA와 MLA의 층 하이브리드(활성 3B, 총 48B)가 전체 MLA를 같은 학습 조건에서 앞선다고 보고, KV 캐시 최대 75% 감소, 1M 문맥에서 디코딩 최대 6배 | 스칼라 α의 한계(채널마다 잊는 속도가 다를 수 없음)를 푼 후속. 이 논문의 "α 스칼라 + β 스칼라"가 출발점 |
| **Gated DeltaNet-2**(196 `gated_deltanet2/`, 2605.22791) | 키 쪽 **erase 게이트 b와 값 쪽 write 게이트 w**를 채널별로 분리. 게이트를 묶으면 KDA, 스칼라 감쇠까지 묶으면 이 논문의 Gated DeltaNet으로 환원(196의 `03` §3, 1.3e-15) | β 하나가 지우기와 쓰기를 같이 정한다는 점을 푼 후속. 196은 한 걸음 전이의 특이값이 1을 넘을 수 있고 코드가 이를 막는다고 보고(`03` §4), 이 논문은 β ∈ [0, 1], ‖k‖ = 1에서 ‖A‖ ≤ α이므로 해당 없음(`03` §4) |
| **RWKV-7**(2503.14456, 초록) | 델타 규칙의 일반화: 벡터 값 게이트, in-context 학습률, **완화된 값 대체 규칙**. 이 논문이 5절에서 동시 연구로 언급(S_t = S_{t−1}(diag(d) − a bᵀ) + v kᵀ, 더 완화된 대각 + 저랭크 전이라고 서술). 상태 추적, 모든 정규 언어 인식 | 같은 시기에 독립으로 나온 일반화. 식 (10)의 전이 α(I − βkkᵀ)는 이 DPLR 꼴에서 d = α·1, a = αβk, b = k로 놓은 경우와 같다(우리 대수) |
| **Grazzi 외**(2411.12537, ICLR 2025) | 대각이 아닌 선형 RNN(DeltaNet 포함)도 고유값 범위가 양수로 제한되면 상태 추적(패리티 등)이 안 되고 **음의 고유값**을 허용하면 풀린다는 이론과 실험(초록 앞부분만 확인) | 이 논문 각주 2가 인용. `03` §4에서 고유값 α(1 − β)가 β > 1이면 음이 되고 ‖A‖ ≤ α는 유지됨을 확인 |
| **DeltaProduct**(2502.10297, NeurIPS 2025) | DeltaNet의 한 스텝을 온라인 경사 하강 한 스텝으로 해석하고 토큰당 n_h스텝, 곧 Householder 곱을 취해 대각 + 랭크 n_h 전이. 상태 추적과 길이 외삽 개선 | 이 논문 5절이 "적용할 수 있다"고만 한 방향을 실험함 |
| **201 hybrid_expressiveness**(`../hybrid_expressiveness/`, 2602.01763, 같은 묶음, 본문 분석 있음) | 선형 attention을 순환식으로 쓸 수 있는 모든 변형(Mamba, DeltaNet 포함)에 대해, 순차 함수 합성 과제를 (L+1)층 full attention은 풀지만 L−1층 full attention과 2^{3L²}개의 선형 attention 층을 섞은 하이브리드는 풀지 못한다는 분리(초록) | 이 논문의 "하이브리드 H1, H2가 더 좋다"에 대한 이론적 상한. 층 수가 아닌 full attention 층 수가 표현력을 정함 |
| **Titans**(2501.00663, 초록) | 장기 기억 모듈을 테스트 시점에 학습, attention과 결합 | 이 논문 3.1절과 5절이 test-time SGD에 weight decay를 넣는 동시 연구로 언급 |

### 3.2 채택(HF transformers `modeling_*.py` 정적 확인, 2026-12-27)

| 모델 | 확인한 것 | 이 논문과 다른 점 |
|---|---|---|
| **Qwen3-Next** (`qwen3_next/modeling_qwen3_next.py`) | `torch_chunk_gated_delta_rule`, `torch_recurrent_gated_delta_rule`, 주석에 "FLA와 맞춘 l2norm", 청크 크기 인자 | 기본 설정 `linear_key_head_dim = 128`, `linear_value_head_dim = 128`, 키 헤드 16 대 값 헤드 32(**grouped value attention**), `full_attention_interval = 4`, 곧 **3층 선형 : 1층 full attention**. SWA가 아님 |
| **Qwen3.5** (`qwen3_5/modeling_qwen3_5.py`) | 같은 청크 게이트 델타 함수 | 저장소 README도 채택을 알림(자기 보고) |
| **Olmo-Hybrid** (`olmo_hybrid/modeling_olmo_hybrid.py`) | 같은 청크 게이트 델타 함수 | 저장소 README가 알림(자기 보고) |
| **Kimi Linear** (`kimi_linear/modeling_kimi_linear.py`) | KDA 게이트(`dt_bias`, `A_log` 머리 단위, softplus)의 Mamba2식 매개변수화 | 채널 단위 감쇠로 확장 |

- 모델 파일의 존재는 공식 사양이나 성능의 근거가 아니고, 구조가 Gated DeltaNet 계열임을 보여 줍니다. 가중치와 학습 레시피는 읽지 않았습니다.
- **채택하며 바뀐 점:** (a) 값 헤드 차원이 키 헤드 차원과 같아짐(논문 기본 `expand_v = 1.5`의 헤드 구성 대신 128 대 128, 단 값 헤드 수가 2배), (b) 하이브리드는 SWA가 아니라 full attention과 3 : 1, (c) 청크 참조 구현이 **청크 안 Γ를 곱함**(이 논문 v3 3.3절 인쇄에는 빠져 있음, `01` I1).

### 3.3 이 저장소의 이웃 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `mamba2/` | 이 논문의 기준선이자 출발점. 스칼라×단위 전이일 때만 SSD 쌍대성이 정확하고 델타 규칙 전이는 SSD 꼴이 아님(`mamba2/analysis/04` C9). 이 논문은 그 한계를 별도 WY 청크 알고리즘으로 푼다 |
| `gated_deltanet2/` (196) | 직접 후속. 게이트를 묶으면 이 논문으로 환원. 표 2에서 Gated DeltaNet을 기준선으로 씀(재귀형 평균 +1.04, z 1.85) |
| `gated_attention/` | 다른 "게이트": 이 논문의 게이트는 상태를 곱셈으로 감쇠하는 α, 저 논문은 softmax attention 출력에 곱하는 게이트. 이름이 같아 혼동 주의 |
| `jamba/`, `nemotron_h/` | 하이브리드 층 비율 선택의 선례(Mamba 대 attention). 이 논문은 Gated DeltaNet + SWA, 후속 채택은 3 : 1 |
| `native_sparse_attention/` | 선형 attention 대신 희소 attention으로 긴 문맥을 푸는 다른 길 |
| `gqa/` | Qwen3-Next는 키 헤드 16개가 값 헤드 32개를 나눠 맡는 구조(GVA)라 GQA와 공유 방향이 다름(GQA는 한 K·V 헤드를 여러 Q 헤드가 공유) |
| `transformer/`, `flashattention/`, `streamingllm/` | 기준선(Transformer++, 길이 외삽)과 비교 문맥 |
| `induction_heads/` | S-NIAH류 연상 기억과 연결되는 기계적 해석 쪽 문헌 |

## 4. 자료 표 (2026-12-27 `gh api` 확인)

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| NVlabs/GatedDeltaNet(공식) | **NVIDIA Source Code License-NC**(GitHub API `NOASSERTION`, 비상업적 연구·평가 용도, 재배포 시 전문 동봉) | 715 | 2026-03-13 | HEAD `b53d6d3a161267432a79c1c04af69fa52bddc921`(2026-03-13, "Update README.md"), clone 560 KB, 가중치 미공개(README FAQ 3). `repo/`에 얕게 clone, 실행하지 않음 |
| fla-org/flash-linear-attention | MIT | 6,181 | 2026-12-27 | `fla/ops/gated_delta_rule`, `fla/layers/gated_deltanet.py` 등. 논문 각주 6과 공식 저장소 README가 가리키는 빠른 커널. 읽지 않음 |
| huggingface/transformers | Apache-2.0 | 170,375 | 2026-12-26 | `qwen3_next`, `qwen3_5`, `olmo_hybrid`, `kimi_linear` 모델 파일(청크·순환 참조 구현 읽음) |
| 논문 PDF | CC BY 4.0(arXiv abs) | | | v3 0.44 MB, 저장소에 둠 |

공식 코드의 라이선스(비상업)와 NVIDIA 저작권 고지 때문에 **공개 게시본에는 공식 코드를 넣지 않았고**, 이 저장소의 `minimal_impl.py`는 논문 식과 Fig. 1을 보고 직접 짠 것입니다.
