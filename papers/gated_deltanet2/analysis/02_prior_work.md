# 02. 계보, 구성 요소의 출처, 자료

이후 문헌과 자료 표의 수치는 2026-12-27에 확인한 것입니다. 이후 문헌은 arXiv API로 받은 **초록까지만** 읽었습니다(웹 검색은 쓰지 않았습니다).

## 1. 계보

```
Widrow-Hoff 델타 규칙(1960) ─ 빠른 가중치 프로그래머(Schlag 2021, 선형 Transformer = FWP)
        │
선형 attention(Katharopoulos 2020, 식 1) → 감쇠 추가: GLA(2024), RetNet, Mamba-2(스칼라 α, 식 4)
        │                                              │
DeltaNet(Yang 2024, NeurIPS: WY 표현으로 시퀀스 병렬화, 식 5)   │
        └──────────────┬───────────────────────────────┘
                 Gated DeltaNet(ICLR 2025, 식 6: 스칼라 α와 β)  ← 200번(`../gated_deltanet/`)
                       │
        KDA / Kimi Linear(arXiv:2510.26692, 식 7: 채널별 α, 스칼라 β)
                       │
        Gated DeltaNet-2(이 논문, 식 10: 채널별 α, 채널별 b와 w로 erase·write 분리)
                       │
   (같은 시기) RWKV-7(제거 키와 대체 키 분리), FG²-GDN(+)(채널별 β, 키·값 따로)
   (곁가지)    DeltaProduct(토큰당 Householder 여러 개), Grazzi 외(음의 고유값, ICLR 2025)
   (SSM 쪽)    Mamba-3(ICLR 2026: 지수-사다리꼴 이산화, 복소 전이, MIMO)
```

이 논문의 자리는 **"델타 규칙의 편집 강도를 지우기와 쓰기로 쪼갠 일반화"**이고, 기여는 방법의 모양(식 10), 청크 병렬 알고리즘(식 18–25)과 게이트를 아는 역전파(식 26–28), 그리고 실험입니다. 델타 규칙 자체, WY 청크 알고리즘, 채널별 감쇠는 모두 앞선 연구의 것입니다(아래 §2).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 델타 규칙(읽고 빼고 쓰기) | Widrow-Hoff(1960), Schlag 외(2021) | 그대로 상속, 식 (5) |
| WY 표현·UT 변환으로 병렬화 | Bischof-Van Loan(1985), Joffrain 외(2006), Yang 외(2024) | 비대칭 erase 인수 ē, 정규화 k̄로 확장(식 19–22) |
| 스칼라 감쇠 + 델타 | Gated DeltaNet(Yang·Kautz·Hatamizadeh, ICLR 2025) | 특수 경우(식 6) |
| 채널별 감쇠 + 청크 알고리즘 | KDA / Kimi Linear(2025) | 감쇠 부분을 그대로 계승(식 7, 12) |
| 음의 고유값(β를 [0,2]로) | Grazzi 외(ICLR 2025) | erase에만 적용, 변형(§3.1, 부록 I) |
| 빠른 가중치 = 온라인 학습 | Irie 외, Sun 외(TTT), Liu 외(Longhorn) | 식 (13)–(15)로 새 갱신을 다시 유도 |
| 채널별 게이트로 기억 제어 | LSTM, GLA, RWKV-5/6, HGRN2, xLSTM | 누적(additive) 쓰기만 있는 계열과 구별(식 93, 부록 F) |
| 지우기와 쓰기 키 분리 | **RWKV-7**(제거 키 ≠ 대체 키), **FG²-GDN+**(채널별 β, 동시 연구) | 부록 G에서 식 수준으로 구별하고 세 시드로 비교 |
| 새로움 | 키 쪽 erase 게이트 b_t와 값 쪽 write 게이트 w_t를 **토큰마다 독립적으로 예측**하고, 쓰기는 원래 키 k_t 방향을 유지 | 식 (10), (96) |

논문 스스로 새로움을 "여러 게이트를 쓴다는 것이 아니라 두 게이트가 질의 가능한 행렬 기억의 서로 다른 축에서 델타 편집 안에서 작동한다는 것"으로 좁힙니다(부록 F). 가장 가까운 선행은 RWKV-7과 FG²-GDN+이고, 이들과의 차이는 부록 G(식 95–97)에 있으며 비교는 세 시드입니다.

## 3. 이후 문헌 (초록 수준)

| 문헌 | 내용 | 이 논문과의 관계 |
|---|---|---|
| **KDA+** (arXiv:2611.34051, 2026-11-25) | GDN-2가 장문 학습에서 실패하는 것을 "읽기 방향과 수정 방향의 비대칭이 만드는 비정규 erase 연산자의 방향 이득이 토큰을 따라 누적되어 쓰지 않아도 상태가 기하급수로 커지는 것"으로 추적. 대칭 델타를 쓰는 KDA+(독립 erase·write 게이트 + 비팽창 전파)로 상태 성장 O(√T) 상한 | **이 폴더 `03` §4의 팽창 분석과 같은 현상**을 학습 실패의 원인으로 지목. 1.6B에서 128K RULER 평균이 GDN-2보다 좋다고 주장(초록 수준) |
| **Flash-GDN2 Part 1** (arXiv:2612.14177, 2026-12-09) | GDN-2가 "비정규 과도 증폭(학습 발산의 원인)"을 겪는다고 서술하고, beta_guard를 "스칼라 사영이라 erase 선택성을 납작하게 한다"고 평가. 최근접점 타원체 사영(kkt_frob)과 BF16 인증(‖M_t‖₂ ≤ 1 + τ)을 제안, 공개된 1.45B GDN-2 체크포인트(95.1B 토큰)에서 64K/128K ΔPPL(재학습 없이)을 beta_guard 대비 1.9–3.4배 줄이면서 erase 대비(contrast)의 91.3%를 유지 | 공식 코드의 beta_guard가 대비를 줄이는 방식이라는 `03` §4, `04` D1의 해석과 일치. 체크포인트의 총 파라미터가 1.45B라는 점은 `03` §5의 계산(1.450B)과 같음. 이 체크포인트가 누구의 것인지는 초록으로는 모름 |
| **The Query Knows What to Forget** (arXiv:2608.13668, 2026-08-13) | GDN-2도 erase 벡터를 현재 키에서 만들므로 읽기 간섭(질의로 측정)을 못 지운다며, 질의에서 만든 키 직교 erase 방향(QED)을 추가. 훈련 창 너머 모든 길이에서 검색이 좋아지고 S-NIAH-1의 쓸 수 있는 문맥이 약 2배 | GDN-2의 약점(키 직교 성분을 못 건드림)을 겨냥한 확장 |
| **cuDNN Linear Attention** (arXiv:2611.36424, 2026-11-26) | Mamba-2, GDN, GDP, KDA, GDN-2의 Blackwell 융합 커널(학습 순·역전파)을 cuDNN에 넣음 | GDN-2가 NVIDIA 스택에 채택됨(속도 측면). 오픈소스 커널이라 `04`의 정적 대조 대상이 될 수 있음 |

- 위 문헌을 본문까지 읽지 않았으므로 판정 근거로는 "방향이 같다"까지만 씁니다(`04` C14).
- 정확한 인용을 위해 위 arXiv 번호의 판(v)은 확인하지 않았습니다.

## 4. 이 저장소의 다른 분석과의 관계

README 인용 카드만 읽었습니다(없는 폴더는 쓰지 않았습니다).

- **`mamba2/`(SSD):** Mamba-2의 인용 카드는 "델타 규칙 전이는 SSD 꼴이 아니다"라고 적습니다. GDN-2의 전이 (I − k(b⊙k)ᵀ)D는 스칼라×단위 꼴이 아니므로 SSD의 1-반분리 마스크 형태로 쓸 수 없고, 그래서 WY 청크 알고리즘이 필요합니다(`03` §2). 이 논문의 Mamba-2 기준선은 α_t 감쇠만 있는 식 (4)입니다.
- **`gated_attention/`:** 이름이 비슷하지만 다릅니다. 그쪽은 softmax attention의 출력 뒤에 게이트를 붙여 sink를 줄이는 방법이고, 이 논문의 게이트는 선형 attention 상태의 편집 게이트입니다. 같은 "gating"이라는 말을 다른 뜻으로 쓴다는 점만 구조 비교표에서 주의합니다.
- **`jamba/`:** attention : Mamba = 1 : 7의 전역 attention 하이브리드(층 비율 계열). 이 논문의 1.3B 하이브리드는 [GDN-2, MLP, SWA, MLP] 반복(재귀 층 : 창 attention 층 = 1 : 1, 창 2K)이라 층 비율과 attention 종류가 다릅니다. 31.6B 실험만 전역 attention 층이 소수 섞인 Nemotron 3 Nano식입니다(부록 E.3).
- **195 `nemotron_h/`:** 같은 NVIDIA 하이브리드 계열입니다(이 분석을 쓰는 시점에 작성 중이라 읽지 않았습니다). 31.6B 실험의 구조(latent-MoE, 소수 전역 attention)와 논문 인용([38], [39])이 그쪽 계보입니다.
- **`../gated_deltanet/`(200 Gated Delta Networks), `../hybrid_expressiveness/`(201 Expressiveness Hierarchy):** 식 (6)의 원전과 표현력 한계가 이 논문의 대조점입니다. 표기는 다음과 같이 맞춥니다. 이 논문의 식 (6)은 200의 식 (10)이고, 상태는 이쪽이 S ∈ R^{d_k×d_v}(왼쪽 곱)이고 200은 R^{d_v×d_k}(오른쪽 곱)라 서로 전치입니다. 201의 정의 2.1(상태 d×d 고정, g 임의)에는 이 논문의 재귀 층이 듭니다(`../hybrid_expressiveness/analysis/04_claim_verification.md` C3, C10). `04`의 C1, C2에 그 연결을 적었습니다.

## 5. 자료 표

| 항목 | 값 | 확인일 |
|---|---|---|
| 논문 | arXiv:2605.22791 v2, 36쪽, CC BY-SA 4.0 (그림 1, 2는 출처를 적어 게시) | 2026-12-27 |
| 공식 코드 | `github.com/NVlabs/GatedDeltaNet-2`, 커밋 `de8476d`, 별 389, 마지막 push 2026-10-11, 크기 899 KB | 2026-12-27 |
| 코드 라이선스 | `LICENSE` = NVIDIA Source Code License-NC(비상업적 연구·평가 용도, 재배포 시 전문 동봉, NVIDIA와 계열사는 상업 이용 가능). GitHub API는 `NOASSERTION`. 소스 파일 머리말은 "All rights reserved … strictly prohibited"라 LICENSE와 표현이 다름 | 2026-12-27 |
| 코드 구성 | `lit_gpt/gdn2.py`(층, 17.6 KB), `gdn2_ops/chunk_gdn2.py`(청크 Triton 커널, 89.6 KB), `fused_recurrent_gdn2.py`(디코딩 커널, 23 KB), `model.py`, `config.py`(설정 2개), `pretrain.py`, `scripts/*.sh`(slurm 예시 1개), `paper/GDN2_paper.pdf`, `assets/gdn2_figure.png` | 2026-12-27 |
| 코드에 없는 것 | KDA·Mamba-3·Gated DeltaNet·Mamba-2·RWKV-7·FG²-GDN+ 구현, NIAH·검색 평가 코드, 31.6B 설정, 체크포인트(논문 체크리스트 13번도 "사전학습 모델은 공개하지 않음") | |
| 의존성 | torch 2.9.0, flash-attn 2.8.3, flash-linear-attention은 **git HEAD(고정 안 됨)**, lightning 2.1.2 | |
| 실행 여부 | 하지 않음(Triton·CUDA 필요, 설치 금지). 정적으로만 읽음 | |
