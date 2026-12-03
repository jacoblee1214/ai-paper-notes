# 02. 계보와 관련 분석 - Mamba (arXiv:2312.00752)

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 연속 SSM과 HiPPO 초기화 | Gu et al. 2020 (HiPPO), S4 (Gu, Goel, Ré 2022) | Mamba는 S4D-Real 초기화 A_n = -(n+1) (§3.6) |
| 대각 SSM | S4D (Gu, Gupta et al. 2022), DSS (Gupta et al.), S5 (Smith et al. 2023) | S5가 병렬 스캔으로 시간 가변 재귀를 이미 사용(§3.3.2에 인용, 부록 B가 가장 가까운 방법으로 꼽음) |
| ZOH 이산화와 RNN 게이트의 연결 | Tallec & Ollivier 2018, Gu et al. 2021 (Lemma 3.1) | Theorem 1은 이 Lemma의 일반화(ZOH, 입력 의존 게이트)라고 §3.5.1이 밝힘 |
| 입력에 따라 변하는 Δ | Gu et al. 2020, QRNN, SRU, 부록 A·B | 특수한 선택성은 있었으나 효율적 구현은 없었음(§3.3) |
| 병렬 스캔 | Blelloch 1990, Martin & Cundy 2018, Smith et al. 2023 | 부록 D |
| 커널 융합, 재계산, IO 인식 | FlashAttention (Dao et al. 2022) | Mamba의 스캔 구현은 같은 철학(`../flashattention/`) |
| 게이트 블록 | H3 (Dao, Fu, Saab et al. 2023), Gated Attention Unit (Hua et al. 2022), SwiGLU | Mamba 블록은 H3와 게이트 MLP의 결합(Fig. 3) |

## 2. 가까운 대안(논문이 비교한 것)

H3, Hyena(전역 합성곱), RetNet, RWKV, 선형 attention(§2), Transformer, Transformer++(RoPE, SwiGLU, RMSNorm 등). 합성곱 계열(LTI)과 재귀 계열이 같은 상태 확장 철학을 공유.

## 3. 이후 계보 (04에서 근거 확인)

- **Mamba-2 (arXiv:2405.21060, ICML 2024)**: SSM과 attention 변형이 반분리(semiseparable) 행렬의 분해로 이어진다는 SSD 이론. 핵심 층을 "Mamba의 선택적 SSM의 정제"로 새로 설계해 2-8배 빠르다고 보고(초록). Mamba-1의 대각 A가 채널·상태마다 달랐던 구조를 스칼라 곱 구조로 단순화하고 상태를 키워 행렬곱 위주로 바꾼 것으로 알려져 있으나, 이 폴더에서는 본문을 읽지 않았다(초록만). 상세 분석은 진행 순서 78번(`../mamba2/`)에 있다. 78번은 SSD 세 계산 방식의 일치와 이 폴더 스캔과의 일치(스칼라×단위 A, 1e-12)를 확인했고, Mamba-2 코드도 B̄를 Euler로 계산함을 확인했다.
- **Jamba (arXiv:2403.19887)**: Transformer 층과 Mamba 층을 번갈아 쌓고 MoE를 얹은 하이브리드.
- **NVIDIA 8B 비교 연구 (arXiv:2406.07887)**: 같은 데이터(최대 3.5T 토큰)에서 Mamba, Mamba-2, Transformer, 하이브리드(Mamba-2 43%, attention 7%, MLP 50%)를 직접 비교.
- 이 저장소의 공식 코드 현재 판(`repo/`)에는 `mamba_ssm/modules/mamba2.py`, `mamba3.py`가 있다(파일 존재만 확인하고 읽지 않았다). Mamba-3의 내용은 이 분석 범위 밖이다.
- 한계를 짚은 연구: 복사·연상 기억(Repeat After Me arXiv:2402.01032, Zoology arXiv:2312.04927), 상태 추적 표현력(The Illusion of State arXiv:2404.08819). 상세는 `04`.

## 4. 이 저장소·이웃 저장소와의 관계

| 폴더 | 관계 |
|---|---|
| `../flashattention/` | 같은 IO 인식 논리. 이 폴더 `03` §4는 같은 "HBM 원소 이동을 센다" 모형을 선택적 스캔에 적용해 융합 효과(약 2N배)를 보인다 |
| `../induction_heads/` | Mamba의 유도 헤드 과제(Table 2)가 가리키는 기제(Olsson et al.)의 분석. attention 계열은 두 층 K-composition으로 푼다 |
| 진행 순서 78번 Mamba-2 | 이 폴더의 `minimal_impl.py`(`selective_scan`, `discretize`, `selective_matrix`, `MambaBlock`, 산술 함수)를 재사용해 SSD(행렬 꼴 vs 재귀 vs 청크)로 확장하기 쉽게 모양을 맞춰 두었다 |

## 5. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| 논문 | arXiv 2312.00752, v2 2024-05-31, 라이선스 CC BY 4.0 | arXiv abs (2026-12-03) |
| 학회 | COLM 2024 | OpenReview 포럼 `tEYskw1VY2`(venueid `colmweb.org/COLM/2024/Conference`) |
| 공식 코드 | `state-spaces/mamba`, Apache-2.0 | GitHub API (2026-12-03): 별 약 19.0k, 마지막 push 2026-11-08 |
| clone 커밋 | `e9594ce1c732d97440f0332fdc43170a2294dbfa` (얕은 clone, 5.4 MB) | 2026-12-03 |
| 하류 체크포인트 | Hugging Face `state-spaces`: `mamba-130m`, `370m`, `790m`, `1.4b`, `2.8b` 등(README) | 가중치는 받지 않음 |
