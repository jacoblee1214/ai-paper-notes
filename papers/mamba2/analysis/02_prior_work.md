# 02. 계보와 이웃 (Mamba-2 / SSD, arXiv:2405.21060)

이후 문헌은 arXiv API로 받은 **초록까지만** 읽었다(본문 미확인은 표에 명시). 공식 코드는 정적으로만 읽었다(`04` D).

## 1. 계보

```
선형 attention (Katharopoulos 2020, "Transformers are RNNs")   커널 attention + 인과 마스크 = cumsum 재귀
   │                                    ↘ RetNet(2023, 고정 감쇠 γ), TransNormer, GateLoop(2023, 입력 의존 감쇠), GLA(2312.06635)
S4 (LTI, DPLR) → S4D/S5 (대각) → H3 → Mamba (2312.00752, 선택적 SSM, 대각 A, P = 1)   ← mamba/
                                         ↓
                               Mamba-2 / SSD (2405.21060): A = a_t I (스칼라×단위), P = 64–128, N 16 → 64–128, 행렬곱 알고리즘
                                         ↓ (이후)
   DeltaNet(2406.06484) → Gated DeltaNet(2412.06464, "Improving Mamba2 with Delta Rule")   → Qwen3-Next, Kimi Linear(KDA)
   하이브리드: NVIDIA 8B 연구(2406.07887) → Nemotron-H(2504.03624) → Nemotron 3.5(이웃 저장소), Falcon-H1(2507.22448)
   Mamba-3(2603.15569, ICLR 2026): 이산화·복소 상태·MIMO로 SSD 층을 다시 설계
```

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문이 한 일 |
|---|---|---|
| 인과 선형 attention의 cumsum 재귀 | Katharopoulos 외 2020 | 텐서 수축으로 **증명**(Prop 4.1, 식 15)하고 마스크 L을 구조 행렬로 일반화(SMA, Def 4.2) |
| 입력 의존 스칼라 감쇠 + 쌍대 2차 형태 | GateLoop(Katsch 2023, 동시기), GLA(Yang 외 2024) | §10.4가 GateLoop을 "같은 2차 형태(surrogate attention)"로 인정. 새로움은 **SSM(선택적 SSM) 쪽에서 같은 지점에 도달**했고 청크 알고리즘을 행렬 분해로 유도한 점 |
| 반분리 행렬 | 고전 수치선형대수(Pernet 외 2023, Prop 3.6) | SSM과의 동치(Thm 3.5)를 딥러닝에 가져옴 |
| 청크 병렬(블록 분해) | FlashLinearAttention(GLA), RetNet의 chunkwise 모드 | SSD 알고리즘(§6)은 대각 블록 2차 + 저랭크 상태 전달. §10.4가 RetNet·GLA의 청크 모드를 SSD의 특수한 경우로 위치시킴 |
| 선택적 SSM(Δ, B, C 입력 의존) | Mamba(`../mamba/`) | A를 대각에서 스칼라×단위로 제한, P를 1에서 64–128로 키움 |
| 머리 구조(MHA/MQA/MVA/GQA) | Vaswani 2017, Shazeer 2019, Ainslie 외 2023 | SSM의 B, C, X에 대응시켜 이름 붙임(식 17–20). **Mamba-1 = MIS(MVA)** (Prop 7.2) |
| 병렬 투영과 텐서 병렬 | Megatron(Shoeybi 외 2019) | 블록 처음에서 (A, X, B, C)를 한 투영으로 |
| 추가 정규화 | NormFormer(Shleifer 외 2021), TransNormerLLM, RetNet | 게이트 뒤·출력 투영 앞에 GroupNorm/RMSNorm |
| 하이브리드(10% attention) | Jamba(2403.19887), Griffin, H3 | §9.2.3의 절제로 6/64층이 좋다고 보고 |

## 3. 이후 논문이 이 논문의 무엇을 바꿨나 (`04`에서 판정)

| 논문 | 바꾼 것 | 근거 수준 |
|---|---|---|
| Gated DeltaNet (2412.06464, ICLR 2025) | SSD의 스칼라 감쇠 a_t(게이팅)에 **델타 규칙**(정밀한 메모리 수정)을 결합. "Mamba2를 능가"하며 하이브리드(+슬라이딩 윈도 attention 또는 Mamba2)도 제시 | 초록 |
| Kimi Linear (2510.26692) | Gated DeltaNet에 채널 단위 게이트(KDA)를 더하고 MLA와 층 단위 하이브리드. KV 캐시 최대 75% 감소, 1M 문맥에서 디코딩 6배 | 초록 |
| Nemotron-H (2504.03624) | 8B·56B/47B에서 Mamba-2 층이 다수이고 attention 소수인 하이브리드. 같은 정확도에서 최대 3배 빠른 추론(초록) | 초록 |
| Falcon-H1 (2507.22448) | attention과 SSM을 **같은 블록에서 병렬로** 결합하는 하이브리드(층 순차 하이브리드와 다른 설계) | 초록 |
| Mamba-3 (2603.15569, ICLR 2026) | "SSM 이산화에서 나온 더 표현력 있는 재귀", 복소 상태 갱신, MIMO. Mamba-2와 같은 ppl을 **상태 절반**으로(초록). 공식 `mamba3.py`에는 `trap` 투영이 있다(정적, 이 논문 D1의 Euler 이산화를 고친 것으로 보이나 본문 미확인) | 초록, 코드 정적 |
| Test-time regression (2501.12352) | 선형 attention, SSM, fast weight, softmax attention을 "회귀"로 통합. SSD와 같은 부류의 통일 이론 | 초록 |
| Gather-and-Aggregate (2504.18574) | SSM의 검색 격차가 소수 헤드에 몰려 있고 하이브리드는 Aggregate 헤드를 attention에 맡긴다 | 초록 |
| Hybrid Architectures (2510.04800) | 층 순차(inter-layer) 대 층 내 병렬(intra-layer) 하이브리드의 체계적 비교 | 초록 |
| Hidden Attention of Mamba (2403.01590) | 선택적 SSM을 "숨은 attention 행렬"로 보는 세 번째 관점. SSD의 M = L ∘ (C B^T)와 같은 방향 | 초록 |

## 4. 이웃 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../mamba/` (77번) | 직전 논문. Mamba-1의 `discretize`, `scan_sequential`, `selective_matrix`를 **이 폴더의 `minimal_impl.py`로 복사**해(출처 주석) SSD가 Mamba-1 대각 A의 특수한 경우임을 1e-12로 대조했다(`03` §2). 77번이 찾은 "B̄를 ZOH가 아니라 Δ·B(Euler)로 계산"은 Mamba-2 코드에도 있다(`04` D1) |
| `../gated_attention/` | Qwen3-Next는 4층에 1층만 softmax attention이고 나머지는 Gated DeltaNet(그쪽 `02`가 config로 확인). Gated DeltaNet은 SSD의 a_t 게이트 위에 델타 규칙을 얹은 것이라 이 논문이 그 층의 직접 선조다. 그쪽의 attention 출력 gate와 여기의 a_t 게이트는 이름만 같고 다른 곳(출력 vs 상태 감쇠)이다 |
| `../flashattention/` | SSD의 청크 알고리즘은 FlashAttention의 타일링과 같은 "블록 안은 2차, 블록 사이는 상태" 구조다. FA의 online softmax가 블록 사이 통계를 넘기는 것을 SSD는 상태 h로 넘긴다. 논문이 FA-2와 비교한 교차점(2K)은 FLOPs가 아니라 커널 효율의 문제다(`03` §4: FLOPs 교차는 약 130–340 토큰) |


## 5. 자료 표

| 자료 | 라이선스 | 비고 |
|---|---|---|
| 논문 arXiv:2405.21060 v1 | CC BY 4.0 (arXiv abs 확인, 2026-12-03) | v1만 있음. ICML 2024 PMLR v235 10041–10071 |
| `state-spaces/mamba` | Apache-2.0 (GitHub API) | 별 19,033, 마지막 push 2026-11-08. 분석한 HEAD `e9594ce1c732d97440f0332fdc43170a2294dbfa`(2026-07-22). 논문(2024-05) 시점이 아니라 Mamba-3까지 포함한 구조 |
| `repo/mamba_ssm/modules/ssd_minimal.py` | 같음 | 논문 Listing 1과 같다고 파일이 밝힘. `segsum`은 안정한 형태(`04` D3) |
| HF `state-spaces/mamba2-{130m,370m,780m,1.3b,2.7b}`, `mamba2attn-2.7b` | (모델 카드 미확인) | **config.json만** 받음(가중치 아님). 층 수·차원·hybrid attention 층 위치·헤드 수 확인에 사용 |
