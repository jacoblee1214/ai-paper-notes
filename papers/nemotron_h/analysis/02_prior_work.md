# 02. 계보, 가까운 대안, 관련 분석, 자료

"읽은 범위"는 줄마다 적었습니다. 이후 문헌은 arXiv 초록까지만 읽었습니다(arXiv API, 2026-12-27). 웹 검색은 쓰지 않았습니다. 학회 확인은 학회 공식 목록 JSON을 curl로 받아 제목으로 찾았습니다(`README.md`).

## 1. 계보

```
Transformer(attention) ── GQA(KV head 공유)
S4/Mamba(선택적 SSM) ── Mamba-2(SSD, head 구조) ──┐
                                                 ├─ Mamba-2-Hybrid 8B (Waleffe 외 2024: Mamba-2 43%, attention 7%, MLP 50%, 최대 3.5조 토큰)
Samba, Jamba(Mamba + attention 교차, MoE) ───────┤
                                                 └─ Nemotron-H (2025.04): 8B/56B, 15조·20조 토큰, attention 약 8%, FP8, MiniPuzzle(56B → 47B)
Minitron(가지치기 + 증류) + Puzzle(NAS) ── MiniPuzzle ──┘
Nemotron-H ── Nemotron-Nano-9B-v2(2508.14444, 12B → 9B, Minitron) ── Nemotron 3·3.5 (MoE 하이브리드, 이 저장소 밖의 분석)
          └─ Cosmos-Reason1(2503.15558): 8B·56B VLM을 기반으로 로봇·physical AI 추론 모델
```

- **하이브리드 비율의 근거**는 Waleffe 외(arXiv:2406.07887)입니다. 이 논문의 §2.1이 "As suggested by prior work"로만 인용하고 비율(약 8%)을 절제로 확인하지 않습니다. Mamba-2-Hybrid는 43% Mamba-2, 7% attention, 50% MLP입니다(읽은 범위: 초록과 본문 §4.1·표 7, 2026-12-27). 같은 본문에 130M·24층 비율 절제(그림 4, 약 8% 최소)와 840M 확인이 있습니다.
- **FFN과 Mamba-2를 번갈아 쌓고 attention을 군데군데 끼우는 블록 배열**은 Jamba(`jamba/`, 다른 에이전트 작업 중)의 "attention 1 : Mamba 7" 계열과 같은 방향이지만 MoE는 없고 층을 Mamba-2 / attention / FFN 세 종류의 독립 블록으로 셉니다. 그래서 "52층"이나 "118층"은 Transformer의 "층"(attention + FFN)과 단위가 다릅니다.
- **첫 층이 Mamba-2라 이 구조는 `../hybrid_expressiveness/`(201)의 정의 2.3(첫 full 층 앞에 선형 층이 없는 하이브리드) 밖입니다.** 그 정리의 하한을 이 모델에 그대로 적용할 수 없습니다(`../hybrid_expressiveness/analysis/04_claim_verification.md` C6, 첫 attention 위치 7). 정의 밖 하이브리드의 확장은 그 논문에도 없습니다.
- **MiniPuzzle**은 Minitron의 단순한 중요도 추정과 Puzzle의 NAS를 합칩니다(§3). Minitron은 이 저장소의 `minitron/`이 분석했습니다(원 논문은 Nemotron-4 15B를 깊이·MLP 뉴런·head·임베딩 축으로 가지치기).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서 |
|---|---|---|
| Mamba-2 층 | Dao & Gu 2024(arXiv:2405.21060, 이 저장소 `mamba2/`) | 기본값 유지(head 차원 64, expand 2, conv 4), state 128·256, group 8 |
| attention 약 8%와 배치 | Waleffe 외 2024(arXiv:2406.07887) | 비율을 인용하고 규모를 올림 |
| GQA(KV 8 head) | Ainslie 외 2023(arXiv:2305.13245, `gqa/`) | 그대로 |
| 제곱 ReLU FFN | So 외 2022 | 그대로(게이트 없음) |
| 위치 임베딩 없음 | 논문은 출처를 적지 않음 | 하이브리드만 해당. Mamba-2가 순서를 담으므로 attention 층에는 위치 정보가 없음(공개 모델 코드에도 RoPE 호출 없음, `04`) |
| 단계식 데이터 혼합 | Feng 외 2024 | 4단계 |
| FP8 텐서 단위 동적 스케일, E4M3/E5M2 | Micikevicius 외 2022(FP8 형식), Transformer Engine | 앞 4·뒤 4층 BF16 |
| 웹 데이터와 합성 재작성 | Nemotron-CC(Su 외, arXiv:2412.02595), MIND(Akter 외) | 6.3조 토큰, 합성 1.9조 |
| 층 중요도(MSE), NAS | Puzzle(Bercovich 외, arXiv:2411.19146), Minitron(Sreenivas·Muralidharan 외, arXiv:2407.14679) | MiniPuzzle |
| VLM 구조 | NVLM-D(Dai 외 2024), InternViT, Eagle2 | 백본만 교체 |
| 후속 학습 | RPO(Sun 외 2025), GRPO(Shao 외 2024), 체크포인트 보간(Wortsman 외 2022) | §5 |

## 3. 가까운 대안과 이후 흐름 (arXiv 초록 수준)

| 논문 | 번호 | 요지(초록) | 이 논문과의 관계 |
|---|---|---|---|
| An Empirical Study of Mamba-based Language Models | 2406.07887 | 8B 규모 Mamba·Mamba-2·Transformer·Mamba-2-Hybrid(43/7/50)를 같은 데이터(최대 3.5조 토큰)로 비교 | 같은 연구진 계열의 직전 단계. 이 논문의 8% 비율의 근거 |
| Samba | 2406.07522 | Mamba와 sliding window attention을 층 단위로 교차, 3.8B, 3.2조 토큰 | attention을 전역이 아니라 창으로 제한하는 대안 |
| Jamba | 2403.19887 | Transformer-Mamba-MoE 하이브리드 | `jamba/` |
| Hymba | 2411.13676 | 한 층 안에서 attention head와 SSM head를 병렬로 둠, 메타 토큰, KV 공유 | 병렬 하이브리드. Nemotron-H는 직렬(층 교차) |
| Falcon-H1 | 2507.22448 | attention과 SSM을 병렬로 합친 하이브리드 0.5B–34B | 병렬 하이브리드 |
| Nemotron-Nano-9B-v2 | 2508.14444 | Nemotron-H 구조의 12B를 20조 토큰, FP8로 사전학습 후 Minitron으로 9B로 압축(A10G 22 GiB에서 128k) | 이 논문의 직계 후속(본문 확인). 압축 경로는 재사용. FP8은 Nemotron-H의 텐서 단위 스케일이 아니라 DeepSeek-V3 블록 스케일 레시피로 바뀌었고 BF16 대조는 없음(`04` §5) |
| Jet-Nemotron | 2508.15884 | 사전학습된 full-attention 모델에서 시작해 PostNAS로 attention 층 위치·선형 attention 블록을 탐색 | "attention을 몇 층, 어디에 둘 것인가"를 학습으로 정하는 대안. 이 논문은 고정 규칙(8%, 균등) |
| Cosmos-Reason1 | 2503.15558 | Nemotron-H 8B와 56B 백본의 VLM에서 시작한 physical AI 추론 모델 | 이 논문의 §4가 기반으로 말하는 하류 |
| Puzzle | 2411.19146 | 블록 단위 증류와 정수 계획법으로 추론 제약에 맞춘 NAS | MiniPuzzle의 한 부모 |

## 4. 이 저장소의 관련 분석 (README 인용 카드만 읽음)

- `mamba2/`: Mamba-2의 SSD와 "attention 약 10% 하이브리드가 순수 Mamba-2·Transformer++를 앞선다"(Table 2·3)를 검증했습니다. 그 카드는 Nemotron-H를 방향이 같은 후속으로 적었으나 수치를 대조한 것은 아닙니다. 이 논문의 비율 8%는 그 위에 얹힌 선택입니다.
- `mamba/`, `mamba_first_token/`: 선택적 SSM의 원전과 첫 토큰 쏠림 분석입니다. 이 논문은 Mamba-2 층이 "상수 계산, 상수 메모리"라는 점을 이용하고 그 상태가 길이 무관하다고 전제합니다(상태 크기 산술은 `03` §3).
- `minitron/`: MiniPuzzle의 선행입니다. 이 논문의 가지치기가 attention·Mamba 층은 통째로 빼고 FFN 폭만 줄이며 Mamba head·head 차원은 버리지 못한 것과 비교됩니다(`03` §6).
- `nemotron_cascade/`: 같은 NVIDIA의 후속 학습(Cascade RL) 분석입니다. 이 논문의 §5(SFT, RPO, GRPO)는 그 앞 단계의 서술 수준입니다.
- `gqa/`: KV head 8개를 쓰는 근거입니다. 이 논문의 KV 원소 수 산술은 GQA를 전제로 합니다(`03` §3).
- `jamba/`: 같은 하이브리드의 다른 설계(MoE, 비율 1:7)입니다. 다른 에이전트가 만드는 중이라 비교표는 완성 뒤 1축 종합에서 맞춥니다.
- `flextron/`, `star_elastic/`: 같은 NVIDIA의 중첩 모델·탄력 모델 계열입니다. star_elastic은 Nemotron Nano v3 30B(하이브리드 MoE)를 다룹니다.
- `slm_agentic_future/`: 그 논문이 Nemotron-H를 "2, 4.8, 9bn 모델이 30B와 대등"으로 인용한 것이 이 논문의 크기(8B, 47B/56B)와 맞지 않는다고 이미 지적했습니다. 이 논문의 초록과 대조해 그 판정(크기·배수가 인용 출처와 다름)이 옳음을 확인했습니다.
- `attention_sink_emerges/`, `massive_activations/`, `streamingllm/`: attention 층이 몇 개 안 남은 하이브리드에서 sink가 어디에 생기는지는 이 논문이 다루지 않았습니다.

## 5. 자료 (2026-12-27 확인)

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2504.03624 (v4) | CC BY 4.0 (abs 페이지) | PDF에 "© 2025 NVIDIA. All rights reserved." 고지가 있음 |
| 체크포인트 | huggingface.co/nvidia/Nemotron-H-8B-Base-8K, -47B-Base-8K, -56B-Base-8K | `license: other`, 이름 "nvidia-internal-scientific-research-and-development-model-license" | 마지막 수정 2025-08-21. 8B 16.2 GB, 47B 93.6 GB, 56B 112.6 GB(BF16). **받지 않음** |
| 모델 코드 | 같은 HF 저장소의 `modeling_nemotron_h.py`(78 KB), `configuration_nemotron_h.py`(12 KB), `config.json`(1.5 KB) | 위와 같음 | `trust_remote_code`용 NVIDIA 제공 파일. 정적으로만 읽음 |
| 학습 코드 | github.com/NVIDIA/Megatron-LM | SPDX NOASSERTION("Other"), 별 18,893, 마지막 push 2026-12-27 | 현재 head(30968f9)의 mamba 모듈은 `hybrid` 모듈로 옮겨져 논문 시점의 코드가 아님. 대조하지 않음 |
| FP8 | github.com/NVIDIA/TransformerEngine | Apache-2.0, 별 3,642 | 논문의 FP8 구현 기반(§2.4). 대조하지 않음 |
| Mamba 커널 | github.com/state-spaces/mamba | Apache-2.0, 별 19,069 | 공개 모델 코드가 의존하는 커널 |
| 데이터 | Nemotron-CC (Common Crawl 이용 약관) | | §2.2.1 |
| 사전학습 데이터 전체, 학습 로그, FP8 대 BF16 곡선의 수치, 추론 처리량 측정 스크립트 | 공개되지 않음 | | `04` D 항목 |
