# 02. 계보, 가까운 대안, 자료 (Jamba)

이후 문헌과 일부 선행 연구는 **arXiv 초록을 열어 확인한 수준**입니다(2026-12-27, arXiv abs 페이지). 본문을 읽은 것이 아니므로 증거 수준을 "초록 수준"으로 적습니다.

## 1. 계보

```
선형 attention·RNN → S4(2021) → H3(2022, 중간·두 번째 층을 attention으로) → Hyena → StripedHyena
                                   ↘ Mamba(2312.00752, 선택적 SSM) → Mamba-2(2405.21060, SSD)
Transformer + MoE(GShard, Switch, Mixtral 2401.04088)
        ↘ Jamba(2403.19887): Mamba-1 층 + attention 층(1:7) + MoE(격층) = 공개된 첫 대형 하이브리드
              ↘ Jamba-1.5(2408.12570), Samba(2406.07522), NVIDIA 8B 비교 연구(2406.07887), Nemotron-H(2504.03624)
```

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | Jamba의 사용 |
|---|---|---|
| Mamba 층 | Mamba(Gu & Dao, 2312.00752) | Mamba-1 형태(상태 16, 확장 2, 합성곱 4). Mamba-2가 아님(`03` §1의 층 파라미터 식이 HF 총수와 일치) |
| attention + GQA | GQA(2305.13245, 이 저장소 `gqa/`) | 32 head, 8 KV head. RoPE 없음 |
| MoE | Switch·GShard 계열, Mixtral(2401.04088) | 16 전문가, top-2, 홀수 층 |
| SwiGLU, RMSNorm | PaLM·Llama 계열 | 일반적 선택 |
| 위치 정보 없음 | NoPE 연구(논문 각주 7, [20]) | Mamba가 위치를 준다는 가설(§6.5, 검증 없음) |
| 하이브리드 | H3(2212.14052), Mamba 논문 §E.2.2(Mamba-MHA "slightly better") | 1:7로 확장 |

## 3. 가까운 대안과 이후 문헌 (초록 수준)

| 문헌 | arXiv | 관련 서술(초록) | Jamba와의 관계 |
|---|---|---|---|
| Jamba-1.5 | 2408.12570 | 같은 구조로 Mini(활성 12B), Large(활성 94B)를 지시 조정해 공개, 유효 문맥 256K, 새 양자화 ExpertsInt8 | Jamba를 규모와 후처리로 확장. HF Mini의 총 파라미터가 v0.1과 같은 51,570,323,328(HF 메타데이터) |
| An Empirical Study of Mamba-based Language Models | 2406.07887 | 8B에서 같은 데이터로 Mamba, Mamba-2, Transformer, 43% Mamba-2 + 7% attention + 50% MLP 하이브리드를 비교. 순수 SSM은 여러 과제에서 같거나 낫지만 하이브리드가 모두 앞선다는 요지 | Jamba가 못 한 **같은 데이터 8B 통제 비교**. 층 비율 7%는 Jamba의 12.5%(4/32)와 같은 부근 |
| Transformers are SSMs (Mamba-2) | 2405.21060 | SSD. 하이브리드 절제는 본문 §9.2에 있음(이 저장소 `mamba2/02`는 "10% attention, 6/64층이 좋다"로 정리) | 1:7 근처의 독립된 절제 증거 |
| Samba | 2406.07522 | Mamba와 슬라이딩 윈도 attention을 층 단위로 섞음, 3.8B·3.2T 토큰, 4K 학습 후 256K 외삽 | attention 대신 윈도 attention을 쓰는 대안(KV 캐시가 상수) |
| Repeat After Me | 2402.01032 | 고정 크기 상태 모델은 문맥 복사·검색에서 Transformer보다 근본적으로 약하다는 이론과 실험 | §6.2의 "순수 Mamba는 ICL이 약하다"를 이론으로 받쳐 주는 쪽 |
| Zoology | 2312.04927 | 효율 모델의 연상 기억(recall) 격차를 측정하고 개선 | 같은 쟁점 |
| Nemotron-H | 2504.03624 | 대부분의 self-attention 층을 Mamba로 바꾼 8B·56B/47B 하이브리드, 최대 3배 빠른 추론 | 층 비율을 더 Mamba 쪽(약 92%)으로 민 후속(분석은 진행 순서 195) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `mamba/` | Jamba의 Mamba 층은 그 논문의 S6. `03`의 층 파라미터(`3ED²` 꼴, 94–95%가 두 투영)와 같은 계열의 산술. `mamba/04` C6이 하이브리드를 초록 수준(2406.07887)으로 인용하는 곳을 이 분석이 "Jamba 절제는 단일 실행"이라는 단서로 보강 |
| `mamba2/` | 하이브리드(10% attention)로 Jamba를 인용. SSD 이론. 상태 크기 산술(Mamba-1 상태 대비 Mamba-2 6.6배)이 `03` §2의 Mamba 상태 8.3 MiB와 이어짐 |
| `mamba_first_token/` | 깊은 Mamba에서 첫 토큰이 뒤 토큰을 끌어당기는 이론. Jamba의 attention 4층 앞의 Mamba 층이 위치·첫 토큰 정보를 주는지(§6.5의 가설)와 관련이 있으나 직접 검증은 없음 |
| `gqa/` | Jamba의 8 KV head GQA. KV 캐시가 "H/G배 작다"는 그쪽 산술을 `03` §2가 그대로 씀(Llama-2 7B는 MHA, 70B는 GQA) |
| `minitron/`, `nemotron_cascade/` | Nemotron 계열. 하이브리드와의 직접 비교는 195(Nemotron-H)에서 다룸 |
| `attention_sink_emerges/`, `massive_activations/` | Jamba §6.4의 "Mamba 내부 큰 활성이 손실 급등을 일으켰다"가 같은 현상 계열일 가능성(추측, 검증 없음) |

## 5. 자료 표

| 자료 | 라이선스 | 규모·시점 | 비고 |
|---|---|---|---|
| 논문 arXiv:2403.19887 | **CC BY-SA 4.0**(abs 페이지 확인, 2026-12-27) | v2 2024-07-03 | 그림 1–3(도식·차트)은 출처와 CC BY-SA 4.0을 적어 게시(README, 2026-12-27 저장소 규칙) |
| HF 모델 `ai21labs/Jamba-v0.1` | Apache-2.0(HF 태그, 논문 §1) | 좋아요 1,196, 다운로드 4,043(월, HF 표시), 최종 수정 2024-09-11, 가중치 21개 파일 | 사전학습 기반 모델. 가중치는 받지 않음 |
| HF 모델 `ai21labs/AI21-Jamba-Mini-1.5` | 기타(Jamba Open Model License로 표시, HF 태그 `license:other`) | | 메타데이터만 확인 |
| 공식 학습 코드 | 없음 | | 논문 §4: 사내 프레임워크. AI21Labs GitHub 조직(첫 30개 저장소)에 Jamba 학습 코드 없음 |
| HF `transformers` Jamba 구현 | Apache-2.0, 저작권 "AI21 Labs Ltd. and the HuggingFace Inc. team" | 저장소 별 170,374, 최종 푸시 2026-12-26, `modeling_jamba.py` 50 KB, 최종 커밋 6984922(2026-12-11) | 공식 구현이 아니라 공개 구현(AI21 공동 저작). `04`가 정적으로 읽음 |

## 6. 이 저장소에 MoE 원전 폴더가 없음

Switch Transformer, GShard, Mixtral(2401.04088) 폴더가 없습니다. Mixtral은 이 분석이 비교 기준(표 1, 그림 2, 3)으로만 다루고 설정값(HF `config.json`)으로 파라미터와 KV 캐시를 셌습니다.
