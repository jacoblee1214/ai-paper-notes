# 02. 계보와 관련 연구

arXiv 번호는 이 논문의 참고문헌과 `NVlabs/Minitron` README에서 옮겼습니다. 제목까지 arXiv API로 대조한 것은 이 논문(2407.14679)뿐이고(API 429 제한 때문에 나머지는 미대조), 이웃 논문은 번호만 적습니다. 웹 검색은 쓰지 않았고 저장소 정보는 `gh api`, HF 메타데이터는 공개 API로 확인했습니다(2026-11-29).

## 1. 한 줄 위치

효율 축(6축)에서 **"학습을 마친 큰 모델에서 작은 모델 가족을 싸게 얻는" 구조적 압축**의 기준 방법입니다. 양자화 두 편(`gptq/`, `awq/`)이 가중치 정밀도를 줄이는 것과 달리, 이 논문은 모델 구조(층·폭·head·MLP)를 줄이고 증류로 되살립니다.

## 2. 계보

```
[구조적 가지치기]  LLM-Pruner [33] (기울기/Taylor, 학습된 마스크)   SliceGPT [4] (행·열 제거)
                  Sheared LLaMA [53] (학습된 마스크 + Lagrangian)   Everybody Prune Now [11] (순전파만, arXiv:2402.05406)
[깊이 가지치기]    ShortGPT [34] (Block Importance)  LaCo [55] (Layer Collapse)  Shortened LLaMA [26] (PPL)
                  The Unreasonable Ineffectiveness of the Deeper Layers [14]
[증류]            Hinton 2015 [20]  MiniLLM [15] (역 KL)  GKD [2] (on-policy)  Lu 외 [31] (중간 상태 손실)
                          ↓
              **Minitron (2407.14679, NeurIPS 2024)**: 활성 기반 중요도 + 폭/깊이 동시 + 증류 재학습
                          ↓
  LLM Pruning and Distillation in Practice: The Minitron Approach (2408.11796): Llama-3.1 8B → 4B, Mistral-NeMo 12B → 8B
  Puzzle (2411.19146): 층별 이질적 구조를 정수 계획으로 탐색 (이 논문의 균질 구조와 대비)
  Minitron-SSM (2504.11409, NeurIPS 2025): Mamba2 층 압축 → Nemotron Nano 2 (2508.14444)
  Nemotron Elastic (2511.16664) → Star Elastic (2605.07182)
  Model-Optimizer `mcore_minitron` (구현), AutoCompress (2611.08290, Minitron보다 평균 0.57–6.57%p 높다고 주장; 이 저장소 reading_list 665행)
```

이 논문이 스스로 주장하는 새로움(§5): (1) 폭과 깊이를 동시에 다루고, (2) LLM 규모에서 순전파만 쓰며, (3) 가지치기 뒤 재학습에 **증류**를 처음 썼다는 것. (3)은 "우리가 아는 한"이라는 단서가 붙습니다.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| 깊이 중요도 BI | ShortGPT [34] | 식 그대로, 여러 층 확장은 Gromov [14] |
| 깊이 중요도 PPL | Shortened LLaMA [26] | 층 하나 제거 후 PPL |
| head 잔차 합치기 | Layer Collapse [55] | MHA 판으로 확장 (논문 주장) |
| 활성 기반 폭 중요도 | Everybody Prune Now [11]의 순전파 아이디어, Taylor [33] 대비 | 집계 함수 비교(표 13)가 기여 |
| 중간 상태 증류 | Lu 외 [31] | 표 17, 최종 모델은 미사용 |
| 학습 프레임워크 | Megatron-LM [47] | 구현 |
| 교사 | Nemotron-4 15B [43] | 가지치기 대상이자 교사 |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `gptq/`, `awq/` (같은 6축) | 가중치 정밀도 압축과 구조 압축은 **직교**합니다. Minitron으로 8B를 만든 뒤 GPTQ·AWQ로 4비트를 얹는 조합이 자연스럽지만 이 논문은 그 조합을 보고하지 않습니다. 세 방법 모두 소규모 보정 데이터(Minitron은 1024개 샘플, 표 아래 §2.2)로 중요도나 보정을 잡습니다. Minitron은 이 보정 데이터와 held-out의 차이를 따로 보지 않았습니다(`gptq/`는 그 차이를 24–44%로 잰 바 있음, 그 README 참조). 인용 카드의 단서 항목(표본 수·시드 보고 여부)은 같은 틀로 썼습니다. |
| `cpu_arc/`, `edgewise/` (같은 LFI 묶음) | 작은 모델을 쓰는 쪽입니다. EdgeWise의 로컬 SLM(Qwen3.5-9B)과 CPU-ARC의 작은 모델은 "어떻게 작은 백본을 얻는가"를 다루지 않습니다. Minitron은 그 상류 질문(작은 백본 자체를 어떻게 만드나)에 답합니다. 비용 회계의 범위를 좁게 잡는 점(Minitron은 교사 순전파·탐색 재학습 제외, EdgeWise는 학습 비용 제외)이 닮았습니다(`edgewise/` 인용 카드의 비용 단서). |
| `../star_elastic/` | 후속입니다. Minitron은 크기마다 가지치기와 재학습을 따로 하고, Star Elastic은 한 번의 후학습에 여러 크기를 넣습니다. Star Elastic 분석(`../star_elastic/` `03` §6)에서는 그 논문의 "360배·7배 절감"이 Nano v3에서 계산한 값이 아니라 Nemotron Elastic(Nano v2) 초록의 수치였습니다. 7배의 비교 대상인 Minitron류 비용(탐색 토큰 + KD 토큰)도 Nano v3에 대해 주어지지 않습니다. 두 논문 모두 단일 실행이고, 같은 크기를 처음부터 따로 학습한 기준선이 없습니다(Minitron 4B, Star Elastic 23B·12B). |

## 5. GitHub·자료 표

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `NVlabs/Minitron` | LICENSE 파일 없음 (GitHub API `license: null`) | 386 | 2025-11-06 | README(10.7 KB)와 그림 한 장뿐. 가지치기 코드 없음. HF 체크포인트, NeMo 문서, TRT-LLM 변환 안내만 있음 |
| `NVIDIA/Model-Optimizer` | Apache-2.0 | 5,687 | 2026-11-29 | `modelopt/torch/prune/plugins/mcore_minitron.py`가 Minitron 재구현. 읽은 커밋 `d6b941ee` (2026-11-27) |
| `NVIDIA/NeMo` | Apache-2.0 | 18,798 | 2026-11-28 | README가 가리키는 가지치기·증류 튜토리얼 위치(읽지 않음) |
| `NVIDIA/Megatron-LM` | GitHub 표기 "Other" | 18,584 | 2026-11-29 | 논문이 쓴 프레임워크. 읽지 않음 |
| HF `nvidia/Minitron-8B-Base`, `-4B-Base` | `license:other` (모델 카드 조건은 읽지 않음) | 좋아요 75, 145 | 2025-02-14 | 가중치는 받지 않음 |

## 6. 가까운 대안과 차이

- **학습된 마스크 계열**(LLM-Pruner, Sheared LLaMA, SliceGPT): 기울기·Lagrangian이 필요해 LLM 규모에서 비쌉니다(§5). Minitron의 대안은 순전파 중요도 + 재학습 증류입니다. 다만 같은 토큰 예산·같은 크기에서의 직접 비교는 없습니다. 표 4는 크기가 다른 baseline입니다(`03` §5.3).
- **Puzzle**(층마다 다른 구조): 균질 구조라는 제약을 푸는 방향입니다. 이 논문의 탐색은 층 수·폭을 모든 층에 같게 줄입니다(균질, `04` D6).
- **처음부터 학습 vs 가지치기**: 이 논문의 비교는 4B 처음부터 150B·400B 토큰(표 11)과 Nemotron-3 8B 3.8T(표 2) 둘뿐이며, 둘 다 같은 데이터·구조의 수렴 기준선이 아닙니다(`03` §2).
