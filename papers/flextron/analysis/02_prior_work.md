# 02. 계보와 주변 연구

arXiv 번호·참고문헌은 이 논문(v2)의 참고문헌에서 옮겼습니다. 이웃 폴더의 서술은 그 폴더의 분석과 `paper/paper.txt`를 읽고 정리했습니다. GitHub·HF 정보는 2026-12-06에 `gh api`와 HF 공개 API로 확인했고 가중치는 받지 않았습니다.

## 1. 위치

6축(학습·추론 효율)에서 **"학습을 마친 LLM 하나에서 여러 크기를, 지연 목표에 맞춰 얻는" 탄력 구조의 초기 사례**입니다. 이 저장소의 압축 계열 분석(`../minitron/` 구조적 가지치기와 증류, `../gptq/`, `../awq/` 정밀도 압축)과 달리 **크기 하나를 고정하지 않고 중첩 구조 안에서 라우터가 고르는** 접근이고, NVIDIA LFI 계열에서 `../minitron/`과 `../star_elastic/` 사이에 놓입니다(발표 순서: Flextron 2024-06, Minitron 2024-07, Star Elastic 2026-05).

## 2. 계보

```
[슬림 가능·한 번에 여러 모델]  Slimmable NN (Yu 2018), Once-for-all (Cai 2019), Universally Slimmable (Yu & Huang 2019)
[Transformer 중첩]            Matryoshka Representation Learning (Kusupati 2022), SortedNet (Valipour 2023), MatFormer (Kudugunta 2023, MLP만 중첩)
[입력 적응·MoE]               Switch (Fedus 2022), Expert Choice (Zhou 2022), Pathways (Dean 2021), A-ViT (Yin 2022, 토큰 적응), MoE 계열의 expert collapse 문제 (Chi 2022)
[사후 압축 기준선]            Sheared-LLaMA (Xia 2023), LLM-Pruner, SliceGPT, LaCo, Compresso, NutePrune
                                    ↓
              Flextron (2406.10260, ICML 2024 구두): MHA와 MLP 둘 다 탄력, 정적·토큰별 동적 라우터, 대리 모델(SM)
                                    ↓
  Nemotron Elastic (2511.16664): Mamba-어텐션 하이브리드, 증류(KD), 두 단계 커리큘럼, 영샷 슬라이싱
  Star Elastic (2605.07182): Mamba-어텐션-MoE, 사고/답 단계별 예산 제어, QAD
```

Flextron이 스스로 주장하는 새로움(2절, 6절 끝): (1) MHA와 MLP를 함께 탄력으로 만든 첫 연구("to the best of our knowledge"), (2) 사전학습 모델에서 후학습으로 변환, (3) 지연 목표를 받는 정적 라우터와 입력 적응 라우터, (4) 라우터 학습용 대리 모델, (5) 무작위 하위 모델 샘플링 학습.

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | Flextron에서의 쓰임 |
|---|---|---|
| 중첩 MLP, 결합 손실(식 1, 5) | MatFormer (Kudugunta 2023) | 같은 구조, MHA까지 확장하고 후보 4개, 층마다 독립 선택 |
| 하위 모델 무작위 샘플 학습 | SortedNet (Valipour 2023) | 스텝마다 3개 + 전체 |
| 중요도(활성 크기) | 활성 크기 기반 중요도 | 식 3, 4. 논문은 출처를 표시하지 않음 |
| 라우터와 argmax 선택 | MoE (Fedus 2022, Zhou 2022) | 전문가 대신 후보 폭, 가중치를 공유하므로 저장·통신 이득을 주장 |
| 토큰 단위 적응 | A-ViT (Yin 2022) | 토큰 적응 계산이라는 아이디어 |
| 대리 모델 | 이 논문의 새 제안 | 라우터 로짓 → LM 손실 예측 |
| 연속 학습 데이터 | Nemotron-4 curated 연속 학습 데이터 (Parmar 2024) | Llama2의 joint tuning 2.62B 토큰 |

## 4. 후속·이웃 비교: Flextron, Minitron, Star Elastic

가장 중요한 표입니다. Minitron과 Star Elastic 열은 `../minitron/`, `../star_elastic/`의 분석 결과입니다.

| 축 | Flextron (2406.10260) | Minitron (2407.14679) | Star Elastic (2605.07182) |
|---|---|---|---|
| 발표 | arXiv 2024-06-11, ICML 2024 구두 | arXiv 2024-07-19, NeurIPS 2024 | arXiv 2026-05-08, ICML 2026 포스터 |
| 구조의 성격 | **중첩 탄력**: 폭(MLP 뉴런, MHA 헤드)을 4단계로 중첩, 층 수 고정, 층마다 이질적 | **고정 크기 가지치기**: 폭(MLP, 헤드, 임베딩)과 깊이를 가지치기해 크기마다 따로 하나, 균질 구조 | **중첩 탄력**: 임베딩 채널, FFN·MoE, Mamba, 어텐션, 전문가 축. 최종 3개 예산은 임베딩과 MoE FFN만 다르고 균질 |
| 얻는 모델 | 층별 선택의 조합(Llama2-7B에서 4^64). 논문은 0.5–0.7× 등 몇 개를 보고 | 15B → 8B, 4B 두 모델(각각 가지치기 + 재학습) | 30B → 23B, 12B (이산 3개 예산) |
| 중요도 | 활성 L1(샘플 512) 후 재배열, 중요도 순 앞쪽을 씀 | 활성 기반(순전파만), 1024 샘플 | 활성 기반 + 전문가 REAP |
| 학습 신호 | **LM 손실만(식 5), 교사 없음** | 교사(원 모델) 증류 | 증류(KL) + 자원 손실, 두 단계 커리큘럼 |
| 크기 선택기 | 라우터: 정적(T → 층별 후보) 또는 **토큰별 동적(T, h_i)**. 대리 모델(SM)로 학습 | 구조 탐색 후 고정 | 예산 원핫 → 두 층 MLP → 축별 Gumbel-Softmax. 배포 때 argmax. **입력 적응 없음**(결론에서 입력 영역별 라우팅을 미완 과제로 적음) |
| 단계별 선택 | 없음 | 없음 | 사고 구간과 답 구간에 다른 하위 모델 |
| 학습 토큰(명시) | CT 89.9B + 라우터 1.049B (+ Llama2 joint 2.62B) = 약 93.6B(Llama2), 기반 사전학습 2T | 8B 94B, 15B는 따로 8T 사전학습 | 160B (기반 25T) |
| 지연·처리량 측정 | A100, TensorRT-LLM, 배치 1, 프롬프트 8 + 생성 512(표 2). 프리필은 Megatron 배치 2(그림 5) | 이 비교에는 쓰지 않음 | H100 BF16, NeMo-Skills + vLLM, 배치 12B 40, 23B 30, 30B 16 |
| 평가 | 6개 상식·MMLU 벤치마크, 단일 실행, 문항 수 없음 | 다중 벤치마크, 단일 실행 | 추론 벤치마크 6개, 시드·샘플 수 논문에 없음 |
| 공개물 | 논문 구현·체크포인트 없음(후속 하이브리드 구현만 Megatron-LM에 있음, §5) | HF 체크포인트, 가지치기는 Model-Optimizer 재구현 | HF 체크포인트와 슬라이싱 스크립트, 학습 코드 없음 |

**Star Elastic이 Flextron에서 바꾼 것**(표 읽기):

1. **학습 신호**를 레이블 손실에서 증류(KL)로 바꿨습니다(Flextron은 교사가 없습니다).
2. **라우터**를 대리 모델 없이 직접 학습합니다. 예산 원핫과 Gumbel-Softmax 완화로 구조 선택을 미분 가능하게 만들고 자원 손실을 직접 씁니다. Flextron은 argmax를 쓰고 미분 방법을 적지 않았고 SM으로 우회했습니다.
3. **동적(토큰별) 라우팅을 뺐습니다.** 결과적으로 Star Elastic의 크기 선택은 입력과 무관한 예산 입력이고, 입력 적응은 단계(사고/답) 단위의 규칙입니다. Flextron이 2024년에 보인 토큰별 선택은 Star Elastic의 결론에서 미완 과제로 남아 있습니다. 그 이유(추론 엔진 지원: vLLM이 층별 이질 구조를 지원하지 않음)가 Star Elastic 부록에 있습니다.
4. **대상 모델**이 밀집 GPT/Llama에서 Mamba-어텐션-MoE 하이브리드 추론 모델로 바뀌었고 양자화(FP8, NVFP4 QAD)를 중첩 안에서 다룹니다.
5. **구조 자유도**를 줄였습니다. Flextron은 층마다 다른 선택(그림 14)이 가능하지만 Star Elastic은 층마다 같은 값(균질)으로 고정했습니다. 이것은 Flextron의 이질 구조가 추론 엔진 지원이 어렵다는 점과 같은 방향의 판단입니다.

**Minitron과의 차이**: Minitron은 크기마다 가지치기와 재학습이 필요해 크기가 N개이면 비용이 N배입니다. Flextron은 한 번의 연속 학습(CT)에 모든 하위 구조를 넣어 크기 수와 학습 비용이 분리되지만, **스텝마다 모델 4개를 학습하므로 토큰당 계산이 약 2.9배**입니다(`03` §6, 가정 포함). Minitron은 교사 순전파가 더해지고 Flextron은 없습니다.

## 5. GitHub·자료 표

| 자료 | 내용 | 라이선스 | 크기·상태 |
|---|---|---|---|
| arXiv:2406.10260 | 논문 v1(2024-06-11), v2(2024-08-28) | CC0 1.0 | v2 PDF 1.9 MB |
| PMLR v235 cai24e | ICML 2024 camera-ready, pp. 5298–5311, 2024-07-08 | PMLR(논문 저작권은 저자) | 14쪽, arXiv v1과 표 수치 같음 |
| GitHub `cairuisi/Flextron` | 프로젝트 페이지(GitHub Pages) 템플릿. README가 "Academic Project Page Template", 코드 없음 | LICENSE 없음 | 12.5 MB(웹 자산), 마지막 push 2024-07-11, 별 0 |
| NVIDIA LFI 페이지 | 논문 링크만(arXiv) | | `research.nvidia.com/labs/lpr/lfi` |
| HF 모델 | `search=flextron`, `search=2406.10260` 모두 결과 없음 | | 체크포인트 없음 |
| `NVIDIA/Megatron-LM` `megatron/elastification/` | 이름이 `flextron_*`인 탄력화 학습 코드. PR #4429 "Adding code for Flextron"(2026-05-01)로 들어왔고 학습 진입점 `pretrain_hybrid_flex.py`, 라우터 `router/hybrid_flex_router.py`, 손실 `loss_func.py`, 예산 `memory_profiles.yaml` 등 10개 파일(약 200 KB)과 단위 테스트가 있음. 읽은 커밋 `7f4f86c2`(2026-12-06), 이 중 8개 파일(`flextron_elasticity_hooks.py` 79 KB, `flextron_utils.py` 제외) | GitHub 표기 NOASSERTION(저장소 LICENSE는 18.9 KB, 혼합), `megatron/elastification` 파일 머리말은 NVIDIA 저작권 표기 | `megatron/elastification`의 마지막 변경 2026-12-03(관련 없는 PR). `NVIDIA-NeMo`, `NVlabs` 조직의 코드 검색은 0건 |

**이 코드는 2024년 논문의 구현이 아닙니다**(`04` D1–D6). `basemodel_type`의 선택지가 `nemotronh_8b` 하나(Mamba-어텐션 하이브리드와 MoE), 라우터는 예산 입력에 Gumbel-Softmax를 쓰고(`tau_init`, `tau_decay`), 증류(KD) 손실을 지원하며, 예산은 파라미터 수(`budget_type='param'`) 기준입니다. 논문의 대리 모델(SM)과 토큰별 동적 라우팅, 지연 룩업 테이블은 코드에 없습니다(`surrogate`, `token-wise`, `latency` 검색 결과 없음). 즉 공개된 것은 Flextron의 이름을 이어받은 하이브리드용 후속 학습 틀입니다(Nemotron Elastic·Star Elastic과 같은 방식으로 보이나 파일에 어느 논문의 코드인지는 적혀 있지 않음). 논문 그대로의 Flextron 학습 코드, 라우터·SM 가중치, 체크포인트, 평가 로그는 공개되어 있지 않습니다(2026-12-06). 논문의 설계는 식 1–11과 그림 3으로만 재구성할 수 있고, argmax 완화, λ, SM 임계값, 학습률, LUT는 확정할 수 없습니다.

## 6. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../minitron/` | 같은 NVIDIA 그룹의 이웃. 고정 크기 가지치기 + 증류 대 중첩 탄력 + 레이블 손실이라는 두 접근. Minitron은 크기별 비용을 N배로 치르고 Flextron은 토큰 수는 크기와 분리되나 토큰당 계산이 큼(§4) |
| `../star_elastic/` | 후속. 위 §4의 다섯 가지 변경. 두 논문 모두 단일 실행이고 같은 크기의 독립 학습 기준선이 없습니다 |
| `../slm_agentic_future/` | 같은 LFI 묶음이고 Flextron의 공저자 Heinrich가 겹칩니다. "작은 모델이면 충분하다"는 입장의 구현 수단(작은 하위 모델을 가볍게 얻기) 중 하나이지만 Flextron은 에이전트 평가가 없습니다 |
| `../gptq/`, `../awq/` | 정밀도 압축은 직교합니다. 탄력 구조 위에 양자화를 얹는 조합은 Star Elastic이 처음 다룹니다 |
| `../kd_hinton/` | Flextron은 증류 없이 레이블 손실만 씁니다. 큰 모델을 교사로 쓰는 변형이 Nemotron Elastic·Star Elastic이고, 증류를 넣었을 때 하위 모델 성능이 오르는지는 이 논문에서 시험하지 않았습니다 |
| `../speculative_decoding/` | 중첩 하위 모델은 초안 모델로 쓸 수 있습니다(가중치 공유). Flextron은 이 용도를 시험하지 않았습니다 |
| `../gqa/` | Flextron의 헤드 슬라이싱은 MHA(Llama2-7B 32헤드) 기준입니다. GQA 모델은 K, V 헤드 그룹을 같이 잘라야 하므로 그대로 적용되지 않습니다 |
| `../kaplan_scaling/`, `../chinchilla/` | 식 12는 Kaplan 형태의 `L(N) = (N/Nc)^(-α) + E`입니다. 표 3의 계수가 단위 없이 주어져 직접 쓰기 어렵습니다(`03` §9) |
| `../pagedattention/` | 동적 헤드 라우팅은 토큰마다 어느 헤드의 K, V가 계산됐는지가 달라져 KV 캐시 관리와 충돌합니다. 논문은 이 문제를 다루지 않습니다(`03` §7) |
