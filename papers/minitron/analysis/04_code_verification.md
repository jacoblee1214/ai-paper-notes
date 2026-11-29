# 04. 코드 검증: 논문 대 공개 코드

실행하지 않고 정적으로만 읽었습니다. 클론은 하지 않았고 `gh api`로 필요한 파일만 `repo/`(gitignore)에 받았습니다.

## 1. 공식 코드가 어디에 있는가

| 저장소 | 내용 | 가지치기 코드 |
|---|---|---|
| `NVlabs/Minitron` (논문 초록의 GitHub 링크) | README 10.7 KB와 그림 한 장. 마지막 push 2025-11-06(Hybrid 압축 소식 추가). LICENSE 없음 | **없음.** NeMo 문서·튜토리얼, HF 체크포인트, TRT-LLM 변환 안내만 있음 |
| `NVIDIA/Model-Optimizer` (읽은 커밋 `d6b941ee97d3277fd957c0e092a0c55ecfd66ff0`, 2026-11-27, Apache-2.0) | `modelopt/torch/prune/plugins/mcore_minitron.py`(1,592줄), `modelopt/torch/nas/plugins/megatron.py`, `modelopt/torch/distill/losses.py`·`loss_balancers.py`, `examples/pruning/README.md` | 있음. Megatron-Core GPT·Mamba·MoE 대상 **재구현**. 논문이 쓴 2024년 Megatron-LM/NeMo 구현 그대로가 아님 |
| `NVIDIA/NeMo`, `NVIDIA/Megatron-LM` | 논문이 쓴 프레임워크, README가 튜토리얼을 가리킴 | 읽지 않음(저장소가 큼) |

따라서 "공식 코드와 논문의 대조"는 **현재 NVIDIA가 유지하는 구현(Model-Optimizer)과 논문의 대조**이고, 논문 당시 코드가 이와 같은지는 확인할 수 없습니다. 초록의 "supplementary material including example code available on GitHub"는 `NVlabs/Minitron`을 가리키지만 거기에는 예제 코드가 없고 다른 저장소로 연결됩니다.

## 2. 일치하는 것

| # | 논문 | 코드 (`mcore_minitron.py`) |
|---|---|---|
| M1 | 순전파만, 보정 샘플 1024개(§2.2, §4) | `eval()` + `torch.no_grad()`로 `forward_loop`만 실행. README 예시 `num_samples=1024`(README는 "512–1024 samples"). 기본 설정 `max_iter_data_loader: 1024`는 이 파일에서 참조되지 않음 |
| M2 | 뉴런 중요도: 배치 L2, 시퀀스 mean (모범 사례 2) | `_register_mlp_importance`: `linear_fc2` 입력의 `abs().mean(dim=0)`(시퀀스 평균) → 제곱 후 배치 합 → `pow(0.5)`(배치 L2) |
| M3 | head 중요도: head 출력의 크기 | `_register_self_attention_importance`: `linear_proj` 입력(head 출력의 연결)에 같은 집계 후 head별 L2(`vector_norm` over `kv_channels`) |
| M4 | 임베딩 중요도: LN 출력, 층 합 | `_register_hidden_size_importance`: 층마다 LayerNorm 출력(융합 커널에서 꺼냄)을 같은 집계 → 훅마다 `pow(0.5)` 후 층 간 **합** |
| M5 | 깊이 중요도 BI: 1 − 코사인 | `_register_depth_cosine_importance`: `1 − F.cosine_similarity(입력, 출력, dim=2).mean()`을 배치마다 누적(합), 점수 높은 층을 남기고 낮은 층을 `drop_mcore_language_model_layers`로 제거 |
| M6 | 한 번에 추정(모범 사례 3) | 순전파 한 번으로 활성을 모으고 `sort_parameters` 한 번. 반복 옵션 없음 |
| M7 | GQA는 query head만 가지치기 | `NumAttentionHeadsHp`: 선택지가 `num_query_groups`의 배수, 그룹 안에서 head를 순위로 자르고 **KV 그룹은 모두 유지**. Minitron 8B(48 head, 8 그룹 유지)와 일치 |
| M8 | 순방향 KL, 온도 1.0(부록 A.3) | `LogitsDistillationLoss`: `F.kl_div(log_softmax(학생/τ), softmax(교사/τ))`에 τ² 곱, 기본 τ = 1.0 |
| M9 | 증류 손실만 쓰기(모범 사례 5) | `StaticLossBalancer`가 KD 가중치 합이 1이면 학생 손실을 0으로 둠(가능) |

## 3. 다른 것 (D1–D8)

| # | 차이 | 논문 | 코드 | 영향 |
|---|---|---|---|---|
| D1 | head 잔차 합치기 | §2.3: 잘린 head 정보를 남는 head에 더함(`head_i + (head_i − head_{2K−i+1})`), "정확도 boost" 주장 | `mcore_minitron.py`와 `nas/plugins/megatron.py`에서 residual·collapse·merge 문자열이 없고 `active_slice`가 순위 상위 head를 그대로 잘라 냄. **구현되지 않음** | 논문 결과에 기여했다고 주장하는 요소가 이 구현에는 없음. 얼마나 기여했는지 논문에 절제가 없음 |
| D2 | 깊이 중요도 PPL | §2.2: PPL과 BI 두 가지(모범 사례 2는 "PPL/BI") | 코드에는 코사인 BI만 | 표 10의 PPL 깊이 가지치기는 이 코드로 재현 불가 |
| D3 | 구조 탐색의 선택 기준 | §2.3, 모범 사례 9: 후보(8B 15개, 4B 18개)를 모두 약 1.8B 토큰 증류해 LM 검증 손실로 순위 | 증류 단계는 **수동**(코드가 "Skipping optional Knowledge Distillation … manual step"을 출력하고 논문대로 하려면 후보를 각각 내보내 ~2B 토큰 증류하라고 안내). 기본은 사용자 `score_func`(예: MMLU)로 상위 `top_k = 10`개 평가 | 재학습 없이 가지치기 직후 점수로 고르면 그림 6·9가 보인 순위 뒤집힘을 놓침. 논문의 모범 사례 9를 기본 경로가 건너뜀 |
| D4 | 후보 열거 | 목표 ±5%의 후보 전부(§4.3) | `max_width_pruning = 0.40`, `max_depth_pruning = 0.20`으로 선택지를 잘라 격자를 만들고 제약을 **상한**(`<= max`)으로만 걸어 파라미터 내림차순 상위 `top_k` | 하한이 없고 격자도 다름. 같은 설정으로 논문의 15·18개를 재현하는지는 미확인 |
| D5 | 신경 활성의 위치 | 식: `F_neuron = Σ X·W_1^i`(활성함수 이전처럼 쓰임) | `linear_fc2`의 입력(활성함수 이후) | squared ReLU는 음수 입력을 0으로 만들어 순위가 달라질 수 있음. 논문 식의 표기가 불명확 |
| D6 | 균질 구조 | 모든 층에 같은 폭 | `_prune`: "Prune homogeneously"(모든 층에 같은 hparam). 깊이만 층 선택 | 일치. 이 점이 Puzzle(층별 이질적)과 다른 점(`02`) |
| D7 | 집계의 세부 | `F_emb = Σ LN(X)_i`(식에 절대값 없음, 본문은 mean(abs)) | 절대값 평균 | 식 표기가 아니라 본문 서술이 코드와 맞음 |
| D8 | 손실 가중치 | §3: α = L_logits / L_is (동적) | `loss_balancers.py`는 `StaticLossBalancer` 등 고정 가중치 | 최종 Minitron이 `L_logits`만 쓰므로 영향 없음. `L_is`를 쓰는 경로는 이 코드에서 논문대로 재현되지 않음 |

D1–D3이 중요합니다. 코드를 "논문의 구현"이라 부르면 안 되고 "논문에서 영감을 받은, 단순화된 재구현"이라 불러야 합니다. 그리고 논문의 결과를 이 코드로 얻었다는 증거는 없습니다.

## 4. 라이선스와 구현 가능성

- Model-Optimizer와 NeMo는 Apache-2.0, `NVlabs/Minitron`은 LICENSE가 없습니다. 가중치(HF `Minitron-8B-Base`, `-4B-Base`)는 `license:other`입니다(모델 카드 조건은 읽지 않음).
- **이 맥에서 실행할 수 없습니다.** 가지치기는 Megatron-Core와 CUDA GPU, 15B 교사와 8T 규모 데이터가 필요하고(논문은 A100 80GB 128장), 이 저장소 규칙(GPU 재현 금지)에도 걸립니다. 패키지 설치·가중치 다운로드·실행은 하지 않았습니다.
- 정적 읽기로 확인한 범위: 중요도 추정 세 훅, 깊이 BI, 탐색 상위 k 선택, KL 손실. 읽지 않은 것: 학습 루프, 데이터 혼합(8T와 CT), 중간 상태 손실 구현, NeMo의 가지치기 경로.

## 5. 주장 검증 (코드가 아니라 논문 안에서)

| # | 주장 | 판정 |
|---|---|---|
| C1 | "40배 적은 토큰" | 8B에서 3.8T/94B로 재계산 일치, 4B는 기준선 없음, 교사 순전파·탐색 제외(`03` §2.1, §3) |
| C2 | "1.8배 비용 절감" | 식은 일치, 가정이 강함(`03` §3) |
| C3 | "MMLU 16%" | 단위·기준선 불명, 기준선이 무작위 수준(`03` §2.2) |
| C4 | "표 19의 후보 15·18개" | 4B 재현, 8B 13/15(`03` §1.3) |
| C5 | "폭이 깊이보다 낫지만 재학습 뒤에만" | 크게는 지지, 뒤집힘의 크기는 0.013 이하(`03` §5.3) |
| C6 | "증류가 일반 학습보다 낫다" | MMLU에서만 뚜렷, HellaSwag는 구분 불가, iso-compute가 1.5배가 아니라 2.24배(`03` §3.5, §5.1) |
| C7 | "마지막 단계 체크포인트를 가지치기하라" | MMLU 7.2 %p 차이만, 토큰 수가 다름(`03` §5.2) |
| C8 | "head 잔차 합치기가 정확도를 높인다" | 절제 없음. 공개 구현에도 없음(D1) |
