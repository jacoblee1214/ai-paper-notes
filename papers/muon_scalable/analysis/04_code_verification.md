# 04. 논문과 공개 코드 대조 (정적, 실행 없음)

대상은 `MoonshotAI/Moonlight`(MIT, 커밋 `c2ad5b20c605`, 2025-08-03)입니다. 저장소는 README, `examples/toy_train.py`(Muon 옵티마이저 클래스와 작은 Qwen2 학습 예제), 논문 사본 `Moonlight.pdf`, `Moonlight_intermediate_checkpoints.pdf`뿐입니다. 코드는 실행하지 않았고(공식 코드 실행은 승인 대상), 필요한 식은 numpy·torch로 옮겨 무작위 행렬에서 한두 스텝씩만 확인했습니다(`analysis/muon_update_check.py`). 모델 가중치와 중간 체크포인트는 받지 않았고 HF `config.json`만 읽었습니다.

| # | 논문 | 코드 | 판정 |
|---|---|---|---|
| D1 | 갱신: W ← W − η(0.2·O·√max(A,B) + λW) (§2.2 마지막 식) | `adjust_lr_for_muon`: `0.2·√max(A,B)`를 lr에 곱함. `p.data.mul_(1 − lr·wd)` 뒤 `p.data.add_(u, alpha=−adjusted_lr)` | 일치. 분리된 weight decay와 모양 보정이 식 그대로. 두 단계로 나뉘어 있을 뿐 대수적으로 같음 |
| D2 | NS 입력 X_0 = M/‖M‖_F (식 2 아래) | `X = X / (X.norm() + 1e-7)` | 일치. ε = 1e−7 추가는 논문에 없음 |
| D3 | 계수 (3.4445, −4.7750, 2.0315), N = 5, "고정점이 1 근처"(§2.1) | 같은 계수, `ns_steps=5` 기본값. docstring은 "ns_steps: 6 is probably always enough", 출력이 UVᵀ가 아니라 "US′Vᵀ, S′ᵢᵢ ~ Uniform(0.5, 1.5)"라고 적음 | 계수와 N 일치. docstring이 Lemma 1의 가정(정확한 UVᵀ)과 다름을 코드가 스스로 말함. 우리 검산은 특이값이 [0.68, 1.13] 띠(`03` §2). 문서 6 대 코드 5도 사소한 불일치 |
| D4 | Nesterov식: μM_t + ∇L_t (각주 1) | `buf.mul_(μ).add_(g)`, `g = g.add(buf, alpha=μ)` (기본 nesterov=True) | 일치(buf = M_t이면 g + μ·M_t) |
| D5 | NS를 bf16으로 계산해 통신을 줄임(§2.3 분석) | `X = G.bfloat16()`으로 캐스팅. 정밀도 영향은 논문에 없음 | 논문에 정량 서술 없음. 우리 검산: fp32 대비 상대 오차 2.4~2.5%, RMS 0.5% 이내(`03` §2, S8) |
| D6 | (서술 없음) 키 큰 행렬 처리 | `if G.size(0) > G.size(1): X = X.T` 후 되돌림 | 논문에 없음. 홀수 다항식이라 수학적으로 동치, 수치 최대 차 7.7e−7(`03` S4). 계산량만 줄임 |
| D7 | Muon 대상은 행렬, RMSNorm·LM head·임베딩은 AdamW (§2.2) | 예제의 분할: `p.ndim >= 2`이고 이름에 `embed_tokens`, `lm_head`가 없으면 Muon, 나머지(편향 포함)는 AdamW. weight decay `wd`는 두 경로에 공통 | 일치. RMSNorm gamma에도 weight decay를 건다는 부록 D 서술과 맞음 |
| D8 | AdamW와 lr·wd 공유 (§2.2) | AdamW 대체 경로는 `m/(ε + √v)`에 편향 보정 비 `(1−β₁ᵗ)/√(1−β₂ᵗ)`를 곱해 `p −= lr/scale·…` | `torch.optim.AdamW`와 5스텝에서 최대 차 1.2e−7(ε 위치 차이 수준). 일치(`03` S7) |
| D9 | 분산 Muon(알고리즘 1)과 통신·메모리·지연 분석(§2.3) | **저장소에 구현이 없음.** README가 NVIDIA/Megatron-LM PR #1428을 가리킴(열어 보지 않음) | 확인 불가. 통신 상한 1.25와 메모리 절반은 산식으로만 확인했고(`03` §6) 지연 1~3%는 근거 수치가 없음 |
| D10 | 스케일링 법칙, 표 1·8 소거 실험, Moonlight 학습 설정(§3, 부록 B–D) | 저장소에 없음. `toy_train.py`는 openwebtext-100k로 작은 Qwen2(은닉 1024, 12층) 한 에폭 학습, 기본 lr = 1e−3을 AdamW와 Muon에 똑같이 줌 | 논문 결과의 재현 코드가 아님. 예제일 뿐 |
| D11 | — | `get_optimizer(args.optimizer, model, lr=args.lr)`가 `--wd` 인자를 넘기지 않음. 두 옵티마이저 모두 wd는 항상 기본값 0.1 | 예제의 사소한 버그. 논문 주장과 무관 |
| D12 | 표 5의 Llama3.2-3B MMLU 54.7 | README 표는 54.75 | README가 한 자리 더 씀. 값의 차이는 반올림 수준 |
| D13 | "Muon is ∼2× more **computational** efficient"(초록, 그림 1 캡션) | README의 그림 설명은 "2 times more **sample** efficient" | 용어 불일치. 표본 효율이 아니라 FLOPs 효율을 말한 것(논문 표현이 맞음) |
| D14 | 부록 C 그림 6: gate scaling factor 코드, 값 2.446 | 코드는 저장소에 없고 논문 그림 6 코드를 우리가 그대로 돌림(20,000회) = 2.4464, HF `config.json`의 `routed_scaling_factor` = 2.446 | 일치 |
| D15 | `Moonlight.pdf`와 arXiv v1 | 저장소 사본의 본문 단어열이 arXiv v1과 동일(arXiv 스탬프만 차이) | 일치. 개정 흔적 없음 |
| D16 | `Moonlight_intermediate_checkpoints.pdf` | 중간 체크포인트는 Google Drive, Moonlight(Muon)와 Moonlight-A(AdamW)가 같은 데이터·같은 일정(2K 스텝 워밍업, 12K 스텝까지 배치 2048, 12K~42K 스텝은 4096)으로 학습됨을 명시 | 표 4의 "같은 설정" 주장과 맞는 서술. 받지 않았으므로 체크포인트 존재와 내용은 확인하지 못함 |

## 판정

- Muon 갱신 규칙(weight decay와 0.2·√max 보정, Nesterov, NS 계수·반복)은 예제 코드와 논문 식이 일치합니다. 코드를 읽는 한 논문 기법 두 가지를 구현하는 데 숨은 변형은 없습니다.
- 차이는 "논문에 없는 구현 세부"(bf16, 전치, ε)와 "저장소에 없는 것"(분산 Muon, 스케일링 법칙, 소거 실험, 학습 설정)입니다. 후자 때문에 C4, C9의 핵심 수치는 코드로 대조할 수 없고 논문 서술과 우리 산식 검산에만 의존합니다.
- docstring의 "US′Vᵀ, S′ ~ Uniform(0.5, 1.5)"는 Lemma 1이 가정한 "정확한 직교화"와 코드 자신의 설명이 다르다는 가장 직접적인 증거입니다. 보정 계수 0.2가 실제로 얼마나 맞는지는 `03` §2에서 확인했습니다(가우시안 행렬 0.18~0.19).
