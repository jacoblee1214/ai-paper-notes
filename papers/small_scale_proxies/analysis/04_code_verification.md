# 04. 논문 ↔ 공식 코드 대조 (D1–D16)

공식 코드: `google-deepmind/nanodo`(NanoDO, Apache-2.0, 커밋 `10aefde`, 2024-06-04, 마지막 push 2024-07-15, 별 311개). 논문 부록 A가 "내부 코드베이스 NanoDO(Flax, JAX, TPU)"를 학습 인프라로 적고, 저장소 README는 "maximally hackable한 최소 구현"이라고 소개합니다. 정적으로만 읽었고 실행하지 않았습니다(`repo/`, gitignore).

**핵심 결론: 공개된 NanoDO는 논문 실험을 그대로 돌릴 수 있는 코드가 아닙니다.** 논문의 핵심 구성(qk-layernorm, z-loss, RoPE, 논문 기본 하이퍼파라미터)이 코드에 없고, 기본 설정은 다른 데이터·다른 옵티마이저 값입니다. 논문 실험을 재현하려면 아래 D1–D3 등을 직접 추가해야 합니다. 논문 어디에도 코드 링크는 없습니다(본문·부록 A 텍스트에서 URL 확인, 있는 것은 Flax, JAX 등의 라이브러리 링크).

| # | 항목 | 논문 | 코드 | 판정 |
|---|---|---|---|---|
| D1 | **qk-layernorm** | §3.1.1: q, k에 LayerNorm 적용(헤드별, E.8에서 전체 차원 비교) | `model.py` `CausalAttn`은 q, k를 선형으로 계산한 뒤 `q /= Dh**0.5`로 바로 내적. LayerNorm 없음, 옵션도 없음 | 없음 |
| D2 | **z-loss** | §3.1.2: 보조 손실 1e-4·(log Z)² | `loss.py`는 `softmax_cross_entropy_with_integer_labels`만 사용. 로짓 정규화 항 없음(loss 함수 팩토리 인터페이스는 있어 교체 가능) | 없음 |
| D3 | 위치 임베딩 | §2.1: RoPE | `TransformerDo`는 `nn.Embed` 학습형 위치 임베딩을 더함(README도 "learned position embedding") | 다름 |
| D4 | 임베딩 묶기 | §2.1: 입출력 임베딩을 묶지 않음 | `embed.attend(...)`로 출력 로짓 계산(README "shared input and output embedding") | 다름 |
| D5 | 데이터, 어휘 | C4, SentencePiece 어휘 32,101 | 기본 `lm1b:1.1.0`, 어휘 경로는 사용자 설정 | 다름 |
| D6 | AdamW 하이퍼파라미터 | β₁=0.9, β₂=0.95, ε=1e-8 | `optimizer.py` 기본 `b1=0.9, b2=0.98, eps=1e-9` | 다름(설정으로 변경 가능) |
| D7 | **weight decay** | 기본은 독립(분리) 1e-4. 결합과 비교(§3.2.2) | 기본 `weight_decay=0.1` 결합. 설정 `independent_weight_decay=True`이면 `weight_decay = λ / peak_learning_rate`로 optax adamw에 넘김 | **식은 일치**: optax의 갱신이 lr_t·(Δ + wd·θ)이므로 wd=λ/η_peak이면 s_t·η_peak·λ/η_peak = s_t·λ로 논문의 분리 감쇠와 같음. 기본값은 다름 |
| D8 | 기울기 clipping | 전역 노름 1 | 기본 `clip_by_global_norm=None`(설정 가능) | 다름 |
| D9 | LR 일정 | 선형 warm-up 5e3, cosine, 최소 LR 1e-5, 총 1e5 스텝 | 기본 `warmup_steps=1000`, `init_lr=final_lr=1.6e-4`, peak 1.6e-3, cosine(`decay_type`), 1e5 스텝 | 다름(설정) |
| D10 | 배치, 길이 | 256 x 512 | 기본 `batch_size=256`, `L=512` | 일치 |
| D11 | 초기화 | 임베딩 N(0,1/d), 나머지 절단 정규(역 제곱근 fan-in) | 커널은 flax `xavier_uniform` 기본(`DoConfig.kernel_init`), 임베딩은 `variance_scaling(1.0, 'fan_in', 'normal')` | 다름(커널) |
| D12 | 구조 | pre-LN, 편향 없음, gelu MLP 4d, 1/√d_h 배율 | `TBlock`은 pre-LN(LayerNorm 편향 없음), Dense 편향 없음, gelu, `q /= Dh**0.5`. MLP 은닉 `F`는 설정(기본 2048 = 4 x 512) | 일치 |
| D13 | logit의 수치형 | bf16 학습(§2.1) | 기본 `dtype=bfloat16`. q·k einsum 결과가 bf16이고 이후 `astype(float32)`로 올려 softmax. 즉 logit이 bf16 해상도로 한 번 양자화된 뒤 fp32 softmax | 논문에 설명 없음 |
| D14 | μParam | "simple": 선형 층 LR을 base-fan-in/fan-in로 | `layerwise_lr_multiplier`(이름 부분 문자열 기준 LR 배율)와 `_scale_by_dict`가 있음. 이름에 `kernel`이 들어간 모든 층에 같은 배율을 곱하는 방식이라 층별 fan-in 비율을 쓰려면 층마다 이름을 구분해야 함 | 부분(μParam 전용 구현 없음) |
| D15 | weight decay 마스크 | 언급 없음 | `weight_decay_exclusion_names` 기본 빈 목록 → `bias`, `scale`(LayerNorm 이득)을 포함한 모든 파라미터에 감쇠 | 논문과 비교 불가. qk-layernorm의 γ에 감쇠가 걸렸는지 논문은 말하지 않음 |
| D16 | 기록하는 지표 | 최대 attention logit(그림 2, 9), 기울기·갱신 RMS(그림 11–13), 블록 출력 RMS(그림 C.1) | `metrics.py`가 기울기(`grads/`), 파라미터, 학습률로 나눈 갱신(`updates/`, 주석 "Normalized update scale (w/o global learning rate factor)" = 그림 13의 unscaled update)의 평균·RMS·노름을 매 스텝 기록(`log_internal_metrics`로 층별 확대). 최대 attention logit을 내보내는 코드(`sow`)는 모델에 없음 | 기울기·갱신 RMS는 가능, 최대 logit은 없음 |

## 판정 요약

- **일치**: D10, D12, D7의 분리 감쇠 식(옵션).
- **없음**: D1(qk-layernorm), D2(z-loss) — 논문의 제목 주제인 두 완화책이 공개 코드에 없습니다.
- **다름**: D3–D6, D8, D9, D11(기본값). 설정으로 바꿀 수 있는 것도 있으나 논문의 값이 기본이 아니므로, 이 코드로 학습한 결과를 논문 수치와 직접 비교하지 않습니다.
- 이 분석은 코드를 실행하지 않았으므로 "코드가 논문 결과를 낸다"는 검증은 하지 않았습니다. 코드의 용도는 (a) 분리 weight decay 식 확인(D7), (b) 재현에 추가해야 할 항목 목록(D1, D2, D3, D13), (c) 논문 기본값 대비 차이 표입니다.
