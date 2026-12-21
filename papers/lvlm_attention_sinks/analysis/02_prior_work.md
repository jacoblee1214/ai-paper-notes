# 02. 계보와 자료

## 1. 계보

| 단계 | 연구 | 이 논문이 가져온 것 | 이 논문이 더한 것 |
|---|---|---|---|
| LLM sink의 정의와 용도 | StreamingLLM (arXiv:2309.17453, `streamingllm/`) | sink 개념, "처음 몇 토큰을 남기면 윈도 attention이 안정" | 시각 토큰으로 옮김 |
| sink의 출현 조건 | When Attention Sink Emerges (arXiv:2410.10781, `attention_sink_emerges/`) | sink는 key 편향처럼 작동한다는 관점(절 2.1이 인용) | 해당 없음. 이 논문은 출현 조건은 다루지 않음 |
| massive activation | Sun et al.의 Massive Activations (arXiv:2402.17762) | 고정된 소수 은닉 차원이 크다는 사실로 sink를 **판정**(식 2). 차원 650(CLIP-L), 1415·2533(Llama 2-7B) | 임계값 τ를 모델·층마다 설정 |
| 원인 | The Spike, the Sparse and the Sink (arXiv:2603.05498, `spike_sparse_sink/`) | 이 논문은 인용하지 않음 | 해당 없음(원인 쪽 최신 끝점) |
| ViT의 sink | ViT Needs Registers (arXiv:2309.16588, `vit_registers/`) | 배경 패치의 고노름 토큰이 전역 정보를 담는다(절 2.2). V-sink의 근거 | 이를 LLM 쪽 입력으로 이어서 추적 |
| 게이팅과 sink | Gated Attention (arXiv:2505.06708, `gated_attention/`) | 이 논문은 인용하지 않음. 비교하면 SDPA 출력 뒤 head별 sigmoid gate가 sink를 줄이는 것과 달리, 여기는 **키**에 층별 스칼라를 곱함 | 입력 조건부 키 배율 |
| LVLM의 sink(직접 선행) | Kang et al. VAR (ICLR 2025, github.com/seilk/VisAttnSink) | L-sink 정의(LLM 안에서 생긴 massive activation 토큰)와 "sink는 무관하다"는 관점. 식 (2)의 문턱 방식 | 동일 정의를 층별로 판정 |
| LVLM의 sink(직접 선행) | Luo et al. To Sink or Not to Sink (ICLR 2026) | V-sink 정의(ViT에서 온 고노름 토큰), "sink가 전역 정보", sink-to-the-front, DIYSink | 두 유형을 한 틀에 두고 층·과제별 이득과 손실을 격자로 잼 |
| 층의 기능 분화 | Shi et al. Vision Function Layer (arXiv:2509.24791); Kaduri et al.; Neo et al. | 교차 모달 정보 전달이 L4–20에 몰린다는 사실(절 5.4가 사용) | 게이트가 같은 구간에서 효과가 난다고 설명 |
| 키 배율 개입 | V-SEAM (Wang et al., EMNLP 2025, 절 3.4) | 연속 배율 방식. 헤드마다 스칼라 | 토큰 그룹마다 스칼라, 층 안 모든 헤드 공유 |

- **절 3.1이 정의를 새로 만들었다기보다 둘을 합친 것입니다.** 초록은 "새 정의"라고 하지만 본문은 V-sink를 Luo et al. [27], L-sink를 Kang et al. [18]의 것으로 적고(절 3.1), 부록 B의 표 S2도 두 선행 연구의 범위(LLM-emerged만, ViT-emerged만)를 합친 것으로 대비합니다. 기여는 "두 유형을 층별 개입 격자와 학습 게이트로 함께 다룬다"입니다.
- 이 논문은 Gated Attention과 The Spike, the Sparse and the Sink를 인용하지 않습니다. 둘 다 "sink를 학습 단계에서 줄이거나 바꾸는" 쪽이고, LSG는 "추론 단계에서 고정 백본에 작은 게이트를 붙이는" 쪽이라 같은 층위의 비교는 아닙니다.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 이 논문과의 접점 | 읽는 법 |
|---|---|---|
| `attention_sink_emerges/` | sink가 key 편향이라는 관점, sink 판정에 임계값을 쓰는 습관. 그 분석은 sink 점수가 ε과 T에 민감하다고 지적함 | 여기서도 τ=60/20이 판정을 정함. 판정 문턱이 눈금이 아니라는 점이 같다(`03` §7) |
| `spike_sparse_sink/` | spike(massive activation)와 sink가 pre-norm이 이어 준 구조적 우연이라는 주장 | 이 논문이 "sink 판정"을 massive activation으로 하는 것의 근거와 한계를 짝으로 읽는다. 단 이 논문은 LLaMA-2 한 모델에서 차원을 고름 |
| `vit_registers/` | ViT 고노름 토큰이 전역 정보를 담는다. register로 제거하면 밀집 예측이 개선 | V-sink의 원천. 이 논문의 C3(전역 정보)는 같은 방향이지만 CLEVR 탐침이라는 다른 증거다. register를 넣은 ViT를 LLaVA에 넣었을 때 V-sink가 사라지고 이득이 사라지는지는 이 논문에 없다 |
| `streamingllm/` | sink 개념의 원전 | 이 논문은 [BOS]에 해당하는 것이 시각 토큰에도 있다는 일반화 |
| `gated_attention/` | head별 sigmoid 게이트가 sink를 줄임(사전학습 단계) | LSG는 학습된 게이트라는 점은 같으나 대상이 키이고 사후 부착이다. 사전학습 단계 게이트와 사후 게이트를 같은 층위로 쓰지 않는다 |


## 3. 공식 자료 표

| 항목 | 값 |
|---|---|
| 코드 | github.com/JH-GEECS/lsg_public, 커밋 `8cb4e2d`, Apache-2.0, 별 4(2026-12-21), 마지막 push 2026-09-02, 생성 2026-06-30, 저장소 크기 1.7 MB(clone 5.1 MB) |
| 프로젝트 페이지 | jh-geecs.github.io/lsg_public (저장소 `docs/`) |
| 체크포인트·학습 부분집합 | Hugging Face `JH-C-k/lsg_public`(모델, 데이터). 이 분석에서는 받지 않음 |
| 공개된 결과 | `data/sweep_results/*.csv`(오라클 격자 3,520행, 학습 게이트 Δ 320행, 3그룹 요약, 교차 구조 격자), `data/probing_results/clevr_probing_per_layer.csv`(2,304행). **문항별 로그는 비공개**(`data/README.md`) |
| 이 저장소에 둔 사본 | `analysis/released_data/`(위 CSV 6개, Apache-2.0 사본 포함, 합계 약 340 KB) |
| 비교 대상 코드 | VAR: github.com/seilk/VisAttnSink(별 123, 마지막 push 2025-02-16, 라이선스 표시 없음). Luo et al.은 코드 확인하지 않음 |
| 평가 자료 | MMStar(1,500문항), CV-Bench(2,638문항, 2D 1,438 + 3D 1,200). Hugging Face datasets-server 크기 조회로 확인(내려받지 않음) |
| 훈련·평가 환경 | lmms-eval 0.4.0, 결정적 디코딩, bf16 + flash-attention, 8×RTX 3090(표 S1, 부록 B.1) |

## 4. 공식 코드에서 확인한 것(정적으로만 읽음, 실행 없음)

- 파이프라인은 `sink_id/`(차원·임계값) → `probing/` → `sweep/`(오라클 격자) → `lsg/`(학습, 층 쌓기, 평가) 순입니다. 모델 파일은 LLaVA, LLaVA-NeXT, lmms-eval을 덮어쓰는 방식입니다(`modeling/README.md`).
- 키 게이팅은 post-RoPE 키에 곱합니다(`_apply_gating`). 게이트 입력은 `gate_source_hidden_layer`(L−1)의 마지막 토큰 은닉 상태이고 `gate_target_hidden_layers`는 L입니다. 논문 식 (4)의 ℓ→ℓ+1과 일치합니다.
- 공개 설정은 `gate_activation: softmax`, `gate_value_mapping: vitsink_rest`, `gate_target_module: key`입니다. 코드에는 `decoupled_tanh`(식별 원소 s=1이 z=0에 대응), 예산(budget)항이 있는 softmax, `discrete` 변형, 3그룹, 값(value) 게이팅, K·V 동시 게이팅도 들어 있습니다. 논문이 보고하지 않은 설계 탐색의 흔적입니다(`04` D4).
- 오라클 격자의 실행 설정(`key_L{l}-{l}_g{s_vit}_{s_rest}_scF_vnF`)과 원시 로그는 공개되지 않아 s_rest = 1 − s_vit는 코드가 아니라 논문 서술에 의존합니다.
