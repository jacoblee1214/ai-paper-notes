# 04. 논문과 공식 코드 대조 (정적 읽기, 실행 없음)

대상: `github.com/qiuzh20/gated_attention` 커밋 `f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2`(2025-12-20, MIT, `--depth 1` clone 1.7 MB, `repo/`는 gitignore). Hugging Face `QwQZh/gated_attention`의 config.json 세 개는 읽었고 가중치(`pytorch_model.bin`)는 받지 않았습니다. 코드는 설치·실행하지 않았습니다. 저장소는 `modeling_qwen3.py`(1,552줄, Qwen3 수정본), `configuration_qwen3.py`, `demo.py`(76줄), `figs/`(논문 그림 원본 pdf, 곡선 노트북)뿐입니다.

## 1. 대응 표

| 논문 | 코드 | 판정 |
|---|---|---|
| 식 (5) `Y ⊙ σ(XW_θ)`, X는 pre-norm 은닉 상태(각주 1) | `Qwen3Attention.__init__`(약 276–280줄): gate 점수를 `q_proj`의 출력 열을 늘려(`q_proj`: elementwise `hidden → heads·d_k·2`, headwise `heads·d_k + heads`) 함께 계산. `q_proj`의 입력은 어텐션 층 입력(이미 정규화된 은닉 상태) | 일치. W_θ가 W_Q에 **융합**되어 있어 별도 파라미터가 아니라 q_proj 행렬의 확장 |
| G1: SDPA 출력 뒤, W_O 앞 | `attn_output = attn_output * torch.sigmoid(gate_score)`가 softmax·V 뒤, `o_proj` 앞 (eager 361줄, flash 489줄, sdpa 600줄) | 일치. 세 attention 구현 모두 동일 |
| headwise: 헤드당 스칼라 | `q_proj` 출력을 KV 그룹 단위로 나눠(`view(bsz,q_len,num_kv_heads,-1)`) `[d_k·groups, groups]`로 split → `gate_score.reshape(bsz,q_len,-1,1)` | 일치. 그룹 안에서 쿼리 헤드마다 점수 하나, GQA에서도 헤드별 |
| elementwise: n×q×d_k | 같은 split에서 `[d_k·groups, d_k·groups]` → `reshape(bsz,q_len,-1,d_k)` | 일치 |
| sigmoid, 곱셈, head 전용 | `torch.sigmoid`, `*`, 헤드별 점수 | 기본값 일치 |

## 2. 차이와 공백 (D1–D8)

| # | 내용 | 영향 |
|---|---|---|
| D1 | **gate 변형은 두 가지(headwise, elementwise)뿐.** G2–G5 위치, head 공유, 덧셈, SiLU, NS-sigmoid, input-independent 변형 구현이 코드에 없음 | 표 1·3·4의 대부분 행(G2–G5, 공유, 덧셈, SiLU, NS-sigmoid, 비의존)은 공개 코드로 재현 불가 |
| D2 | **학습 코드, MoE 15A2B 모델 코드, 평가 코드(F-Attn, M-Act, RULER, PPL 영역)가 없음.** 저장소는 밀집 Qwen3 수정본과 attention map 그리는 demo뿐 | 논문 §4의 측정은 저장소만으로 재현 불가. 05 R1·R2는 별도 측정 코드를 새로 짜야 함 |
| D3 | `demo.py`는 **7토큰짜리 문장 하나**("Sparse gating mechanism mitigates attention sink.")로 0, 6, 20, 27번 층(1, 7, 21, 28층)의 head 평균 attention map을 그림. 지표 계산 없음 | README의 attention map 그림은 정성적 예시. 4.8% 같은 수치와 직접 연결되지 않음. 7토큰이라 첫 토큰 비율이 구조적으로 높게 나올 수 있어 길이 4096의 측정(논문)과 비교 불가 |
| D4 | **공개 가중치는 "1B_*" 이름이고 학습 토큰 수와 데이터가 어디에도 적혀 있지 않음.** config는 28층, d=2048, q 헤드 16, KV 헤드 8, `use_qk_norm: true`, 어휘 152,064(우리 계산 1.72B). HF 모델 카드는 GitHub README와 같은 내용이고 라이선스 필드 없음 | 논문 "1.7B"와 같은 계열로 보이나 표 2의 어느 행(400B, 3.5T)에 해당하는지 확인할 수 없음. 05 R1(공개 체크포인트로 첫 토큰 비율 측정)의 해석에 필요 |
| D5 | **FFN 폭이 변형마다 다름:** baseline 6144, elementwise 5504(공개 config), **headwise는 6144 그대로**. 논문 §3.2.2는 gate를 넣을 때 FFN 폭을 줄여 파라미터를 맞춘다고 함 | elementwise는 +0.43% 파라미터(5461이 정확히 맞는 값), headwise는 줄이지 않아 +0.05%. 둘 다 작은 차이이나 "같은 파라미터" 서술은 근사 |
| D6 | **QK norm 사용**(`use_qk_norm: true`, query·key에 헤드별 RMSNorm). 논문 본문에는 QK norm 언급이 없음. gate 점수는 QK norm을 거치지 않음 | sink와 massive activation에 QK norm이 영향을 줄 수 있는데(논문이 통제 변수로 다루지 않음) 공개 모델은 QK norm 포함. 논문 결과가 QK norm 없는 구조에서 재현되는지는 불명 |
| D7 | gate의 sigmoid는 **어텐션 출력의 dtype(bf16 가능)** 에서 계산. softmax만 fp32로 올림 | 추론 수치에 영향 가능성은 작음. 학습은 코드가 없어 확인 불가 |
| D8 | gate 점수용 열의 **초기화 코드가 없음**(`_init_weights`는 모든 Linear에 정규분포 std=initializer_range). 학습 코드가 없으므로 논문 실험이 같은 초기화인지 알 수 없음. 정규분포 0 근처 초기화면 sigmoid ≈ 0.5로 시작 | 학습 안정성 주장(A5)의 재현에는 초기화가 중요할 수 있음. 05 A1에서 직접 시험 |

## 3. Qwen3-Next 구현과의 대조 (채택 확인)

Hugging Face transformers의 `modular_qwen3_next.py`(GitHub contents API로 읽음)에서 attention 층은 `torch.chunk`로 q_proj 출력을 query와 gate로 쪼개고 `attn_output = attn_output * torch.sigmoid(gate)`를 SDPA 뒤에 적용합니다(약 127–158줄). 즉 **elementwise형이 같은 위치(G1), 같은 sigmoid, 같은 q_proj 융합 방식**으로 들어 있습니다. 그리고 `Qwen3-Next-80B-A3B-Instruct` config는 48층 중 `full_attention_interval=4`로 4층당 1층만 이 softmax attention이고 나머지는 Gated DeltaNet입니다(head_dim 256, 헤드 16, KV 헤드 2). 이는 "gate가 들어간 softmax attention"이 하이브리드 안의 일부 층이라는 뜻이어서, 논문의 sink 소멸 효과가 전체 모델 안정성에 얼마나 기여했는지는 공개 자료로 분리되지 않습니다. 코드·config로 확인한 사실과 README의 "integrated"라는 서술만 인용 가능합니다.

## 4. 정리

- 코드가 논문 식과 다르게 구현한 곳은 없습니다. 다만 공개된 것은 가장 작은 두 변형의 추론 구현이고, 논문의 핵심 분석(표 1·3·4의 나머지 변형, 측정, 학습)은 코드로 검증할 수 없습니다(D1, D2).
