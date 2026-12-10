# 04. 논문 대 코드 대조 (D1–D8, K1–K8)와 주장 검증 (C1–C12)

공식 코드 `junwankimm/CSFM`을 `repo/`에 얕게 받아(커밋 `0f8f284`, 2026-02-06 "citation", 11 MB) **정적으로만** 읽었습니다. 실행, 설치, 가중치 다운로드는 하지 않았습니다. 코드의 식을 numpy로 옮겨 고정 배열에서 확인한 것은 `code_check.py`입니다. 이 커밋은 논문 v2(2026-05-30)보다 앞서므로(마지막 push는 2026-09-24이나 분석 커밋은 2월), **v2에서 바뀐 서술과 코드가 맞는지는 알 수 없습니다.**

## 1. 코드가 논문과 같은 점 (K)

| # | 항목 | 코드 위치 | 결과 |
|---|---|---|---|
| K1 | 식 9의 VarReg = KL(N(μ,σ²)∥N(μ,1)), 평균 자유 | `regularization_loss.py` `var_only_kld_loss`: −0.5·mean(1+log_var−var) | 일치(`derivation_check.py` D5에서 정의로 유도) |
| K2 | 공동 학습, 목표 속도에 정지 기울기 없음(부록 A.5의 처방) | config `diffusion_loss_detach_ut: false`, `train_t2i.py` L651 | 일치 |
| K3 | X0는 생성기에서 재매개화로 표집, 추론도 같은 표집 1회 | `train_t2i.py` L620–628, `test_t2i.py` L308 | 일치 |
| K4 | 선형 보간 경로, 속도 예측 | config `path_type: Linear`, `prediction: velocity` | 일치 |
| K5 | λ_VarReg = 5, λ_align = 1 | config `kld_loss_weight: 5`, `align_loss_weight: 1.0` | 일치 |
| K6 | 출발 생성기 Perceiver 8층, 12헤드, 은닉 768, 질의 256 | config `text_ve.params`, 구조로 센 파라미터 77.24M(`code_check.py` K2) | 표 5와 일치 |
| K7 | 샘플러 Euler 50 스텝, 평가 FID 50K, ADM 통계 | config `sampler`, README `VIRTUAL_imagenet256_labeled.npz`, `test_t2i.py` `num_samples=50000` | 일치 |
| K8 | AdamW, (0.9, 0.95), lr 2e-4, 배치 1024, DDT 헤드 | config `training`, `NextDiTDH` | 표 6과 일치 |
| K9 | 기준선과 CSFM이 같은 설정 | `fm.yaml`과 `csfm.yaml`의 차이는 `text_ve`, `use_kld_loss`, `use_align_loss` 세 줄뿐 | 비교 공정성의 좋은 신호 |

## 2. 차이와 불명확한 점 (D)

**D1. 공개 config는 출발의 σ를 학습하지 않습니다 (영향 큼).**
`configs/csfm.yaml`의 `text_ve.params`에 `use_variational: true`, `init_logvar: 1.0`이 있으나 `fixed_std: 1.0`도 있습니다. `perceiver.py`는 `fixed_std`가 있으면 σ 헤드를 만들지 않고(`log_var_head = None`, L395–400) 순전파에서 `log_var = full_like(mean, log(1))`을 돌려줍니다(L452–456). 그래서 출발은 **N(μ_φ(C), I)**이고, 이 상수 log_var에 대한 `var_only_kld_loss`는 정확히 0이며 기울기도 없습니다. 논문 식 8과 §4.2("σ²_φ(C)가 0으로 붕괴, VarReg가 막음")와 부록 D("평균과 분산을 별도 헤드로 예측")와 어긋납니다.
- 해석: (a) 공개 config가 논문 실험과 다른 설정이거나, (b) v2 이전 시점에 저자가 σ를 고정하는 설정을 기본값으로 썼을 수 있습니다. 어느 쪽인지 코드만으로 모릅니다. `fixed_std: null`이면 σ 헤드가 켜집니다(`init_logvar` 1.0).
- 의미: 만약 논문 표 1의 VarReg·CSFM 행이 이 config로 나온 것이라면 이득은 **평균만 이동한 출발**에서 나온 것이고, 조건부 내재 분산은 평균 이동에 불변이므로(`03` §2) "내재 분산 감소"로 설명할 수 없습니다. 표 5의 파라미터 수(77M)는 σ 헤드 유무(+0.59M)를 구별하지 못합니다(`code_check.py` K2).
- 저자에게 물을 것: 표 1의 VarReg 행이 `fixed_std: null`로 학습되었는지, 학습된 σ의 값(`textve_std_norm` 로그).

**D2. 정렬 손실이 식 10과 다릅니다.**
config `align_loss_type: normalized_l2`는 `train_t2i.py` L676–680에서 `mu`(표본 X0가 아님)를 `[B,768,16,16]`로 바꿔 `F.normalize(·, dim=-1)`로 **마지막 축(폭 16)** 을 정규화한 뒤 `F.mse_loss`(원소 평균)를 씁니다. 고정 배열에서 이 값은 (2/W)·평균(1 − 행 코사인)과 정확히 같고(1e-12), 채널 축을 정규화한 토큰 코사인(식 10에 가까운 형태)과 다릅니다(`code_check.py` K1). 유효 가중은 단위 코사인 손실의 2/16 = 0.125배입니다(채널 축이라면 2/768). 토큰 코사인 `token_cosine_loss`는 `regularization_loss.py`에 있으나 `train_t2i.py`의 `use_align_loss` 경로가 부르지 않습니다. 따라서 표 1의 "CosSim" 행이 이 `normalized_l2`로 나왔다면 논문 식 10의 서술이 정확하지 않습니다.

**D3. 규제는 원소 평균입니다.** `kld_reduction: mean`이라 λ_VarReg = 5는 S·D = 196,608개 원소의 평균 KL에 곱해집니다. 코드 주석("should be sum but dimension is too high")이 이를 밝힙니다. 식 9는 샘플당 KL 합처럼 읽히므로 λ 척도가 논문 표기와 다릅니다. FM 항도 원소 평균이라 `03` §3.3의 균형 계산(두 항 모두 평균)과는 정합합니다.

**D4. 시간 이동이 논문에 없습니다.** config `time_dist_type: uniform`이지만 `time_dist_shift_dim: 196608`, `time_dist_shift_base: 4096`에서 α = √48 = 6.93을 만들어 t' = αt/(1+(α−1)t)를 학습과 샘플링에 씁니다(`transport.py` L183, `train_t2i.py` L151). 본문 §5와 부록 D에는 없습니다. 기준선과 CSFM이 같이 쓰므로(K9) 비교는 공정하나 시간 분포는 논문 설명보다 데이터 쪽으로 쏠려 있고 이는 내재 분산 가중에도 영향을 줍니다(`03` §3.3).

**D5. 100K 스텝 대 1400 에폭 일정.** config는 1400 에폭 일정(선형 감쇠 40→800 에폭이나 `final_lr = base_lr`이라 실제로 상수)이고 표 1은 100K 스텝(배치 1024로 약 80 에폭)입니다. 표 1은 이 일정을 100K에서 중간 지점으로 평가한 것으로 보이며 최종 수렴 상태의 비교가 아닙니다.

**D6. 재현에 필요한 구성 일부가 없습니다.**
- 있는 것: 백본 3종(LightningDiT, MMDiT, UnifiedNextDiT/DDT), CLIP·Qwen3 텍스트 인코더, AutoGuidance(`--cfg_method ag`), FID·CLIP 점수.
- 없는 것: 1.3B·SigLIP2 설정과 GenEval·DPG 평가 코드(표 3), 파라미터 맞춘 † 설정, 기준선 4종(CrossFlow, CPD, CAR-Flow, C²OT) 구현, 장난감 실험(그림 2, 7–10), 기울기 분산 측정(부록 H), 체크포인트, 문항별 결과. fm.yaml은 `cond_drop_prob: 0.0`이라 표 7의 FM+CFG 행도 이 설정만으로는 만들 수 없습니다(조건 드롭 학습 필요).

**D7. 조건 입력.** 흐름 모델은 `y=clip_pooler_output`과 `context=clip_latents`를 받습니다(`train_t2i.py` L648). 논문의 "C를 v_θ에 넣는다"(식 5, 7)와 일치하고 §2의 명제가 적용되는 설정입니다. 텍스트 인코더는 `openai/clip-vit-large-patch14`(768차원), 최대 길이 77입니다. 논문은 "CLIP"이라고만 씁니다.

**D8. 라이선스 불명확.** 파일 머리말은 "LICENSE file in the root directory"를 가리키지만 저장소 루트에 없고 GitHub 라이선스는 null입니다. HF 캡션 데이터 카드는 MIT입니다. 공식 코드는 이 폴더에 복사하지 않았습니다.

## 3. 주장 검증 (C)

| # | 주장 (위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | FM 손실 = 근사 오차 + 내재 분산 (식 6, 부록 C) | **확인(정확)** | 유리수 정확 일치, 조건부 판본도 일치 (`03` §1) |
| C2 | 학습된 출발이 내재 분산을 줄여 더 깨끗한 감독을 준다 (§4.1, §5.2, 그림 7) | **조건부로만 성립, 수정 필요** | C를 받는 v_θ의 환원 불가능 항은 평균 이동에 불변, 줄어드는 것은 C 없는 추정량(`03` §2). D1이면 σ도 고정 |
| C3 | 규제 없이는 출발이 붕괴한다 (§4.2, 표 1 NaN) | **확인(유도)** | σ에 대해 내재 항이 단조라 최소점이 σ=0(`03` §3.2) |
| C4 | VarReg는 μ를 제약하지 않고 표준 KL은 μ를 원점으로 끈다 (§4.2) | **확인(정확)** | ∂KL_var/∂μ = 0, ∂KL_std/∂μ = μ (sympy) |
| C5 | 방향 정렬이 강한 조건 주입에서 필요하다 (§4.3, 표 1, 4) | **크기는 지지, 구현은 식 10과 다름** | 표 1 총 이득의 53.5%, SD 0.10에서도 z=2.2–3.5. 코드는 μ와 마지막 축 정규화(D2). 시드 1개 |
| C6 | 세 백본에서 일관된 개선 (표 1) | **방향 지지, 시드 없음** | FID −18.3%, −10.6%, −19.2%. 가정한 SD 0.06에서 z는 각각 8.0, 4.3, 6.9 |
| C7 | ImageNet 캡션 데이터: 검증 50K 캡션을 생성에 쓴다 (§5, 부록 G) | **확인** | 아래 3.1 |
| C8 | 3.01배 빠른 FID 수렴, 2.48배 CLIP (초록, 그림 5) | **그림 판독, 기준 의존** | FM의 200K 평탄 구간 기준. 100K 지점 기준이면 약 2배(판독) (`03` §4.3) |
| C9 | 선행 출발·결합 방법보다 우수 (표 2) | **방향 지지, 약점 있음** | 모든 지표 최고. 기준선은 저자 재구현, 탐색 예산 불명, CrossFlow VQAScore가 매우 낮음 (`03` §4.2) |
| C10 | 1.3B에서도 일관된 개선 (표 3, 9, 10) | **약함** | GenEval +0.03는 프롬프트 수준 z=1.2, 단일 학습, 문항별 결과 없음 (`03` §4.4) |
| C11 | 추론 비용이 무시할 만하다 (부록 D) | **확인(산술)** | 0.36%(FLOPs), 0.39%(논문 지연) |
| C12 | 이득은 군집이 좋은 표현(RAE-DINOv2)에서 크다 (§5.3, 그림 5·6, 부록 K) | **방향 지지, 원인 미확정** | 그림 5 SD-VAE 대 RAE는 단일 학습이고 t-SNE는 정성적. 부록 K의 CAR-Flow 재현이 일반성을 돕지만 군집성 외의 차이(차원 768 대 4채널, 정규화)를 분리하지 않음 |

### 3.1 C7: 검증 캡션 파일 (받음, 18.2 MB)

`junwann/CSFM-ImageNet1K-Caption`의 `val.jsonl`(18,171,561 바이트)을 `data/`에 받아 확인했습니다(train.jsonl 437.6 MB는 받지 않음).
- 줄 수 50,000, 키 `path`, `id`, `recaption_short`. 1,000개 클래스 × 50장(클래스당 정확히 50). 이미지 경로 50,000개가 모두 서로 다릅니다.
- 캡션 49,999개가 서로 다릅니다(중복 1쌍). 길이는 평균 42.5단어, 중앙값 38, 90분위 66, 99분위 101, 최소 2단어, 최대 119단어입니다.
- 60단어 초과(CLIP 77 토큰 한도에 걸릴 가능성이 높은 길이)가 13.4%, 70단어 초과 8.1%입니다. 흐름 모델의 텍스트 인코더는 `max_length: 77`로 자르므로(`clip.py`) 이 캡션들의 뒷부분은 기준선과 CSFM 모두에게 보이지 않습니다. CLIP 점수 계산도 `truncate=True`입니다.
- 키 이름이 `recaption_short`인데 논문 부록 G는 "상세한 캡션"이라고 씁니다. 짧은 판과 긴 판이 따로 있는지는 train.jsonl을 보지 않아 알 수 없습니다.
- 평가는 50K 검증 캡션 각각에 이미지 1장을 생성하는 설정(`num_samples: 50000`, 시드 0 하나)입니다. FID 기준 통계는 ADM의 ImageNet-256 통계이고 훈련·검증 캡션이 분리되어 있어 유출 위험은 낮습니다.
