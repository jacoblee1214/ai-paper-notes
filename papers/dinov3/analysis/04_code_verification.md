# 04. 코드 대조와 주장 검증

공식 코드 `facebookresearch/dinov3` 커밋 `6876159a11b4df116f30f667f8c9888617df0751`(2026-07-15)을 `repo/`에 `--depth 1`로 clone해 **정적으로만** 읽었습니다(실행, 설치, 가중치 다운로드 없음. 2026-12-28에 설정 스케줄 함수를 numpy로 옮겨 펼쳐 본 결과는 §2 끝). 대조한 파일: `dinov3/loss/gram_loss.py`, `dinov3/train/ssl_meta_arch.py`, `dinov3/train/train.py`, `dinov3/configs/ssl_default_config.yaml`, `dinov3/configs/train/dinov3_vit7b16_{pretrain,gram_anchor,high_res_adapt}.yaml`, `dinov3/hub/backbones.py`, `dinov3/models/vision_transformer.py`, `dinov3/layers/ffn_layers.py`.

## 1. 일치하는 항목

| 항목 | 논문 | 코드 | 근거 |
|---|---|---|---|
| 모델 구조 | 표 2: 4096, 40 블록, 헤드 32, FFN 8192, register 4, RoPE | `vit_7b`: 4096, 40, 32, `ffn_ratio=3`, `swiglu64`, `n_storage_tokens=4`, `pos_embed_type=rope` | 매개변수 6716.1M이 그림 16a와 일치(`03` §1) |
| 학습률 | 0.0004 | `peak: 5e-5` × `4·sqrt(4096/1024)` = 4e-4 (`train.py`의 `sqrt_wrt_1024`) | 스케일 규칙 뒤의 값입니다 |
| 학습률 워밍업, 가중치 감쇠, 층별 감쇠, drop path | 100k, 0.04, 0.98, 0.4 | `warmup_epochs: 100`(에폭 = 1000 스텝), 0.04, 0.98, 0.4 | |
| Koleo 가중 | 0.1 | `koleo_loss_weight: 0.1` | |
| iBOT 마스크 | 비율 [0.1, 0.5], 확률 50% | `mask_ratio_min_max`, `mask_sample_probability: 0.5` | |
| 중심화 | Sinkhorn-Knopp | `centering: sinkhorn_knopp` | |
| 크롭 | 전역 256 ×2, 지역 112 ×8 | `crops` 항목 | |
| Gram 가중 | `w_Gram = 2` | `loss_weight_schedule`의 `end: 2.0` | 아래 D3 |
| Gram 교사 갱신 | 10k 스텝마다, 최대 3회 | `update_frequency: 10000`, `max_updates: 3`, `it_first_update: 1010000` | |
| 고해상도 적응 혼합 | (512,112,768) 0.3, (768,112,1152) 0.3, (768,168,1152) 0.3, (768,224,1152) 0.05, (768,336,1152) 0.05 | `high_res_adapt.yaml`의 `global_local_crop_pairs_ratios` 포함 5쌍이 같음 | |
| 고해상도 Gram 교사 | 2배 입력 후 bicubic 축소 | `gram_teacher_crops_size: 512`(256의 2배), `global_teacher_resize_method: bicubic` | |
| 증류 | 7B 고정 교사, Gram 없음 | `distillation`, `multidistillation` 설정, `dinov3_vitl16_lvd1689m_distilled.yaml` | |

## 2. 차이 D1–D11

| ID | 논문 | 코드 | 영향 |
|---|---|---|---|
| **D1** | 식 2: `‖X_S X_Sᵀ − X_G X_Gᵀ‖_F²`(제곱 합) | `GramLoss`는 `torch.nn.MSELoss()`로 **평균** | 척도가 `P²`배 다릅니다. P = 256이면 65,536배. 그림 7c의 y 축(약 1e-2)은 평균 척도입니다(`03` §4). 식 2를 그대로 구현하면 `w_Gram = 2`가 맞지 않습니다 |
| D2 | 옵션 없음 | `remove_neg`, `remove_only_teacher_neg`(음수 유사도를 0으로 자름), `tokens_used`(all, masked, unmasked), `img_level`(이미지별 또는 배치 전체 Gram) | 공개 설정은 모두 끔(`remove_neg: false`), `tokens_used: all`, `img_level: true`로 논문 서술과 같습니다. 그러나 논문이 보고하지 않은 변형 옵션이 코드에 있어 시도했을 가능성이 있습니다 |
| D3 | `w_Gram = 2`(정련 단계) | Gram 단계 YAML은 `start 0, peak 0, end 2.0, warmup_epochs 1000, cosine_epochs 1`이고 `linear_warmup_cosine_decay`(`cosine_lr_scheduler.py`)를 읽으면 **1M 스텝 동안 0, 이어 1000 스텝 코사인으로 2.0까지 올라간 뒤 상수 2.0**입니다. 전체 길이는 `epochs: 1200` = 1.2M 스텝. **고해상도 적응 YAML은 상수 1.5** | 고해상도 단계의 가중 1.5는 논문에 없습니다. Gram 단계가 1.2M까지(Gram 교사는 1.01M, 1.02M, 1.03M에 갱신 뒤 고정)라는 길이도 논문에 없습니다(그림 7c는 1M–1.05M 이후를 보임) |
| D4 | 교사 EMA 0.999(부록 C) | 본 학습 YAML `momentum: 0.994`. Gram 단계와 고해상도 단계 YAML은 0.999 | 부록 C의 값은 Gram 단계 이후의 값과 일치하고 본 학습 1M 스텝 YAML과는 다릅니다. 어느 쪽이 실제 학습에 쓰였는지 코드만으로는 알 수 없습니다 |
| D5 | 고해상도 적응 10k 스텝(§5.1) | `high_res_adapt.yaml`: `epochs: 30`(30k 스텝), 학습률은 `start 0, peak 0, end 1.25e-5, cosine_epochs 10`이라 함수 정의상 10k 스텝 동안 0에서 1.25e-5로 오른 뒤 20k 스텝 상수 | 10k는 학습률 상승 구간과 맞고 전체 길이는 30k입니다. 논문의 "10k 추가 스텝"과 어긋날 수 있습니다 |
| D6 | Gram 단계 학습률 미기재 | `peak: 3e-5`(본 학습 5e-5), 스케일 후 약 2.4e-4 | 본 학습보다 낮은 학습률로 정련한다는 사실이 논문에 없습니다 |
| D7 | 첫 Gram 교사는 초기 교사 체크포인트(200k 등) | `gram.ckpt: ignore`(자리 표시), `it_load_ema_teacher: -1` | 설정만으로는 재현에 필요한 200k 교사를 얻을 수 없습니다. 공개 가중치 목록에 중간 체크포인트가 있는지는 확인하지 않았습니다 |
| D8 | Gram 교사 출력을 bicubic으로 줄임 | `antialias: false`, `align_corners=False`, 교사 입력은 `gram_teacher_no_distortions: true`(색 변형 없음) | 안티에일리어싱이 없으므로 2배 축소는 보간 4점만 쓰는 정도입니다. 논문의 "더 매끄러운 특징" 설명에는 영향이 있을 수 있으나 시험하지 않음. 교사 입력이 왜곡 없는 크롭이라는 점은 논문에 없습니다 |
| D9 | 식 3의 `w_D`, `w_DK` 값 없음 | `reweight_dino_local_loss: true`, 지역 DINO 손실 가중이 1에서 0.5로(Gram 단계), 고해상도 단계 0.5 | 식 3의 `w_D`가 이 값인지 확인하지 않았으나 DINO 항이 정련 단계에서 줄어드는 것으로 읽힙니다 |
| D10 | 7B는 register 4, 모든 크기에 같은 구조처럼 서술 | S, B, L은 MLP FFN(비율 4), S+와 H+는 SwiGLU(비율 6), 7B만 `qkv_bias: false` | 표 14의 크기 간 비교는 FFN 종류가 섞인 계열입니다. 논문은 S+, H+를 "custom"이라고만 부릅니다 |
| D11 | LVD-1689M 큐레이션 파이프라인 | 저장소에 k-means·큐레이션 코드가 없음(`kmeans`, `curation` 검색 결과 없음) | 데이터 구성(§3.1, 표 1)은 코드로 검증할 수 없습니다 |

**스케줄 함수를 펼친 결과(R 실행으로 확인, 2026-12-28, `r5_schedules.py`, 공식 코드는 실행하지 않고 `linear_warmup_cosine_decay`를 numpy로 옮김).** D3: Gram 가중은 스텝 0–1,000,000에서 정확히 0이고 1,000,001에서 4.9e-6, 1,000,250에서 0.293, 1,000,500에서 1.002, 1,000,999에서 2.0이 되며 이후 1.2M(마지막 스텝 1,199,999)까지 상수 2.0입니다(2.0인 스텝 199,003개). 지역 DINO 손실 가중도 같은 1,000스텝 동안 1에서 0.5로 내려와 1,200,000까지 0.5입니다. Gram 교사는 학습 코드 조건(`(it+1) ≥ 1,010,000`이고 10,000의 배수, 최대 3번)대로 1,010,000, 1,020,000, 1,030,000에서 갱신됩니다. 즉 Gram 가중이 2.0에 이른 뒤 약 9,000스텝은 처음 교사가 쓰입니다. D5: 고해상도 적응 학습률은 선형이 아니라 코사인 모양으로 10,000스텝 동안 0에서 1.25e-5로 오릅니다(스텝 1,000에서 최종값의 2.4%, 5,000에서 50.0%, 9,979부터 1.25e-5와 같음). 이후 20,000스텝은 상수이고 전체는 30,000스텝이며, Gram 가중 1.5와 지역 DINO 가중 0.5는 30,000스텝 내내 상수입니다. 학습률 값은 배치 크기에 따른 스케일링(`scaling_rule`) 전의 설정값입니다.

## 3. 주장 검증 C1–C8

| ID | 주장 | 위치 | 결과 |
|---|---|---|---|
| C1 | 동결 7B가 밀집 선형 프로브에서 모든 비교 모델을 앞선다 | 표 3 | **표 재계산 일치.** 단 크기가 다르고(7B 대 g/G) 단일 실행. 향상 6.4점 중 5.4점은 Gram 단계(`03` §6) |
| C2 | Gram anchoring이 밀집 특징 열화를 막고 전역 성능을 유지한다 | §4, 그림 7–9 | **방향은 지지.** 열화는 그림에서 읽은 값으로 2.7–3.3점, 복구와 초과 향상은 단일 실행. 전역 변화는 표본 오차 안. 원인 가설(전역 손실 지배)은 직접 시험되지 않음 |
| C3 | 고해상도 Gram 교사가 ADE20k를 +2 올린다 | 그림 9b | **산술 일치**(+2.1). 단일 실행이고 구간 없음 |
| C4 | 증류 ViT-L이 7B 교사에 근접한다 | §1, 그림 16b, 표 14 | **지표에 따라 다름.** ADE20k −1.0, IN-ReAL −0.2는 근접. ObjectNet −4.2, IN-R −3.0, NYU 14% 열위. 일부 지표(Oxford-H, SPair)는 L이 앞섬(`03` §7) |
| C5 | 동결 백본 위 시스템이 SOTA | 표 10–12 | **차이가 작음.** COCO +0.1–0.2 mAP, ADE20k 단일 스케일 +0.1–0.6, TTA 동률. 시드 없음. 다른 방법은 백본 미세 조정 |
| C6 | 위성 모델이 15개 중 12개 과제에서 최고 | §8.3, 표 18, 19 | **12/15 맞음.** 그 중 마진 0.1–0.6점이 4개 |
| C7 | 본문 서술의 숫자 | §6 | 31개 중 28개 일치, 3개 불일치(Cityscapes 2.7, NAVI −6.3, CorLoc 5.0) |
| C8 | 7B 학습 47 MWh, 18 tCO2eq | 표 20 | **일치.** GPU 시간이 FP8을 가정해야 성립하는 유효 처리량(801 TFLOP/s/GPU)을 뜻함 |

## 4. 한계
- 코드를 실행하지 않았으므로 설정 값이 실제 학습에 쓰였는지, 스케줄 함수가 어떻게 해석되는지는 정적 읽기의 추정입니다.
- 가중치가 신청 양식을 거쳐야 해서 어느 체크포인트가 공개되는지 확인하지 않았습니다.
- 평가 코드(`dinov3/eval/`)가 있으나 표 3, 7을 재현하려면 가중치와 데이터셋이 필요해 하지 않았습니다.
