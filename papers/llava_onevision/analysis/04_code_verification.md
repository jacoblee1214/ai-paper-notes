# 04. 논문 대 코드 대조 (차이 D1–D9)와 주장 판정 (C1–C7)

대상: 공식 저장소 `LLaVA-VL/LLaVA-NeXT`(Apache-2.0) 커밋 `bce12e479bc4dfee2b9c50c88137b01ff51bd483`(sparse checkout: `llava/`, `docs/`, `scripts/train`, `scripts/video`, 10 MB)와 평가 도구 `EvolvingLMMs-Lab/lmms-eval` 커밋 `b328f2b`(과제 yaml과 `models/simple/llava_onevision.py`만). **정적으로 읽기만 했고 실행·설치·가중치 받기는 하지 않았습니다.** 토큰 수는 코드 규칙을 표준 라이브러리로 다시 쓴 것입니다(`token_arith.py`).

## 1. 차이 목록

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 식 (2): L=(a×b+1)T가 τ를 넘으면 crop당 토큰을 τ/(a×b+1)로 보간. 최대 7,290(그림 3) | `llava_arch.py` `anyres_max_9`+`spatial_unpad`: 패딩 영역을 먼저 지우고(`unpad_image`), 격자 면적이 9×27²의 1.1² 배를 넘을 때만 격자 전체를 보간, 행마다 `image_newline` 1개 추가, 기준 이미지 729는 줄이지 않음. 스캔 최대 8,765 | 중간. 최대 토큰이 논문 수치보다 20% 큼(`03` §1.1). 논문은 `image_newline`을 언급하지 않음 |
| D2 | §3.2: "최소 crop 수가 필요한 구성을 고른다" | `select_best_resolution`: 실효 해상도(축소 후 면적과 원본 면적의 작은 쪽)가 최대인 격자, 동률이면 낭비 면적 최소 | 작음. 많은 경우 같은 결과이나 규칙이 다름(최소 crop 수가 목표가 아님) |
| D3 | §3.1: "마지막 Transformer 층 앞뒤 격자 특징을 실험에서 고려" | `SigLipVisionTower.load_model`이 27층 중 마지막 층을 지우고(`del ...layers[-1:]`) head를 `Identity`로 바꿈. 사용 특징은 `hidden_states[-1]`(26층 출력). 설정 `mm_vision_select_layer=-2` | 작음. 최종 선택(끝에서 두 번째 층)이 논문에 적혀 있지 않음. 인코더 학습 가능 파라미터는 26층 397.7M(`03` §2.1) |
| D4 | 부록 C.1: 다중 이미지는 384 정사각에 0 패딩 후 "인코더 뒤에 패딩 토큰을 지운다" | `train.py` `process_image(f, "pad")`: `expand2square`(평균색 패딩, 정규화 후 0). 이미지당 단일 이미지 경로로 729토큰+`image_newline` 1개, 패딩 토큰 제거 코드 없음 | 중간. 12장 = 8,760토큰(논문 8,748, 근접). 패딩을 지운다는 서술은 코드와 다름 |
| D5 | 그림 2: 기준 이미지를 "resize" | `process_anyres_image`: 기준 이미지를 `image.resize((384,384))`로 종횡비 무시 변형(코드 주석 "FIXME: this seems to be a bug that it resizes instead of pad") | 작음. 논문에 종횡비 처리가 적혀 있지 않음 |
| D6 | 표 1·그림 5: OneVision 1.6M, 단일 이미지 3.2M | `scripts/train/single_image.yaml` 추정 3,240,228(일치). `onevision.yaml`은 알려진 파일만 2.02M(단일 1.45M, 다중 311K, 영상 255K) + 이름에 수 없는 4개. 학습 스크립트가 쓰는 yaml 이름(`next_ov_stage_july21.yaml`)은 저장소에 없음. README가 일부 데이터 6개 "미공개"를 명시 | 중간. 공개 OneVision 설정으로 1.6M 혼합을 재구성할 수 없음(`03` §6) |
| D7 | §5·표 1: 배치 0.5B 512, 7B·72B 256 | `finetune_si.sh`/`finetune_ov.sh`: 장치당 배치 1, 누적 2, 전역 배치는 `NUM_GPUS`에 따름(256이려면 128장). 사전학습 스크립트는 장치당 16(512이려면 32장). 두 스크립트가 `PREV_STAGE_CHECKPOINT`를 내부 경로 자리로 둠 | 작음. 논문 값과 모순은 아니나 스크립트만으로 확인 불가 |
| D8 | 부록 C.1: 영상은 프레임당 196, "최대 32프레임" | 학습(`utils.py`): 1 fps로 뽑고 32 초과 때만 32로 균등 표집, `force_sample` 기본값 거짓. 프레임 디렉터리 형식 `shareVideoGPTV`는 `force_sample`이 거짓이면 **10프레임 고정**(코드 주석 "Hard CODE"). 공개 `finetune_ov.sh`는 `force_sample`을 주지 않음(영상 전용 스크립트 `scripts/video/train/*ov_to_video*`는 `--force_sample True`). 평가(lmms-eval): 전체 영상에서 32프레임 균등 | 중간. 학습 영상 255K(ShareGPT4Video)가 프레임 디렉터리 형식이면 10프레임으로 학습됐을 수 있음. OV 데이터의 경로 형식은 확인 못 함(R 후보) |
| D9 | 표 1: 학습률, 에폭 1, 단계별 학습 모듈 | 학습률(1e-5, 2e-6, 1e-3), 에폭 1, `mm_tunable_parts`(1단계 `mm_mlp_adapter`, 이후 인코더+연결기+LLM)는 일치. 코드에만 있는 값: cosine, warmup 0.03, `model_max_length` 8192(1단계)와 32768, `bf16` | 없음(일치). 논문에 없는 설정이 있다는 점만 기록 |

## 2. 코드와 일치한 것

- 연결기: `mlp2x_gelu`, 인코더 `google/siglip-so400m-patch14-384`, 템플릿 `qwen_1_5`(ChatML)(§3.1, 부록 C.2).
- 영상 프레임 풀링: 쌍선형, 27→14(`get_2dPool`), 196토큰/프레임. 주의: 현재 코드의 영상 경로는 `get_2dPool(image_feat)`를 기본 stride 2로 직접 호출합니다. 공개 HF config의 `mm_spatial_pool_stride`는 None이고 lmms-eval이 2로 덮어씁니다.
- 학습 단계 사이 동결 구성, `image_aspect_ratio=anyres_max_9`, 격자 후보 (1×1)…(6×6)(36개, 공개 config의 `image_grid_pinpoints`와 일치).
- `<image>` 토큰의 입력 인덱스 −200(부록 C.2): `llava/constants.py`의 `IMAGE_TOKEN_INDEX = -200`.

## 3. 주장 판정 (C1–C7)

| # | 주장(위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | 세 시나리오 모두 오픈 모델 최고(초록, 표 2–5) | 부분 확인 | 표 내부는 78칸 중 4칸 불일치(`03` §4). 기준선 대부분이 원 논문 값이라 설정 동일성 불명. |
| C2 | 72B가 GPT-4V와 GPT-4o 사이(§6) | 약함 | 13칸 중 7칸. 대화·실세계 벤치마크는 둘 다 아래(`03` §4). SeedBench GPT 칸이 MMVet 복사로 보임 |
| C3 | 이미지에서 영상으로 전이(초록, §7) | 분리 불가 | SI→OV가 영상 9개 중 7B·72B 모두 9/9 향상이나 영상 데이터를 더한 효과와 구분 못 함. NExT-QA는 분포 안(`03` §3.2) |
| C4 | 최대 토큰 수가 시나리오마다 비슷(그림 3) | 수정 | 코드 규칙으로는 단일 8,765·다중 8,760·영상 6,273. 단일≈다중이고 영상이 28% 적음 |
| C5 | OneVision 단계가 단일 이미지 능력을 유지(§6.2, 표 3) | 확인(유지) | 7B·72B에서 SI→OV 평균 +0.9, 0.0으로 표본 오차 안. "향상"이라는 해석은 근거 약함 |
| C6 | 고품질 지식 학습(단계 1.5)이 이득(§4.1·§5) | 검증 불가 | 논문 안에 절제 없음. 블로그 [64]로 위임 |
| C7 | 0.5B→7B 향상이 PerceptionTest에서 0.5점(§6.3) | 반박 | 표 5는 +7.9(OV), +6.3(SI). 문장이 표와 맞지 않음(v1부터) |

이후 문헌: 이 분석은 후속 논문 본문을 읽지 않았고 이 저장소의 분석 폴더만 참조했습니다. `qwen2_vl/`은 같은 계열 벤치마크에서의 비교용 수치를 갖고 있습니다. 후속 직접 비교(LLaVA-Video, LLaVA-OneVision-1.5 등)는 검토하지 않았습니다.
