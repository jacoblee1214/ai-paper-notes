# 04. 논문 대 코드 대조

모두 **정적으로 읽기만 했습니다.** 코드 실행, 설치, 가중치 다운로드를 하지 않았습니다. 읽은 파일은 `repo/`(gitignore, 합계 약 0.3 MB)에 있습니다.

## 0. 대상과 범위

| 대상 | 판 | 읽은 파일 (크기) | 라이선스 |
|---|---|---|---|
| `QwenLM/Qwen3-VL` | `main` `96588727e44c78b25ba03ea03b8e12f7e64fd0da` (마지막 push 2026-01-30, 별 20,368) | `qwen-vl-utils/src/qwen_vl_utils/vision_process.py`(21 KB), `qwen-vl-finetune/qwenvl/data/rope2d.py`(25 KB), `data_processor.py`(26 KB), `train/train_qwen.py`(7 KB), `train/trainer.py`(19 KB), `train/argument.py`, `scripts/sft_7b.sh`, `evaluation/VideoMME/`의 `infer_*.sh`·`dataset_utils.py`·`run_videomme.py`·`eval_utils.py`·README | Apache-2.0 |
| `huggingface/transformers` `main` | `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (2026-12-24) | `models/qwen3_vl/` `modeling`(64 KB), `processing`, `video_processing`, `configuration`, `vision_utils.py` | Apache-2.0 |
| Hub 설정 | 2026-12-25 조회 | Qwen3-VL 2B/4B/8B/32B/30B-A3B/235B-A22B 및 Qwen2.5-VL 7B/72B `config.json`, `preprocessor_config.json` 등 | 가중치 Apache-2.0(Qwen3-VL 여섯 모델 확인, Qwen2.5-VL-72B는 'other') |

- 읽지 않은 것: `qwen3_vl_moe` 모델 파일(MoE 파라미터는 config 공식으로 세어 Hub 총합과 일치 확인), `cookbooks/`, `docker/`, `eval_utils.py` 중 판정자 부분 이외, 다른 벤치마크 평가 디렉터리(MMMU, MathVision, RealWorldQA, ODinW-13).
- **transformers main은 릴리스(2025-11) 이후 리팩터링되었습니다.** `get_rope_index`의 독스트링이 "Qwen3.5"를 언급하고 `mm_token_type_ids` 인자를 받는 등 Qwen3-VL 릴리스와 같다고 보장되지 않습니다. 그래서 위치 번호 규칙은 공식 저장소의 학습용 `rope2d.py::get_rope_index_3`와 대조했고 둘이 같은 규칙입니다(D4).
- **논문이 서술하는 사전학습·후학습 코드는 공개되어 있지 않습니다.** 공개된 `qwen-vl-finetune`은 사용자 데이터로 SFT하는 도구입니다(D6). 그래서 S0–S3, 제곱근 손실, RL(SAPO), DeepStack 절제는 코드로 검증할 수 없습니다.

## 1. 일치하는 것

| 항목 | 논문 | 코드·config | 판정 |
|---|---|---|---|
| 3모듈 구조 | ViT + MLP 병합기 + LLM (§2) | `Qwen3VLModel`: `visual`(ViT + 병합기 4개), `language_model` | 일치 |
| 병합기 | 2층 MLP, 2×2 → 1토큰 (§2) | `Qwen3VLVisionPatchMerger`: LayerNorm → `linear_fc1`(4h→4h) → GELU → `linear_fc2`(4h→out) | 일치 |
| ViT 크기 | SO-400M 기본, 2B·4B는 Large 300M (§2) | 8B/32B/30B-A3B/235B: 27층 1152, 2B/4B: 24층 1024. 본체 415.9M, 306.2M(`03` §3) | 일치 |
| ViT 위치 | 2D-RoPE + 절대 위치 임베딩 보간 (§2) | `pos_embed` 2304 = 48² 학습 격자를 쌍선형(align_corners) 보간해 더하고 2D rotary 적용 | 일치 |
| DeepStack | 세 수준 ViT 특징, 별도 병합기, LLM 첫 3개 층 은닉 상태에 더함 (§2.2) | `deepstack_visual_indexes` 3개 + `deepstack_merger_list` 3개, 디코더 층 0, 1, 2의 출력 뒤 시각 토큰 위치(`visual_pos_masks`)에 덧셈 | 일치 |
| 타임스탬프 | 시간 패치마다 `<3.0 seconds>` (§2.3) | `replace_video_token`: 묶음마다 `f"<{t:.1f} seconds>"` + `<vision_start>` + 시각 토큰 + `<vision_end>` | 일치(`.1f`) |
| 규모 이름 | 235B 총 22B 활성 (§2) | LLM 활성 22.19B(config 공식), Hub 총 235.67B | 일치 |
| 파라미터 총합 | (본문에 없음) | 여덟 모델 모두 Hub와 차이 0(`03` §3) | 우리 계산 확인 |
| 라이선스 | 전 모델 Apache-2.0 (결론) | Hub 태그 여섯 모델 | 일치 |

## 2. 차이와 논문에 없는 값 (D1–D12)

| ID | 내용 | 논문 | 코드·config | 영향 |
|---|---|---|---|---|
| **D1** | 패치·토큰 규칙 | 서술 없음 | 패치 16, 병합 2 → 토큰당 32×32 픽셀(Qwen2.5-VL 28×28). `smart_resize`: 32 배수로 반올림, 최대 16,384토큰(`IMAGE_MAX_TOKEN_NUM`), 최소 4. Hub `preprocessor_config.json` longest_edge 16,777,216 | 같은 이미지가 Qwen2.5-VL보다 0.766배 토큰(`03` §2.1). `qwen-vl-utils.fetch_video`의 `image_patch_size` 기본값이 14라 Qwen3-VL에서는 호출자가 16을 넘겨야 함(`run_videomme.py`는 처리기의 `patch_size`를 넘김) |
| **D2** | 인터리브 MRoPE | "t, h, w를 저·고주파에 고르게" (§2.1) | `mrope_section [24,20,20]`, `mrope_interleaved: true`, **θ=5,000,000**(Qwen2.5-VL 1e6). 코드: h는 쌍 1, 4, …, 58, w는 2, 5, …, 59, t는 나머지(0, 3, …, 57과 60–63) | 정확한 균등이 아니고 t가 4쌍 더 받고 모두 저주파 끝. θ 변경은 본문에 없고 인터리브 효과와 혼재(`03` §1) |
| **D3** | DeepStack 세부 | "세 수준", "dedicated mergers" | 층 번호: 27층 ViT는 [8,16,24], 24층 ViT는 [5,11,17]. DeepStack 병합기는 병합 뒤 4h 차원에 LayerNorm(`use_postshuffle_norm=True`), 주 병합기는 h 차원에 LayerNorm. LLM 층 출력 **뒤**에 더함, 덧셈 대상은 시각 토큰 위치뿐 | 파라미터 120M(8B), 시각 토큰당 FLOPs +1.7%(`03` §2.4). 층 번호 선택에 대한 절제 없음 |
| **D4** | 영상 위치·타임스탬프 | 시간 번호가 아니라 텍스트 타임스탬프를 쓴다 (§2.3) | 영상 격자를 프레임 묶음(t=1)마다 쪼개고 `t_index`는 항상 0(+시작 위치). 묶음 뒤 시작 위치 = 시작 + max(격자 높이, 너비). 타임스탬프는 두 프레임 묶음의 시간 평균. 처리기는 **초 형식만** 만듦(논문은 학습에서 초와 HMS 두 형식을 만든다고 서술). 공식 학습용 `rope2d.py::get_rope_index_3`와 transformers main이 같은 규칙 | 영상 시각 토큰의 세 축 번호가 모두 텍스트와 같은 달리는 위치. 번호 폭이 토큰 수의 1/8–1/12(`03` §2.2). HMS 형식 생성 코드는 공개되지 않음. 참고: 같은 파일의 Qwen2.5-VL용 `get_rope_index_25`는 독스트링이 `tokens_per_second`=25를 쓰지만 코드는 `second_per_grid_t * 2`(=2 ID/초) |
| **D5** | 영상 평가 설정 | 프레임 2,048 상한, 영상 토큰 224K 이하, 프레임당 640(VideoMMMU·MMVU 768), 2 fps(Charades 4 fps) (§5.9) | **공식 평가 스크립트 `evaluation/VideoMME/infer_*.sh`: `--fps 2 --max-frames 512 --total-pixels 19267584 --max-pixels 401408 --min-pixels 3584`**(= 24,576×28², 512×28²: Qwen2.5-VL 시절 상한). 32 px 단위로는 총 18,816토큰, 프레임 묶음당 최대 392. `qwen-vl-utils` 기본은 `MODEL_SEQ_LEN`=128,000(총 약 115,200토큰), `FPS_MAX_FRAMES`=768. transformers 영상 처리기 기본 `max_frames`=768 | 공식 스크립트 설정에서 4.3분 이상 영상은 묶음당 66토큰(192×352 px), 총 약 1.7만 토큰으로 논문 설정(묶음당 약 209, 총 약 21만)의 **11.9배 적음**(`03` §2.2). 이 스크립트로 논문의 Video-MME 값(79.2, 71.4 등)이 재현된다고 보장되지 않음 |
| **D6** | 학습 코드 | 제곱근 정규화 토큰 손실(서론), 4단계 사전학습, SAPO RL | 공개 `qwen-vl-finetune`: 손실 재정의 없음(HF Trainer 기본, `IGNORE_INDEX=-100`), 기본 모델이 Qwen2.5-VL-3B, 픽셀 기본값이 28 단위(`max_pixels=28*28*576`), `video_max_frames` 기본 8, 예시 스크립트 `lr=2e-7`·`num_train_epochs=0.5`. `data_flatten`, `tune_mm_vision/mlp/llm` 선택만 있음 | 사전학습·손실·RL은 코드로 검증 불가. 공개 도구는 다운스트림 SFT용(`qwen3vl`, `qwen2.5vl`, `qwen2vl`을 `model_type`으로 분기) |
| **D7** | ViT 구조 변화 | "SigLIP-2 구조를 이어 학습" | LayerNorm + GELU MLP(`gelu_pytorch_tanh`), 어텐션은 이미지·프레임 하나가 구간(`cu_seqlens`), **창 어텐션 없음**, config에 창 키 없음. Qwen2.5-VL은 창 112 px + 전체 4층, RMSNorm·SwiGLU, 32층 1280 | 4,096토큰 이상에서 ViT FLOPs가 Qwen2.5-VL보다 큼(`03` §2.3). 이 변화는 본문에 언급 없음 |
| **D8** | 좌표 체계 | [0,1000] 정규화 (§3.2.4) | 모델·처리기 코드에 없음(데이터·프롬프트 수준) | 코드로 확인 불가. 쿡북(`spatial_understanding.ipynb`)은 읽지 않음 |
| **D9** | 모델 이름과 크기 | "three dense variants (2B/4B/8B/32B)" | 네 개(2B, 4B, 8B, 32B) 설정 존재. 2B와 4B는 입력·출력 임베딩 공유 | 본문 오기 |
| **D10** | 문서·주석 불일치(코드 안) | - | Qwen2.5-VL용 `get_rope_index_25` 독스트링이 `tokens_per_second`=25, 코드는 ×2 | 정보. Qwen2.5-VL 시간 번호 간격을 인용할 때 코드 값(2 ID/초)을 씀 |
| **D11** | 영상 처리기 기본 | - | transformers `Qwen3VLVideoProcessor`의 `cap_pixels_per_frame`은 기본 미설정(프레임당 픽셀 상한을 켜지 않음, 경고 후 v5.22에서 기본 True로 바뀔 예정이라고 주석). 켜지 않으면 프레임 수가 적은 영상이 `longest_edge` 전체를 써서 토큰이 많아짐 | 같은 영상이 `qwen-vl-utils` 경로와 transformers 경로에서 다른 토큰 수를 낼 수 있음. 로봇 파이프라인에서 경로를 고정해야 함 |
| **D12** | 이미지 입력 한도 | (서술 없음) | 이미지 최대 16,384토큰(16.8 MP), 영상 프레임당 최소 128 최대 768토큰(`VIDEO_MIN/MAX_TOKEN_NUM`) | 논문 평가의 프레임당 640(768)과 기본값 768이 다름. D5와 같이 읽을 것 |

## 3. 이 대조가 할 수 없는 것

- **가중치로 확인하지 않았습니다.** 코드가 구조를 정의하지만 학습된 가중치가 실제로 위 규칙(DeepStack 층 번호, 병합기 정규화 등)에 맞는지는 가중치를 받아야 압니다(R).
- **논문 수치의 재현 여부를 모릅니다.** 공식 평가 스크립트의 설정(D5)이 논문의 영상 설정과 다르다는 사실만 확인했습니다. 논문 표의 값을 낸 설정이 어느 쪽인지는 논문이 설명하지 않습니다.
- 평가 디렉터리의 Video-MME 판정에는 규칙 기반 추출이 실패할 때 판정 모델(`gpt-3.5-turbo-0125`, DashScope API)을 쓰는 경로가 있습니다(`eval_instruct.sh`, `eval_utils.py`). 논문 본문은 Video-MME의 판정 방식을 쓰지 않았습니다(VideoMMMU만 모델 판정자라고 서술).
