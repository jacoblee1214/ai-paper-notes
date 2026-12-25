# 04. 논문 대 공식 코드·설정 대조

대조 자료는 모두 정적으로 읽었습니다. 모델, 코드, 평가 스크립트를 실행하지 않았고 가중치도 받지 않았습니다.

| 자료 | 기준 | 위치 |
|---|---|---|
| 공식 저장소 `QwenLM/Qwen2.5-VL` | `9658872` (2026-01-30), sparse checkout(`evaluation/`, `qwen-vl-utils/`, `qwen-vl-finetune/qwenvl/`) | `repo/Qwen2.5-VL/` |
| transformers `models/qwen2_5_vl/` (모델, 설정, 프로세서) | v4.49.0(첫 릴리스)와 main(2026-12-25 시점) | `repo/transformers/{v4.49.0,main}/` |
| transformers `models/qwen2_vl/image_processing_qwen2_vl.py` | v4.49.0 (Qwen2.5-VL이 이 이미지 프로세서를 씀) | `repo/transformers/v4.49.0/` |
| Hub `Qwen/Qwen2.5-VL-{3B,7B,72B}-Instruct`의 `config.json`, `preprocessor_config.json` | 2026-12-25, 파일당 약 1.4 KB, 안전텐서 파라미터 수는 HF API | `repo/hf/` |

## 1. 일치한 것

- **ViT 구조 값.** 32층, 은닉 1280, 헤드 16, 패치 14, 창 112, 전체 어텐션 층 {7, 15, 23, 31}이 세 모델 config에서 논문 표 1과 같습니다. 창 112는 병합 격자 4×4(= 패치 8×8)이고 `get_window_index`의 `vit_merger_window_size = 112 // 2 // 14 = 4`로 확인됩니다.
- **패딩 없는 가장자리 창.** `get_window_index`는 격자를 창 크기의 배수로 -100 패딩해 나눈 뒤 `index_padded != -100`만 남기고 `seqlens`도 유효 토큰 수로 셉니다. 논문 §2.1.1 "112×112보다 작은 영역은 패딩 없이"와 같습니다.
- **병합기.** 인접 4패치(2×2)를 이어 붙여 RMSNorm(`ln_q`) + 2층 MLP로 LLM 차원에 투영합니다(`Qwen2_5_VLPatchMerger`). 논문 §2.1과 같습니다. 병합기 입력은 1280 × 4 = 5,120차원입니다.
- **영상 격자.** `temporal_patch_size = 2`. 연속 2프레임이 3D 패치 하나입니다(§2.1.1). 이미지는 프레임을 복제해 격자 하나가 됩니다.
- **ViT 어텐션 종류.** SwiGLU(`gate_proj`, `up_proj`, `down_proj`), RMSNorm(`Qwen2RMSNorm`)을 씁니다(§2.1.1과 일치).
- **KV 헤드, 헤드 크기.** KV 헤드 2/4/8, 헤드 크기 128이 config와 같습니다(3B: 2048/16 = 128, 7B: 3584/28 = 128, 72B: 8192/64 = 128).
- **총 파라미터.** config로 센 합이 Hub 안전텐서 합과 정확히 같습니다(3B 3,754,622,976, 7B 8,292,166,656, 72B 73,410,777,344, 차이 0, `03` §3).
- **절대 시간 번호 식.** `time_interval = tokens_per_second × second_per_grid_t`, 번호 = `long(arange(t') × time_interval)`, 이미지는 시간 번호 0입니다(v4.49.0 `get_rope_index`와 main의 `get_vision_position_ids`).
- **영상 뒤 텍스트의 위치.** v4.49.0은 `llm_pos_ids_list[-1].max() + 1`, main은 `current_pos = vision_position_ids.max() + 1`로 세 축의 최댓값 + 1에서 이어 갑니다. 즉 Qwen2.5-VL의 두 판은 영상 시간 번호가 큰 경우에도 뒤 텍스트가 영상 번호와 겹치지 않습니다. 같은 분석에서 `../qwen2_vl/`이 지적한 "공간 격자만 보고 시작" 문제는 이 파일에는 없습니다(이 분석에서 확인한 판에 한정, Qwen2-VL 파일은 다시 읽지 않음).

## 2. 차이와 논문에 없는 값 (D1–D10)

**D1. 표 1의 3B LLM 중간 크기가 공개 모델과 다릅니다.** 논문 4,864, Hub `config.json` 11,008. 4,864로 총 파라미터를 세면 24.0억이고 Hub 총합 37.5억과 13.5억(−36%) 어긋납니다. 11,008로 세면 Hub와 정확히 같습니다(`03` §3). 오기로 보이며 모델은 영향이 없습니다.

**D2. 표 1의 ViT 중간 크기.** 논문은 세 크기 모두 3,456. Hub는 72B만 3,456이고 3B와 7B는 3,420입니다. 7B에서 총합이 4,425,984 어긋납니다. 3,420 × 3 = 10,260은 Qwen2-VL의 5,120 × 2 = 10,240과 거의 같은 파라미터입니다(ViT 블록 630.5M 대 631.2M).

**D3. 어휘 크기.** 논문 표 1은 151,646. Hub의 `vocab_size`는 3B 151,936, 7B와 72B 152,064(임베딩 행렬의 크기)입니다. 151,646은 토크나이저가 정의한 토큰 수에 가까운 값으로 보이며 이 분석에서 토크나이저를 열어 보지 않았습니다(미확인). 임베딩 파라미터 수를 인용할 때는 행렬 크기를 써야 합니다.

**D4. 좌표 규약: "실제 크기"는 `smart_resize` 이후의 크기입니다.** 논문 §2.1.2·§2.2.1은 박스와 점을 "입력 이미지의 실제 크기" 기준 절대 좌표로 쓴다고 합니다. 공식 평가 스크립트 `ODinW-13/run_odinw.py`는 기본 경로에서 출력 좌표를 `/ [resized_w, resized_h] × [img_w, img_h]`로 원본에 되돌립니다. 즉 모델이 내는 좌표는 28 배수로 조정된 입력 이미지의 픽셀 좌표이고 `max_pixels` 설정에 따라 같은 이미지에 대한 좌표 값이 달라집니다. `is_rel=1` 환경 변수가 있으면 0–1000 상대 좌표로 바꾸는 분기가 있으며 이는 Qwen3-VL용입니다. 박스를 로봇 좌표로 쓰는 응용에서는 `resized_h/w`를 반드시 보관해야 합니다.

**D5. 해상도 상한·하한이 논문에 없고 설정마다 다릅니다.** 논문은 "28의 배수로"만 씁니다. Hub `preprocessor_config.json`은 `min_pixels = 3,136`, `max_pixels = 12,845,056`(16,384토큰), transformers 이미지 프로세서의 코드 기본값은 `min_pixels = 56²`, `max_pixels = 28² × 1,280`(1,280토큰)입니다. 공식 `qwen-vl-utils`의 최신 판은 `IMAGE_MAX_TOKEN_NUM = 16384`와 `factor`(Qwen3-VL용 32 대응) 인자로 일반화되어 있습니다. 1080p 이미지가 설정에 따라 2,691토큰 또는 1,222토큰이 됩니다(`03` §1.1). 논문의 어느 수치가 어느 상한으로 평가되었는지 알 수 없습니다.

**D6. 창 어텐션의 "전체 어텐션" 층이 프레임 단위로 끊깁니다(논문에 없음).** `cu_seqlens = repeat_interleave(h × w, t).cumsum`이 격자 t마다 끊습니다. 전체 4층의 어텐션 범위는 "이미지 전체"가 아니라 "격자 하나(프레임 2개를 합친 패치 격자)"입니다. 영상의 프레임 사이 정보는 3D 합성곱과 LLM에서만 섞입니다. 논문 §2.1.1은 이를 쓰지 않았습니다.

**D7. 절대 시간 MRoPE의 구현 값은 논문에 없습니다.** 논문은 "시간 번호를 절대 시간에 맞춤"이라고만 씁니다. 구현은 `tokens_per_second = 2`(세 모델 config의 `vision_config`), `second_per_grid_t = temporal_patch_size / fps`(`Qwen2_5_VLProcessor`가 `fps`를 받아 계산, 기본 2.0)이고, 번호 = `long(i × second_per_grid_t × 2)`로 정수 절단합니다. 결과적으로 시간 해상도는 0.5초이고 실효 fps가 4를 넘으면 인접 격자가 같은 번호를 받습니다(`03` §1.3). 공식 학습 코드 `rope2d.py`는 `* 2`를 하드코딩해(transformers의 `tokens_per_second`와 같은 값) 값이 같지만 config를 바꾸면 둘이 갈립니다. transformers의 `get_rope_index` docstring은 `tokens_per_second = 25`, 간격 50의 예를 들어 config 값(2)과 맞지 않습니다. 또 `rope2d.py`의 docstring이 "Qwen3VL은 절대 시간 번호가 아니라 타임스탬프를 쓴다"고 밝힙니다.

**D8. 공식 평가 스크립트는 Qwen3-VL용이며 논문 수치의 설정이 아닙니다.** `evaluation/`에는 5개 벤치마크(MathVision, MMMU, ODinW-13, RealWorldQA, VideoMME)만 있고 모든 `infer_*.sh`가 `--model-path /path/to/Qwen3-VL-Instruct`, `--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`, `--max-new-tokens 32768`을 씁니다(think 변형 포함). VideoMME는 `--fps 2 --max-frames 512 --total-pixels 19267584`입니다. 19,267,584 = 24,576 × 28²은 논문의 영상 토큰 상한(24,576)과 정확히 같지만 프레임 상한은 512이고 논문은 768입니다. 논문 표 3·5·6·7·8·9의 나머지 벤치마크(RefCOCO, CountBench, ScreenSpot, OSWorld 등)에 대한 평가 코드와 설정은 저장소에 없습니다.

**D9. `qwen-vl-utils`와 README가 Qwen3-VL 기준으로 갱신되었습니다.** 최상위 README는 "Qwen3-VL"이고 `README.md`의 영상 설정 예시는 `total_pixels = 20480 × 32 × 32`, 권장 상한 `24576 × 32 × 32`로 32 px 단위를 씁니다(Qwen3-VL). 같은 숫자 24,576이 Qwen2.5-VL(28 px 단위, 논문 영상 상한)과 Qwen3-VL(32 px 단위, README 권장 상한)에서 다른 픽셀 예산을 뜻합니다. 두 문서를 섞어 인용하면 안 됩니다.

**D10. transformers main이 v4.49.0과 구조가 다릅니다.** main의 `modeling_qwen2_5_vl.py`는 65 KB로 v4.49.0(104 KB)보다 작고 창 인덱스 등이 공용 헬퍼(`get_vision_window_index`, `get_vision_attention_seqlens`)로 옮겨졌습니다. `get_vision_position_ids` 안에 "이미지에는 시간 간격을 적용하지 않는다(#45325 수정)"는 주석과 분기(`modality_type == 2`일 때만 `tokens_per_second` 적용)가 있습니다. 이미지의 시간 격자는 1이라 번호 0이므로 결과는 같지만, 이 분기가 필요했던 판이 있었다는 뜻이므로 transformers 판에 따라 영상·이미지 혼합 입력의 번호가 달랐을 수 있습니다(이 분석에서 중간 판을 확인하지 않음).

## 3. 구조 요약 (config)

| | 3B | 7B | 72B |
|---|---|---|---|
| LLM 은닉 / 층 / 헤드 / KV 헤드 | 2,048 / 36 / 16 / 2 | 3,584 / 28 / 28 / 4 | 8,192 / 80 / 64 / 8 |
| LLM 중간 크기 | 11,008 | 18,944 | 29,568 |
| 임베딩 연결(tie) | 예 | 아니오 | 아니오 |
| 어휘(행렬) | 151,936 | 152,064 | 152,064 |
| ViT 중간 크기 | 3,420 | 3,420 | 3,456 |
| 병합기 출력 | 2,048 | 3,584 | 8,192 |
| `max_position_embeddings` | 128,000 | 128,000 | 128,000 |
| `mrope_section` | [16, 24, 24] | [16, 24, 24] | [16, 24, 24] |
| `tokens_per_second`, `temporal_patch_size` | 2, 2 | 2, 2 | 2, 2 |

- 헤드 크기 128로 `mrope_section [16, 24, 24]` 합 64 = 헤드 크기의 절반입니다(`../qwen2_vl/` `04` D1과 같은 분할이고 논문에는 없음).
- LLM 최대 위치 128,000, 학습 시퀀스 길이 최대 32,768(표 2). 128K까지의 길이 외삽은 이 보고서에서 평가하지 않았습니다(영상 상한 24,576).

## 4. 구현 가능성 (이 맥, 24 GB, MPS)

| 작업 | 판정 | 근거 |
|---|---|---|
| 토큰 수, 창 어텐션 FLOPs, 시간 번호, 파라미터 산술 | 완료 | `analysis/token_arith.py`, `window_attn.py`, `03` §1–3 |
| 표 3–9 구간 점검 | 완료 | `analysis/bench_stats.py`, `03` §4 |
| 3B 추론 (bf16 약 7.5 GB) | 조건부 (다운로드·설치 승인 후, 하지 않음) | Hub 안전텐서 총 파라미터 3.75B, MPS 호환 미확인 |
| 7B 추론 (약 16.6 GB) | 24 GB에서 빠듯함, 시각 토큰 수천 개를 더하면 어려움 | 안전텐서 8.29B |
| 72B (약 147 GB) | 불가 | |
| 표 3–9의 벤치마크 재현, 창 어텐션 절제, 절대 시간 절제 | 불가 | GPU, 학습, 벤치마크 데이터 |

## 5. 주장 검증 (C1–C13)

주장 판정 C1–C13은 `03_analysis.md` §5의 표에 있습니다. 이 문서의 D1–D10은 주로 C4(표 1), C3(좌표·시간), C13(평가 설정)의 근거입니다.
