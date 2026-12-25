# 04. 논문 대 코드 대조 (차이 D1–D9)와 주장 판정 (C1–C8)

대상:
- **공식 저장소 `NVlabs/EAGLE`**(Apache-2.0) 커밋 `06edcff802dbdd167d196c7a1c5b44929e07d951`. 전체 88.8 MB(파일 603개, 최대 파일 112 KB)라 `Eagle2_5/`와 `Eagle/`만 sparse checkout했습니다(4.2 MB).
- **HF 모델 `nvidia/Eagle2-9B`, `Eagle2-1B`, `Eagle2-2B`**의 `config.json`, `modeling_eagle_chat.py`, `multi_backbone_channel_concatenation_encoder.py`, `convnext_encoder.py`, `siglip_vision_tower.py`, `demo.py`, `README.md`만 받았습니다. 가중치(9B 17.9 GB)는 받지 않았습니다.
- **정적으로 읽기만 했고 실행·설치는 하지 않았습니다.** 격자 선택 규칙은 공개 코드를 읽고 `arith.py`에 다시 구현했습니다.

## 1. 차이 목록

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 이 논문의 레시피: Qwen2.5-7B + SigLIP/ConvNeXt, 단계 1(ALLaVA 1.2M) → 1.5(21.6M) → 2(4.6M), 단계 2 학습률 {2,4}e-5(표 4). 부록 B: "증강 데이터 정보는 나중에 제공" | 저장소의 `Eagle2_5/`는 **Eagle 2.5** 코드입니다. 학습 스크립트(`train_stage1.sh`, `train_stage2.sh`)는 `Qwen/Qwen3-8B` + `siglip2-so400m-patch14-448`, 학습률 2e-5(두 단계 모두)입니다. 단계 1.5 스크립트가 없고, `document/2.preparing_playground.md`는 데이터 형식 예시(1개 출처)만 있습니다. 21.6M·4.6M 혼합 목록, 증강 데이터, 내부 데이터(Arxiv2Markdown, Textbooks-QA)는 없습니다. `Eagle2.pdf`는 LFS 포인터 파일(논문 사본)입니다 | **큼.** 표 5·6의 절제를 코드로 재현할 수 없고 논문의 핵심 기여("데이터 전략을 공개")는 이름과 규모 표(부록 B)에 그칩니다. 코드는 Eagle 2.5로 대조 대상이 아님 |
| D2 | §2.4: "이미지 타일링은 InternVL-1.5를 따른다", 격자 {i×j ≤ 12} | HF `Eagle2-9B/demo.py`(`find_closest_aspect_ratio`)와 저장소 `eaglevl/train/dataset.py`의 `_v2`는 **비율과 면적을 함께 보는 규칙**(`min(면적비, 0.6)×min(t/ar, ar/t)` 최대)입니다. 저장소에는 InternVL식 비율-only 함수(`find_closest_aspect_ratio`)도 있고, 어느 쪽이 Eagle 2 학습에 쓰였는지는 저장소로 알 수 없습니다 | 중간. 2480×3508(A4 300dpi) 문서가 2×3(1,792토큰)이 아니라 3×4(3,328토큰)가 됩니다. 문서·OCR 벤치마크 점수는 이 규칙에 의존할 수 있음(`03` §1.1) |
| D3 | 표 4: 토큰 (i×j+1)×256 | `demo.py`: `if use_thumbnail and len(processed_images) != 1`. **타일이 1개면 썸네일을 붙이지 않아 256토큰** | 작음. 식으로 (1,1)을 읽으면 512 |
| D4 | §2.4: ConvNeXt 입력 512×512, SigLIP 448×448 | 일치. 다만 타일은 448로 잘리므로 **ConvNeXt 쪽은 `F.interpolate(bilinear)`로 512로 키운 입력을 받음**(`multi_backbone_channel_concatenation_encoder.py`, `moe_version_type='convnext_512_siglip_448'`). 논문은 보간을 적지 않음 | 작음. MoVE의 이득을 "더 높은 해상도"로 읽으면 틀림 |
| D5 | §2.4: "채널 방향으로 이어 붙인 뒤 MLP 한 층으로 LLM에 정렬" | `mlp1 = LayerNorm(7,680) → Linear(7,680→3,584) → GELU → Linear(3,584→3,584)`. 입력 7,680 = ConvNeXt 3,072 + SigLIP 1,152×4. 이 구성의 연결기는 40.39M이고 표 4는 40.0M | 작음. "MLP 한 층"이 아니라 2층(LayerNorm 포함). 40.4M 대 40.0M은 표기 반올림 차이로 보임 |
| D6 | 그림 10: 전체 샘플을 내림차순 정렬한 뒤 최소 묶음 수(⌈합/L⌉)로 시작해 가장 덜 찬 묶음에 넣음 | `eaglevl/patch/train_sampler_patch.py`의 온라인 패킹: 4,000샘플 단위(`megabatch_size=4000`) 안에서 내림차순 정렬, 힙으로 최소 적재 묶음에 넣고 안 들어가면 새 묶음, **초기 묶음 수에 +20 여유**, 샘플을 P=32개 덩어리로 나눠 순서대로 처리. Eagle 2.5 코드 | 작음. 같은 계열의 알고리즘(LPT형)이지만 범위(메가배치)와 여유 묶음이 다름. 논문 표 N의 설정이 어느 쪽인지 코드로 확인 불가 |
| D7 | 본문·표 4: 9B 가중치로 평가 | 9B 모델링 파일은 `transformers` 4.37.2–4.39.2만 허용(`assert version_cmp`)하고 README가 "최신 transformers는 호환되지 않는다"고 명시. 1B·2B는 `Eagle2_5_VLForConditionalGeneration`(transformers 4.51)로 **다시 올려져** 9B와 구조 클래스가 다름 | 중간. 재현·적용 시 환경 고정 필요. 9B만 ConvNeXt가 있어 같은 코드 경로가 아님 |
| D8 | 표 7의 Qwen2-VL-7B 행 | 9B 모델 카드의 같은 행은 InfoVQA 74.3, OCRBench 845, MMStar 60.7은 같고 **DocVQA 94.5, MMBench-1.1 79.4, HallB 50.6, AI2D 결측**으로 표 7(94.6, 81.0, 50.5, 83.0)과 다름 | 작음(`03` §4.3). 모델 카드의 Eagle2-9B 13개 값은 표 7과 모두 같음(DocVQA 92.6, ChartQA 86.4, InfoVQA 77.2, TextVQA 83.0, OCRBench 868, MMStar 62.6, RWQA 69.3, AI2D 83.9, MMMU 56.1, MMB 80.6, MMVet 62.2, HallB 49.3, MathVista 63.8) |
| D9 | 논문에는 라이선스·사용 조건 서술 없음. arXiv 라이선스 CC BY-SA 4.0 | 코드 Apache-2.0, **모델 가중치 CC BY-NC 4.0 또는 NVIDIA 라이선스(연구용, 비상업)**(모델 카드·README) | 적용 시 큼. 이 가중치를 다른 모델의 백본으로 쓰는 경우 사용 조건이 비상업 제한을 따른다고 읽힘 |

## 2. 코드와 일치한 것

- 타일 격자 상한 12, 타일 448, 썸네일 사용(`use_thumbnail: true`), 시각 토큰 256/타일(`downsample_ratio: 0.5`, 격자 32 → 16×16): `config.json`과 `num_image_token = (grid×ratio)²`.
- 9B: Qwen2.5-7B(28층, h=3,584, FFN 18,944, KV 4), SigLIP-So400m(27층, h=1,152) + ConvNeXt-XXL(h=3,072), PixelShuffle은 SigLIP만 적용 후 채널 연결(`pixel_shuffle`, `torch.cat([siglip, convnext])`). 1B·2B: SigLIP만, Qwen2.5-0.5B/1.5B(`config.json`).
- 표 4의 연결기 4.9M(1B)과 9.4M(2B)은 구성에서 계산한 4.94M, 9.45M과 일치(`03` §2.1).
- 최대 길이 16K(모델 카드 "Max Length 16K")는 표 4 단계 2 최대 길이 16,384와 일치.

## 3. 주장 판정 (C1–C8)

| # | 주장(위치) | 판정 | 근거 |
|---|---|---|---|
| C1 | 단계 1.5(21M, 모든 지시 데이터)가 큰 이득(§3.1, 표 5→6) | 방향 확인, 원인 분리 불가 | 평균 +2.7(표 5 끝 대비), Holm 3개 통과(`03` §3.3). 표본을 더 본 효과와 데이터 구성이 섞임(`03` §3.6) |
| C2 | 범주 추가(OCR, 차트·표·OCR QA)가 크게 이득(표 5) | 확인 | 평균 +2.4, +3.7로 표본 오차 위. 단 DocVQA·ChartQA·InfoVQA·TextVQA는 같은 이름의 학습 출처가 있는 분포 안 평가일 수 있음(`03` §5). 같은 단계에서 HallB −6.4(`03` §3.3) |
| C3 | 부분집합 선택·서식·필터·증강·갱신이 점수를 올림(표 6) | 약함 | 단계 하나하나 −0.3~+0.6으로 표본 오차 안. 다섯 단계의 합 +1.5는 표본 오차 위이나 순서·몫 불명, 시드 없음, 시험 분할로 채택(`03` §3.3, §3.5, §5) |
| C4 | 필터링·서식으로 OCRBench +45(§3.1) | 부분 확인 | 표와 일치(798 → 843, 4.5%p, z=2.6). 서식과 필터링이 한 행이라 원인 분리 불가 |
| C5 | CoT 증강이 MathVista에 도움(표 M) | 약함 | CoT 프롬프트 없는 행이 표에 없음, +2.6은 구간 안 또는 경계(`03` §3.8) |
| C6 | MoVE가 14개 중 12개를 올림, OCR·문서·차트에서 큼(표 6) | 부분 확인 | 13열 중 11개, 평균 +1.05. Holm을 통과하는 벤치마크는 InfoVQA뿐. 계산량·파라미터 미통제, 1B·2B에는 절제 없음(`03` §3.7) |
| C7 | 균형 인식 패킹이 탐욕보다 낫다(표 N) | 약함 | 평균 +0.66(z=1.2–1.9), 개별 SD 약 1점, 한 번 실행. 알고리즘은 묶음 총 길이를 균등화하지만 "긴 것·짧은 것이 모두 섞인다"는 보장은 아님(`03` §3.4, §3.9) |
| C8 | 9B가 26B·72B·90B와 대등하고 14개 모두에서 InternVL2-8B·MiniCPM을 앞섬(§3.2) | 부분 확인 | InternVL2-8B는 13/13(오차 밖 6), MiniCPM은 InfoVQA 결측으로 12/12. 72B와는 오차 밖 3승·3패 → "대등". Qwen2-VL-7B 대비는 오차 밖 승 3개이고 기준선 출처에 따라 2개(`03` §4) |

이후 문헌: 이 분석은 후속 논문 본문을 읽지 않았습니다. 이 저장소에서 연결되는 것은 Cambrian-1의 통제 비교가 ConvNeXt 추가의 이득을 같은 방향으로 보였다는 점(`../cambrian1/`), 그리고 160의 LLaVA-OneVision 분석이 지적한 "단계 절제를 본문 안에서 하지 않는다"는 유형을 Eagle 2는 표로 보였지만 한 번 실행이라는 점입니다.
