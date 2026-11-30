# 04. 논문 대 공식 코드, 주장 검증

분석일 2026-11-30. 코드는 `facebookresearch/dinov2` 커밋 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`(2026-06-03, Apache-2.0, `repo/`에 `--depth 1` clone 6.9 MB)를 **정적으로만** 읽었습니다. 실행, 설치, 가중치 다운로드는 하지 않았습니다. 논문 v2는 register 구현을 본문에 몇 줄로만 서술하므로 대조는 코드가 채우는 빈칸 위주입니다.

## 1. 구현 대응 (M)

| 번호 | 논문 | 코드 | 일치 |
|---|---|---|---|
| M1 | 패치 임베딩 뒤에 학습 가능한 N개 토큰 추가 (§2.2) | `models/vision_transformer.py`의 `register_tokens = nn.Parameter(zeros(1, N, embed_dim))`, `prepare_tokens_with_masks`에서 `[CLS]`, registers, 패치 순으로 concat | 일치 |
| M2 | 기본 N = 4 (§3.2) | `hub/backbones.py`의 `*_reg` 함수가 `num_register_tokens=4`, `configs/eval/*_reg4_pretrain.yaml` | 일치(기본값 0) |
| M3 | 출력에서 버리고 `[CLS]`와 패치만 사용 (그림 6) | `forward_features`가 `x_norm_clstoken`, `x_norm_regtokens`, `x_norm_patchtokens`를 따로 반환. `get_intermediate_layers`는 `out[:, 1 + num_register_tokens:]`로 패치만 반환. 학습 손실(`loss/*`, `train/*`)에는 `regtokens`를 쓰는 곳이 없음(`grep`) | 일치 |
| M4 | 학습 가능, `[CLS]`와 유사 | 초기화 `normal(std=1e-6)`가 `cls_token`과 같음, `param_groups.py`에서 layer 0 취급(lr 감쇠), weight decay 배율 1.0(`.bias`·norm이 아니므로) | 논문에 없음, 코드로 확인 |

## 2. 논문과 다른 점 (D)

| 번호 | 내용 | 영향 |
|---|---|---|
| D1 | **위치 임베딩이 registers에 없다.** `x = x + interpolate_pos_encoding(x, w, h)`를 `[CLS]`+패치에만 더한 **뒤에** registers를 concat한다. 논문은 위치와 순서를 쓰지 않는다. 시퀀스 위치는 `[CLS]` 바로 뒤, 패치 앞이다(그림 6은 `[CLS]` 옆에 그림). | register는 위치 정보가 없는 토큰으로 학습됨. 논문의 재현 지침에 필요한 정보 |
| D2 | **초기화와 정규화.** std 1e-6 정규 초기화는 논문에 없다. 최종 LayerNorm을 거친 `x_norm_regtokens`가 반환된다. | register 노름이 정규화 뒤 값이라는 뜻. 논문 그림 15의 레지스터 노름이 정규화 전인지 후인지 본문에 없음 |
| D3 | **"출력은 쓰지 않는다"가 완전하지는 않다.** DINOv2 코드의 `hub/text/dinov2_wrapper.py`(dino.txt용)는 `x_norm_regtokens`를 `x_storage_tokens`로 바꿔 반환한다. 학습 손실에는 쓰지 않지만 하류(텍스트 정렬)에서 쓸 수 있게 열어 둠. | 논문 서술은 DINOv2 기본 경로(손실·밀집 평가)에서만 맞음. 이 부분은 "출력으로 쓰지 않는다"의 예외 |
| D4 | **antialias와 오프셋이 register 모델에서만 켜진다.** 논문 부록 A: "we always apply antialiasing in the interpolation operator". 코드의 기본값은 `interpolate_antialias=False`, `interpolate_offset=0.1`(`configs/ssl_default_config.yaml`, `hub/backbones.py`)이고 `*_reg` 모델만 `True`, `0.0`이다. 즉 공개 non-reg 모델은 antialias 없는 원 설정이다. | **공식 공개 쌍(non-reg 대 reg)의 차이에는 register와 보간 설정이 섞인다.** 논문 표 2의 쌍은 둘 다 antialias라고 서술하므로 표 2의 비교는 깨끗하지만 공개 가중치 쌍으로 재현하면 두 요인이 같이 바뀜(`03` §2의 모델 카드 표에도 해당) |
| D5 | **실험 모델과 공개 모델이 다르다.** 논문 §3.1: ViT-L, ImageNet-22k, 세 방법을 직접 학습. 모델 카드: 공개 register 모델은 LVD-142M으로 학습한 ViT-g와 그 증류 S/B/L이고 non-reg 쌍이 따로 있다. | 표 2·3의 수치는 공개 가중치로 재현되지 않음. 그림 3·4의 ViT-g/DINOv2는 공개 non-reg 원 모델 |
| D6 | **register 학습 설정이 없다.** `configs/train/`에 `vitg14.yaml`, `vitl14.yaml`, `vitl16_short.yaml`이 있으나 `num_register_tokens`나 `interpolate_antialias`를 설정한 학습 yaml이 없다(`grep`). register 평가 설정(`configs/eval/*_reg4_pretrain.yaml`)만 있다. | 학습은 `student.num_register_tokens=4 student.interpolate_antialias=true` 같은 덮어쓰기로 해야 하며 논문 학습 일정(스텝 수, ImageNet-22k 레시피)은 공개되지 않음 |
| D7 | **분석 코드가 없다.** 고노름 토큰 임계값 150, 노름 히스토그램, 선형 탐침(표 1, 4, 5), LOST 적용(표 3)을 하는 코드가 저장소에 없다(`grep`: lost, outlier, high-norm 일치 없음). | 표 1·3·4·5는 우리가 코드로 재현할 수 없고 논문 서술만으로 재구성해야 함 |

## 3. 주장 검증 (C)

| 번호 | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 큰 ViT에는 노름이 약 10배인 이상치 토큰이 약 2%로 생긴다 | **부분 확인(방향)** | 2.37%(ViT-g), 150 임계값 손선택(`03` §1). 이 저장소 `dinov2/` 04 측정: CLIP ViT-L/14에서 1.09%(중앙값 3배 초과, 정의가 다름). 정의와 해상도가 달라 약 2%와 직접 비교는 안 됨 |
| C2 | register를 쓰면 고노름 토큰이 사라진다 | **후속이 확인, 단서** | DINOv3 부록 A.1: 7B에서 register 4개는 패치 고노름을 없앰. A.2: 그러나 7B에서 채널 이상치가 새로 생김. 이 논문의 그림 7·15는 정성·분포 |
| C3 | register는 밀집 과제를 개선한다 | **크기·모델에 따라 갈림** | 이 논문 표 2: ViT-L DINOv2에서 +1.3 mIoU(시드 없음). 공개 모델 카드: ImageNet 선형 S −0.2 ~ g +0.6. DINOv3 그림 20b: 7B에서 ADE20k 53.2에서 53.0(−0.2) |
| C4 | 재학습 없이는 register를 붙일 수 없다 | **반박됨** | Jiang 외 2025(arXiv:2506.08010, NeurIPS 2025 스포트라이트)의 test-time registers(abs 수준 확인) |
| C5 | 고노름 토큰이 전역 정보를 담는다 | **대부분 확인, 두 예외** | 표 1: 14개 중 12개에서 CLS 격차의 약 88% 이상을 메움. ImageNet-1k·Places205는 약 15%(`03` §1) |
| C6 | register가 모든 모델의 객체 발견을 돕는다 | **OpenCLIP에서 반대** | 표 3: OpenCLIP −1.7, −2.3, −3.1. 논문도 인정 |
| C7 | 큰 크기에서만 나타난다 | **학습법에 종속** | 같은 논문 §2.2가 OpenCLIP·DeiT-III B에서도 나온다고 씀 |
| C8 | register 하나로 artifact 제거에 충분하다 | **분포·정성으로만 확인** | 그림 8 위(정성). 정량 효과는 `03` §3: 1개로 분할 이득의 약 76%, 깊이는 전부 |
| C9 | register가 슬롯 attention처럼 분화한다 | **정성** | 그림 9, 16. 정량 평가 없음 |

## 4. 하지 않은 것

- 가중치 다운로드와 모델 추론(DINOv2 L/14 register 쌍으로 노름 분포 측정)은 맥 규칙상 하지 않았습니다. 
- 공식 코드 실행과 학습 설정 덮어쓰기 시험은 하지 않았습니다.
