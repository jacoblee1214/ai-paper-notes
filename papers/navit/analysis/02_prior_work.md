# 02. 계보와 이후 연구: NaViT가 무엇을 가져오고 후속이 무엇을 바꿨나

분류 축(7축 멀티모달 표현·결합)의 "패치·해상도" 단계에서, 가변 해상도 토큰화의 기반이 되는 논문입니다. 이 문서의 이후 문헌 판단은 표시한 곳 외에는 논문 본문이 아니라 해당 문서의 인용 문장과 공개 코드(2026-12-26 정적으로 읽음)에 근거합니다. 읽은 범위는 항목마다 적었습니다.

## 1. 구성 요소별 출처 (논문 본문 §2, §3, 부록 기준)

| 구성 요소 | 논문이 가져온 곳 | NaViT에서 바뀐 점 |
|---|---|---|
| 예제 패킹 | Krell 외 2021, arXiv:2107.02027("Efficient Sequence Packing without Cross-contamination", 언어 모델, 초록 확인) | 텍스트 토큰 대신 이미지 패치를 묶고, 예제마다 해상도·종횡비가 달라 길이가 크게 변함 |
| 종횡비를 지키는 입력 | Pix2Struct(Lee 외 2022, arXiv:2210.03347, 초록 확인: "variable-resolution input representation") | 학습 2D 절대 임베딩 대신 분해·분수 임베딩, 패킹으로 배치 모양 고정 |
| 해상도(패치 크기) 유연성 | FlexiViT(Beyer 외 2023, arXiv:2212.08013) | 패치 크기가 아니라 이미지 크기를 바꿈 |
| 혼합 해상도 학습 | Multigrid training(Wu 외 2020, 영상), FixRes(Touvron 외 2019) | 일정이 아니라 이미지마다 해상도를 뽑고 한 배치에 섞음 |
| 토큰 버리기 | VATT(Akbari 외 2021), FLIP(Li 외 2023), MAE(He 외 2022) | 비율을 이미지마다 다르게, 학습 중에도 바꿈 |
| query-key 정규화, 편향 제거 | ViT-22B(Dehghani 외 2023) | 그대로 가져옴 |
| attention pooling | Zhai 외 2022 | 예제별로 마스크해 풀링 |
| 학습 위치 임베딩 | ViT(Dosovitskiy 외 2021), Fourier(Tancik 외 2020), 사인형(Vaswani 외 2017) | 좌표를 분해하고 분수로 정규화 |
| 큰 배치 대조 손실 | chunked contrastive loss(Mustafa 외 2023) | 시퀀스당 예제 수 변동을 받아내는 용도 |

새로움은 부품이 아니라 조합입니다. 패킹 + 블록 대각 마스크 + 예제별 풀링으로 "고정 배치 모양"의 제약을 풀고, 그 위에서 해상도 샘플링과 연속 토큰 버리기를 한다는 점이 기여입니다(§1 (iii)).

## 2. 이후 연구가 가져간 것과 바꾼 것

| 이후 연구 | 읽은 범위 | NaViT에서 가져간 것 | 바꾼 것 |
|---|---|---|---|
| **Idefics2**(arXiv:2405.02246) | 본문 §3 절제(표 5) 읽음 | 종횡비·해상도를 지킨 입력(Lee 외 2023, Dehghani 외 2023 인용) | SigLIP 위치 임베딩을 보간하고 LoRA로 적응. 정사각 768 평균 73.1, 종횡비 보존 378–768 평균 72.1(−1.0). 저자는 "성능 유지"로 서술 |
| **Qwen2-VL**(arXiv:2409.12191) | 이 저장소의 `../qwen2_vl/` 분석과 `../qwen25_vl/` 분석(코드 정적 대조) | 해상도가 다른 이미지를 한 시퀀스로 이어 붙임("패킹", 논문이 Dehghani 외로 인용) | ViT에 2D-RoPE, 2×2 병합 MLP, 코드에서 `cu_seqlens`로 이미지(영상은 격자)마다 끊는 varlen 어텐션 |
| **Pixtral 12B**(arXiv:2410.07073) | 본문 §2.1 읽음 | 변하는 크기·종횡비의 이미지를 "natural resolution"으로 받음, 시퀀스 패킹 + 블록 대각 마스크 | 학습형 절대 위치 임베딩을 버리고 RoPE-2D로 대체("relative" 성질로 가변 크기에 자연스러움), [IMAGE BREAK] 토큰으로 줄 경계 표시 |
| **Kimi-VL**(arXiv:2504.07491) | 본문 §2.1 읽음 | "NaViT의 패킹 방법"을 명시적으로 가져옴, FlashAttention의 variable-length 어텐션으로 처리량 유지 | SigLIP-SO400M을 초기값으로 하고 보간한 절대 임베딩에 2D RoPE를 더함. 보간한 절대 임베딩이 "고해상도로 갈수록 부적절해진다"고 기술 |
| **SigLIP 2 NaFlex**(arXiv:2502.14786) | 본문 §2.4.2, §3.1.1 읽음 | FlexiViT와 NaViT를 합침("NaFlex"), 종횡비 보존, 패치 좌표와 패딩 마스크 입력 | 학습형 절대 임베딩을 목표 격자로 bilinear 리사이즈(분해·분수 임베딩이 아님). 공식 코드는 이미지 하나당 시퀀스 하나에 패딩 마스크만 쓰고 패킹은 하지 않음(§3의 코드 대조) |
| **timm NaFlexVit**(HF pytorch-image-models) | `timm/models/naflexvit.py`의 설정 항목만 훑음(전문 정독 아님) | 주석에 NaViT의 "fractional/factorized position embedding" 지원이라고 적음 | 위치 임베딩 `learned`(보간), `factorized`, `rope` 선택. 어텐션 백엔드는 밀집 마스크 sdpa와 varlen 선택 |

읽은 문서가 말하지 않는 것: 위 후속 연구 어느 것도 NaViT와 같은 조건(같은 계산량, 같은 데이터)에서 고정 해상도 기준선을 다시 비교하지 않았습니다. Idefics2의 비교는 평균 점수 하나, SigLIP 2의 NaFlex 대 표준 비교는 변형당 체크포인트와 증류 단계가 달라 조건이 같지 않습니다(`04` C1, C3, C8).

### 위치 표현의 흐름

원본 ViT의 학습 1D 임베딩 + 보간 → Pix2Struct의 학습 2D → **NaViT의 분해 + 분수** → 후속의 보간된 학습 2D(SigLIP 2 NaFlex, Kimi-VL의 절대 부분, Idefics2) 또는 2D RoPE(Qwen2-VL, Pixtral, Kimi-VL의 추가분). 분수 좌표를 채택한 공개 코드를 이번에 찾지 못했습니다. timm이 선택지로 제공합니다. 이 저장소의 `../vit/`(보간 한계)와 `../qwen2_vl/`(M-RoPE)이 양끝을 설명합니다.

### 패킹 구현의 흐름

밀집 블록 대각 마스크(논문의 그림 2, 제3자 구현 `na_vit.py`) → 블록 안에서만 계산하는 varlen 커널(Kimi-VL, Qwen2-VL 코드, timm 선택지). 논문의 그림 4가 말하는 "패킹의 추가 어텐션 비용"은 밀집 마스크 구현의 비용이고, varlen 커널에서는 0입니다(`03` §1.4).

## 3. 가까운 대안

| 대안 | 해상도 처리 | 배치 모양 | 비고 |
|---|---|---|---|
| 리사이즈 + ViT | 고정 정사각 | 고정 | 기준선 |
| 중앙 크롭 | 고정 | 고정 | 정보 손실(ImageNet-A에서 크게 드러남, `03` §2.3) |
| FlexiViT | 패치 크기 변경(여러 시퀀스 길이) | 시퀀스 길이만 변경 | 종횡비는 왜곡 |
| Pix2Struct | 종횡비 보존 가변 길이 | 패딩 | 학습 2D 임베딩이 못 본 (x, y)에 일반화하지 않음(논문 §3.4) |
| AnyRes 타일링(LLaVA 계열) | 고정 크기 타일로 분해 | 고정 | `../llava_onevision/` 분석 참고(같은 묶음의 다른 문서) |
| NaViT 패킹 | 이미지별 가변 | 고정 | 이 논문 |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../vit/` | 출발점. 위치 임베딩 보간(§3.2)과 224 해상도에서 어텐션 비용이 3–4%라는 산술(그 문서 `03` §4.1)이 NaViT의 그림 4와 같은 비 T/(2D+M) 틀입니다. NaViT 분석의 `03` §1.4는 그 식을 패킹으로 확장합니다 |
| `../qwen2_vl/`, `../qwen25_vl/` | 가변 해상도를 대형 VLM으로 가져간 후속. `cu_seqlens` 기반 varlen 어텐션이 NaViT의 마스크를 대체했습니다(`../qwen25_vl/analysis/04_code_verification.md` D6) |
| `../siglip/` | NaViT 팀의 같은 계열(Zhai 외). SigLIP 2의 NaFlex가 NaViT를 변형해 가져갔습니다. 그 분석은 SigLIP 1이라 NaFlex는 다루지 않습니다 |
| `../paligemma/`, `../cambrian1/`, `../prismatic_vlms/` | 고정 해상도 인코더를 쓰는 VLM 기준선(읽지 않았고 폴더 존재만 확인) |

## 5. GitHub·자료 (2026-12-26 `gh api`)

| 자료 | 라이선스 | 별 | 마지막 push | 내용 |
|---|---|---|---|---|
| 저자 공식 코드 | 없음 | - | - | 논문은 JAX/Flax/Scenic로 구현했다고만 적음(§3). `google-research/scenic` 트리에서 `navit`, `packing` 경로를 찾지 못했고 논문 PDF에 코드 주소가 없음 |
| `lucidrains/vit-pytorch`의 `na_vit.py` | MIT | 25,608 | 2026-12-24 | 제3자 PyTorch 구현. 파일 최종 수정 커밋 `4c220df`(2026-12-19). 블록 대각 마스크, 절대 분해 위치 임베딩, 이미지별 토큰 버리기, 예제별 attention pooling. `repo/vit-pytorch/na_vit.py`에 받아 정적으로만 읽음 |
| `google-research/big_vision`의 `naflex_vit.py` | Apache-2.0 | 3,592 | 2026-12-03 | SigLIP 2의 NaFlex 구현. 파일 최종 수정 커밋 `a624fee`(2025-02-12). `repo/big_vision/naflex_vit.py` |
| `huggingface/pytorch-image-models`의 `naflexvit.py` | Apache-2.0 | 37,369 | 2026-12-22 | 제3자(커뮤니티) 구현. 최종 수정 커밋 `444855e`(2026-12-18), 116 KB. `repo/naflexvit_timm.py`에서 설정 항목만 훑음 |

`repo/`는 gitignore이고 커밋하지 않습니다. 실행하지 않았습니다.
