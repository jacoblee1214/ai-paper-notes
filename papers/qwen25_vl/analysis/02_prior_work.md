# 02. 선행 연구와 계보

## 1. 이 논문이 서 있는 자리

Qwen2.5-VL은 Qwen2-VL(`../qwen2_vl/`)의 "ViT → 2×2 병합 MLP → LLM" 틀과 M-RoPE를 그대로 두고 **네 곳을 바꿨습니다.** (1) ViT를 처음부터 다시 학습하면서 창 어텐션·RMSNorm·SwiGLU로 재설계, (2) 박스와 점을 절대 좌표로, (3) M-RoPE의 시간 번호를 절대 시간에, (4) 데이터 1.2T → 4.1T 토큰과 문서 HTML·에이전트·영상 데이터 추가(§1). 다른 변경은 서술이 없습니다. 이 보고서는 구성 요소 하나하나의 효과를 절제로 보이지 않습니다(`03` §5 C2, C3).

| 구성 요소 | Qwen2-VL | Qwen2.5-VL | 확인 위치 |
|---|---|---|---|
| ViT 초기화 | DFN 가중치(`../qwen2_vl/analysis/02_prior_work.md` §1) | 처음부터 학습(DataComp와 사내 데이터, §2.2.2). 구조가 달라져 이어받기 어려움 | 논문 §2.2.2 |
| ViT 블록 | 2행렬 MLP(중간 크기 5,120 = 4배), LayerNorm, 전 층 전체 어텐션(프레임 단위) (`../qwen2_vl/repo/transformers/configuration_qwen2_vl.py`, `modeling_qwen2_vl.py`) | SwiGLU, RMSNorm, 창 어텐션 28층 + 전체 4층 | 논문 §2.1.1, 표 1, `04` §1 |
| ViT 본체 파라미터 | 631.2M(`../qwen2_vl/README.md`) | 630.5M(7B config, `03` §3) | 두 분석의 산술. 거의 같은 크기 |
| 입력 크기 | 28 배수 | 28 배수 (같은 `smart_resize`, `03` §1.1) | 코드 |
| 박스 좌표 | [0, 1000) 정규화 정수 텍스트(`../qwen2_vl/` 02 §1) | 입력 이미지 실제 픽셀(절대) | 논문 §2.2.1. 코드는 `smart_resize` 후 픽셀 (`04` D4) |
| 영상 시간 번호 | 2프레임 묶음마다 +1 | 초당 2 간격 × 격자 시간(초), 정수 절단 | `03` §1.3, `04` D7 |
| 학습 토큰 | 1.2T | 4.1T | 논문 §1, 표 2 |

- "ViT 파라미터가 거의 같다"는 두 분석의 파라미터 산술(Qwen2-VL 631.2M, Qwen2.5-VL 630.5M)의 비교입니다. 같은 구조라는 뜻은 아닙니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 창 어텐션 | Swin Transformer(Liu 외 2021), ViTDet(Li 외 2022)의 "대부분 창 + 일부 전체" 구성 | 논문 본문은 창 어텐션의 출처를 인용하지 않았습니다. 이 항목은 이 문서 작성자가 붙인 계보이고 이 분석에서 두 논문을 읽지 않았습니다(목록 수준). 확인 필요 |
| 가변 해상도·패킹 | NaViT(arXiv:2307.06304) | Qwen2-VL이 인용. 이 논문은 "Qwen2-VL과 같다" |
| 2D RoPE ViT | RoFormer 확장 | `../qwen2_vl/` `04` D3 |
| MRoPE | Qwen2-VL | 이 논문이 시간 축만 바꿈 |
| 절대 좌표 위치 지정 | Qwen2-VL이 0–1000 정규화였음. Qwen-VL 계열과 달리 픽셀 | 이 논문은 상대 좌표가 "실제 크기를 나타내지 못한다"고만 주장(§2.2.1) |
| 위치 지정 데이터 | Grounding DINO, SAM으로 합성, copy-paste 증강(Ghiasi 외 2021), PixMo(Molmo) 점·계수 데이터 | §2.2.1. PixMo는 Molmo and PixMo 논문의 데이터 |
| 문서 omni-parsing HTML | 자체 설계 | §2.2.1의 "QwenVL HTML" 형식 |
| 후학습 | SFT + DPO, 거부 샘플링(DeepSeek-V3 보고서를 인용) | §2.3 |
| LLM | Qwen2.5 (arXiv:2412.15115, 이 분석에서 읽지 않음) | 3B, 7B, 72B |

## 3. 가까운 대안: 큰 해상도를 싸게 다루는 방법

| 방식 | 대표 | 토큰 수 | Qwen2.5-VL과의 관계 |
|---|---|---|---|
| 고정 해상도 | CLIP/SigLIP + LLaVA-1.5(`../llava/`, `../siglip/`, `../clip/`) | 해상도마다 고정 | 이 논문이 "정규화 없이"라고 대비하는 대상 |
| 타일링 | LLaVA-NeXT AnyRes, InternVL 1.5/2.5(표 3·5·6의 비교 모델은 InternVL2.5-78B) | 타일 수 × 타일 토큰 | 이 보고서의 가장 가까운 오픈 기준선. 평가 설정은 같지 않을 수 있음(`03` §4.3) |
| 원본 해상도 + 패킹 | NaViT, Qwen2-VL, **Qwen2.5-VL** | 격자 크기에 비례 | 토큰 수가 입력 크기에 비례해 `max_pixels` 설정이 비교의 숨은 변수(`03` §1.1) |
| 토큰 줄이기 | Honeybee(`../honeybee/`), Matryoshka MM(`../matryoshka_mm/`) | 학습된 연결기·중첩 표현으로 고정 개수 | Qwen2.5-VL은 2×2 병합 한 가지만 쓰고 토큰 수는 입력 해상도에 맡김. 추론 때 토큰 수를 고르는 장치는 `max_pixels` 하나뿐 |
| 특징 층 선택 | Perception Encoder(`../perception_encoder/`) | 마지막 층이 아닌 중간층이 최선일 수 있다는 결과 | Qwen2.5-VL은 마지막 층 + 병합기를 씀. 이 선택의 점검이 없음 |
| 효율 | StreamingLLM, LVLM attention sink(저장소의 `lvlm_attention_sinks/`, `streamingllm/`) | | ViT 창 어텐션은 ViT 쪽 효율, 이 계열은 LLM 쪽 |
| 시각 위치 번호 | M-RoPE(Qwen2-VL), 인터리브 M-RoPE와 텍스트 타임스탬프(Qwen3-VL) | | 시간 번호 설계가 Qwen3-VL에서 다시 바뀜. 구조 비교는 Qwen3-VL 보고서를 분석한 뒤 |

## 4. 이후의 같은 질문

- **Qwen3-VL**(arXiv:2511.21631)은 이 분석에서 읽지 않았습니다. 이 저장소의 공식 코드(`rope2d.py` docstring "Qwen3VL use timestamps rather than absolute time position ids")가 Qwen2.5-VL의 절대 시간 번호를 Qwen3-VL이 텍스트 타임스탬프로 바꿨다고 밝힙니다. 이는 `03` §1.3의 한계(번호 해상도 0.5초, fps > 4 중복)를 설계 쪽에서 바꾼 것일 수 있으나 이유는 이 분석에서 확인하지 못했습니다.
- **최근 VLA 백본**: 이 저장소의 로봇 쪽 분석에서 Qwen2.5-VL을 쓰는 곳은 정책 백본이 아니라 동결 은닉 상태 조건, 주석, 판정자, 캡션 생성입니다.

## 5. 같은 저장소의 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../qwen2_vl/` | 직접 전작. 위치 번호 산술, 토큰 수 규칙, 파라미터 산술, 표 7·8의 MDE 분석 방법을 이 분석이 이어받음. Qwen2-VL 보고서의 기준선 값과 이 보고서의 값을 대조(`03` §4.3) |
| `../vit/`, `../clip/`, `../siglip/` | 비전 인코더 계보. Qwen2.5-VL은 이 계열 위에서 ViT를 새로 학습 |
| `../perception_encoder/` | "가장 좋은 특징은 마지막 층이 아니다"는 PE 결과와 대비. Qwen2.5-VL은 마지막 층만 사용 |
| `../honeybee/`, `../matryoshka_mm/` | 토큰 수를 줄이는 연결기·중첩 학습. Qwen2.5-VL은 해상도로 토큰 수를 조절 |
| `../chameleon/`, `../janus/` | 같은 7축의 다른 설계(이산 토큰, 이해·생성 분리). 이 논문은 이해 전용 |
| `../molmomotion/` | pointing 출력을 쓰는 응용. Qwen2.5-VL도 점 출력을 낸다는 점에서 비교 대상(§2.2.1) |
| `../eval_error_bars/`, `../little_power/`, `../construct_validity/` | 평가 오차와 MDE. `03` §4의 방법 출처 |

## 6. 공식 저장소와 자료

| 저장소 | 관계 | 라이선스 | 크기, 별, 마지막 push | 기준 | 상태 |
|---|---|---|---|---|---|
| [QwenLM/Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) | 논문이 가리키는 저장소. **README, `qwen-vl-utils`, `evaluation/`이 Qwen3-VL 기준으로 갱신됨** | Apache-2.0 | 138 MB(API), 별 20,368, 2026-01-30 | `9658872` | sparse checkout(`evaluation`, `qwen-vl-utils`, `qwen-vl-finetune/qwenvl`) 약 0.9 MB, 정적 읽기 |
| [huggingface/transformers](https://github.com/huggingface/transformers) `models/qwen2_5_vl/` | 모델 구현. 논문이 직접 가리키지는 않음 | Apache-2.0 | v4.49.0(첫 릴리스)와 main에서 파일 3개씩, 모델 파일 v4.49.0 104 KB | v4.49.0, main(2026-12-25 시점) | 정적 읽기. v4.49.0 파일이 `repo/transformers/`에 있음 |
| Hugging Face `Qwen/Qwen2.5-VL-{3B,7B,72B}-Instruct` | 공개 가중치 | 7B Apache-2.0, 72B "other"(Qwen 라이선스). 3B는 API가 라이선스 필드를 주지 않음 | 안전텐서 합계 3.75B / 8.29B / 73.4B 파라미터(bf16 7.5 / 16.6 / 146.8 GB) | `config.json`, `preprocessor_config.json`(1 KB씩)만 받음 | 가중치는 받지 않음 |
