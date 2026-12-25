# 02. 선행 연구와 계보

## 1. 이 논문이 서 있는 자리

Qwen3-VL은 "비전 인코더 → 병합기 → LLM"이라는 Qwen-VL의 틀(Qwen-VL arXiv:2308.12966, Qwen2-VL arXiv:2409.12191, Qwen2.5-VL arXiv:2502.13923)을 유지하면서 (1) 인코더를 SigLIP-2로 되돌리고 (2) 시각 정보를 LLM 앞 층에도 더하는 DeepStack을 넣고 (3) 위치 번호를 텍스트 타임스탬프와 인터리브 채널로 바꿨습니다. **새 부품의 대부분은 외부 연구의 이름을 붙여 가져온 것**이고(아래 표), 논문이 직접 입증하는 새 사실은 절제 표 두 개(DeepStack, ViT)뿐입니다(`01` §3).

| 위치 | 변화 | 출처 | 어디에 쓰이나 |
|---|---|---|---|
| Qwen-VL (2023) | 고정 해상도 ViT + 어텐션 풀링 연결기 + 박스 토큰 | arXiv:2308.12966 | Qwen 계열의 틀 |
| Qwen2-VL (2024) | 가변 해상도(naive dynamic resolution), 2×2 병합, **M-RoPE(시간·높이·너비 채널 분할)**, 이미지·영상 통합 | arXiv:2409.12191 (`../qwen2_vl/`) | 위치 번호와 토큰 수의 출발점 |
| Qwen2.5-VL (2025) | 창 어텐션 ViT를 처음부터 학습, 절대 시간 정렬 MRoPE(2 ID/초), 절대 픽셀 좌표, 사전학습 4.1T 토큰 | arXiv:2502.13923 | Qwen3-VL이 되돌리거나 바꾼 대상(`01` §3) |
| **Qwen3-VL (2025-11)** | SigLIP-2 이어 학습, DeepStack, 인터리브 MRoPE, 텍스트 타임스탬프, [0,1000] 좌표, 256K 문맥, Thinking·Instruct, MoE | arXiv:2511.21631 | - |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 (논문 인용) | 비고 |
|---|---|---|
| LLM | Qwen3 (Yang 외 2025a, `Qwen3 Technical Report`) | 텍스트 데이터·증류 방식도 Qwen3에서 가져옴(§4.3 "as described in Qwen3") |
| ViT | SigLIP 2 (Tschannen 외 2025, arXiv:2502.14786). 가변 해상도는 CoMP (Chen 외 2025, arXiv:2503.18931) 방식 | 이 저장소에는 SigLIP 1(`../siglip/`)의 분석이 있고 SigLIP 2의 분석은 없습니다 |
| DeepStack | Meng 외, NeurIPS 2024, arXiv:2406.04334 | 원래는 다중 스케일 시각 입력의 토큰을 LLM 앞 층에 쌓는 방식이고, Qwen3-VL은 ViT 중간 층 특징으로 바꿈(§2.2). 비슷한 발상: Cambrian-1의 SVA(여러 인코더·층을 LLM 층에 직접 집계, `../cambrian1/`) |
| 인터리브 MRoPE | Huang 외 2025 "Revisiting Multimodal Positional Encoding in Vision-Language Models" (arXiv:2510.23095) | **저자 7인 중 5인(Jie Huang, Xuejing Liu, Sibo Song, Junyang Lin, Shuai Bai)이 이 보고서의 핵심 기여자 명단과 겹침**(같은 팀). "선행 연구가 보였다"는 서술(§2.1)은 같은 팀의 직전 연구입니다 |
| 텍스트 타임스탬프 | Chen 외 2024b, TimeMarker (arXiv:2411.18211) | |
| 제곱근 정규화 손실 | 인용 없음 | 서론에만 등장 |
| 추론 RL 알고리즘 SAPO | Gao 외 2025, "Soft Adaptive Policy Optimization" (arXiv:2511.20347) | 같은 시기 Qwen 팀의 논문(저자 Chang Gao 외, 보고서 핵심 기여자 포함). 이 분석에서 읽지 않음 |
| 이미지로 생각하기 | Wu 외 2025a (MMSearch-R1), Jin 외 2025, Zheng 외 2025, Lai 외 2025 | 콜드 스타트를 Qwen2.5-VL-32B로 만들어 증류(§4.5) |
| 점 grounding 데이터 | PixMo (Deitke 외 2024, arXiv:2409.17146) | 포인팅·카운팅 주석을 쓴다고 명시(§3.2.4). 이 저장소의 Molmo 분석은 진행 순서 164번 |
| 3D grounding | Omni3D (Brazil 외 2023)로 가상 카메라 좌표 통일 | |
| 학습 인프라 | Megatron-LM(TP·PP·CP·EP·ZeRO-1), vLLM·SGLang | Alibaba Cloud PAI-Lingjun, 최대 10,000 GPU(§4.6) |

- **자기 모델 의존이 큽니다.** 데이터 재캡션·재채점·문서 파싱(Qwen2.5-VL-32B, 7B, 72B), 필터링의 보상 모델(Qwen2.5-VL 계열), RL 판정자(Qwen2.5-VL-72B, Qwen3-32B), 이미지로 생각하기의 콜드 스타트(Qwen2.5-VL-32B)가 모두 같은 계열 모델입니다(§3.2, §4.2, §4.5). 이전 세대의 편향이 데이터를 통해 다음 세대로 전달될 수 있고, 평가 벤치마크와의 겹침을 점검했다는 서술이 없습니다(`01` §5).

## 3. 가까운 대안과 같은 시기의 공개 VLM 보고서

| 모델 | 시각 인코더·결합 | 위치·시간 | 데이터·학습 공개 | 이 저장소 |
|---|---|---|---|---|
| **Qwen3-VL** | SigLIP-2 이어 학습, 병합기 + DeepStack | 인터리브 MRoPE + 텍스트 타임스탬프 | 가중치 Apache-2.0, 데이터·학습 코드 비공개 | 이 분석 |
| Qwen2.5-VL | 자체 ViT(창 어텐션) + 병합기 | 절대 시간 MRoPE | 가중치(7B Apache, 72B Qwen 라이선스), 학습 코드 비공개 | 진행 순서 161번(진행 중이라 읽지 않음) |
| LLaVA-OneVision | SigLIP + 2층 MLP, AnyRes | 1D RoPE | 가중치·데이터·학습 코드 공개 | `../llava_onevision/` |
| Qwen2-VL | ViT 675M + 병합기 | M-RoPE(청크) | 가중치 공개, 학습 비공개 | `../qwen2_vl/` |
| Cambrian-1 | 여러 인코더 + SVA | 1D | 가중치·데이터·코드 공개 | `../cambrian1/` |
| PaliGemma | SigLIP + Gemma, 접두 어텐션 | 1D | 가중치 공개 | `../paligemma/` |

- 이 저장소의 다른 분석과 이어서 읽을 것: (1) `../perception_encoder/`(155): 대조 학습 인코더의 가장 좋은 특징이 중간 층에 있다는 결과로, DeepStack이 ViT 중간 층 세 개를 쓰는 선택(D3)의 근거와 같은 방향입니다. 다만 PE는 과제별 최적 층을 층별 탐침으로 찾았고 Qwen3-VL은 층 번호 선택의 근거를 쓰지 않았습니다. (2) `../qwen2_vl/`: M-RoPE 채널 분할의 출발점. 이 분석의 `03` §1은 그 분석의 §1.8(너비 채널이 거의 돌지 않음)을 인터리브로 이어 확인한 것입니다. (3) `../llava_onevision/`(160): 같은 기술 보고서 형식에서 "절제를 블로그·다른 보고서에 위임"하는 패턴과 평가 설정 미기재가 반복됩니다. (4) `../matryoshka_mm/`(159), `../honeybee/`(156): 시각 토큰 수를 줄이는 연결기. Qwen3-VL의 토큰 예산은 해상도·프레임 제한으로 조절하고 연결기는 고정입니다. (5) `../little_power/`, `../eval_error_bars/`: 문항 수와 표준오차를 쓰는 방법(`03` §0).

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 규모·시점 | 비고 |
|---|---|---|---|---|
| 논문 | arXiv:2511.21631 v2 | arXiv 비독점 배포(nonexclusive-distrib/1.0), CC BY 아님 | 42쪽, 4.4 MB | 논문 그림 게시 불가 |
| 공식 저장소 | `github.com/QwenLM/Qwen3-VL` | Apache-2.0 | 별 20,368, 마지막 push 2026-01-30, 138 MB(전체 크기 메타), 이 분석은 파일 약 20개(약 0.3 MB)만 | 추론 쿡북, 평가 스크립트 5종, 미세조정 도구, `qwen-vl-utils` |
| 모델 | `huggingface.co/Qwen/Qwen3-VL-{2B,4B,8B,32B}-Instruct/Thinking`, `-30B-A3B-`, `-235B-A22B-` | Apache-2.0 (여섯 모델 Instruct 확인) | 총 파라미터 2.13B–235.67B(`03` §3) | 가중치는 받지 않음 |
| 학습 데이터 | (공개 없음) | - | 사전학습 약 2.17T 토큰, SFT 약 120만 건 | 구성 서술만 |
| 평가 코드 | `evaluation/{MathVision,ODinW-13,RealWorldQA,VideoMME,mmmu}` | Apache-2.0 | 벤치마크당 약 9–10파일 | 설정이 논문과 다름(`04` D5) |
| 모델 구현 | transformers `models/qwen3_vl`, `qwen3_vl_moe` | Apache-2.0 | `modeling_qwen3_vl.py` 64 KB | `04` §0 |
