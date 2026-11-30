# 02. 계보, 후속 문헌, 이 저장소와의 관계

작성일 2026-11-30. 후속 문헌은 arXiv 초록과 본문 일부(DINOv3 부록 A)를 확인한 범위입니다. 웹 검색은 쓰지 않았고(ICLR 페이지 1회, arXiv 초록 2회, DINOv3 PDF 1회 받음) 나머지는 arXiv API로 제목과 날짜만 확인했습니다.

## 1. 계보 (이전)

| 구성 요소 | 출처 | 이 논문과의 관계 |
|---|---|---|
| 추가 입력 토큰으로 전역 정보를 모음 | `[CLS]` (BERT, ViT) | register는 `[CLS]`처럼 학습되지만 출력에 쓰이지 않음 |
| 메모리 토큰 | Memory Transformer (Burtsev 외, 2020, arXiv:2006.11527) | 같은 장치. 번역에서 이득. 이 논문이 비전에서 "이미 있는 동작의 분리"로 재해석 |
| 미세조정용 학습 메모리 | Sandler 외 2022 (CVPR) | 미세조정용이고 과제 간 전이가 약하다고 논문이 인용 |
| 자기지도 ViT와 attention 지도 | DINO (Caron 외, 2021) | DINO(v1)에는 artifact가 없고 DINOv2에서 생김. 논문 §1·그림 2 |
| 객체 발견 | LOST (Siméoni 외, 2021) | 평가 도구. DINO 기준 VOC07 61.9 |
| 큰 비전 인코더 | DINOv2 (arXiv:2304.07193, `dinov2/`), DeiT-III, OpenCLIP | 대상 모델 |
| LLM의 sink | StreamingLLM (arXiv:2309.17453, `streamingllm/`) | 이 논문 투고 시기(2023-09)와 거의 같은 때 나옴. 논문은 인용하지 않음(참고문헌에 없음, `paper.txt` 확인) |

## 2. 후속 문헌

arXiv API로 존재와 날짜를 확인했고, 내용은 표에 적은 곳까지만 읽었습니다.

| 논문 | 무엇을 | 확인 범위 | 이 논문과의 관계 |
|---|---|---|---|
| Vision Transformers Don't Need Trained Registers (arXiv:2506.08010, Jiang, Dravid, Efros, Gandelsman, NeurIPS 2025 스포트라이트) | 소수의 "register 뉴런"이 고노름 활성을 이상치 토큰에 몰아줌을 찾고, 재학습 없이 그 활성을 추가 토큰으로 옮겨 register 효과를 얻는다. VLM에도 적용 | arXiv abs | **적용:** 이미 공개된 DINOv2·CLIP 가중치(register 없음)에 바로 씀. 이 논문의 "재학습 필요" 한계를 푼다고 주장 |
| DINOv3 (arXiv:2508.10104) | ViT-g/14(1.1B)와 ViT-7B/16(6.7B) 둘 다 register 4개를 씀(표 부록). 부록 A.1: 150k iteration 7B에서 register 4개는 고노름 패치를 없앰. 그러나 학습이 길어지면 register가 있어도 패치 특징의 국소성이 무너져(CLS와의 코사인 상승) Gram anchoring으로 해결 | 본문 §5와 부록 A, 그림 20 | **채택과 한계:** register는 고노름 패치만 해결하고 다른 밀집 특징 열화는 못 막음. 부록 그림 20b: ∅ 86.4 / 53.2, 4 registers 86.6 / 53.0, attention bias 86.5 / 52.7, value gating 86.3 / 52.2 (IN1k 선형 / ADE20k mIoU, 7B, 150k iteration, 단일 실행). 즉 7B에서 register의 ADE20k 이득은 −0.2로, 이 논문의 ViT-L +1.3과 방향이 다름. 또 부록 A.2: 7B에서는 패치가 아니라 특징 **채널**에 이상치가 생김 |
| Denoising Vision Transformers (arXiv:2401.02957) | (기억 기반, 확인 안 함) 사후 노이즈 제거로 ViT 특징의 artifact를 줄임 | 제목·날짜만 | 이 논문의 부록 A(보간 줄무늬)와 같은 계열의 관찰로 보임(내용 미확인) |
| Massive Activations in LLMs (arXiv:2402.17762) | LLM의 소수 토큰·차원에 거대 활성 | 제목·날짜만 | LLM 쪽 대응 현상 |
| See What You Are Told: Visual Attention Sink in LMMs (arXiv:2503.03321) | LMM이 텍스트와 무관한 특정 시각 토큰에 높은 attention을 주고, 이는 은닉 상태의 거대 활성 차원 때문이며 이 sink 토큰을 제거해도 성능이 안 떨어진다. VAR로 attention 재분배 | arXiv abs | **LLM 쪽이라고 abs가 서술.** 비전 인코더 쪽 고노름 토큰(이 논문)과 같은 원인인지는 abs로는 알 수 없음 |
| When Attention Sink Emerges (arXiv:2410.10781), The Spike, the Sparse and the Sink (arXiv:2603.05498), Gated Attention (arXiv:2505.06708) | LLM sink의 출현 조건, 메커니즘, softmax 게이트 제거 | 이 저장소 분석(`attention_sink_emerges/`, `spike_sparse_sink/`)과 제목·날짜 | 아래 3절 |

미확인으로 남긴 것: Denoising ViT와 Massive Activations의 본문, 2025년 이후 register를 더 쓰는 비전·VLM 논문(예: SigLIP 2 계열이 register를 쓰는지)은 확인하지 못했습니다. 검색 한도(10회)를 아끼려고 하지 않았습니다.

## 3. attention sink와의 연결

| 비교 | LLM sink | ViT 고노름 토큰 |
|---|---|---|
| 위치 | 대개 첫 토큰(BOS) 또는 구분자 | 정보량 낮은 배경 패치, 경계 근처에 많음(부록 A) |
| 노름 | 은닉 상태 거대 활성 | 출력 노름 약 10배 |
| 내용 | 의미 정보가 적은 토큰이 attention을 받는 현상(자세한 메커니즘은 `attention_sink_emerges/`, `spike_sparse_sink/` 참조) | 전역 정보를 담음(표 1, 단 IN1k·P205 제외) |
| 해소 | sink 토큰 추가·게이트·attention bias | register 추가, test-time register, attention bias는 부분 해결(DINOv3 그림 20) |

- 이 논문과 LLM sink가 **같은 메커니즘**이라는 증거는 없습니다. 둘 다 "softmax가 읽을 곳을 요구한다"는 해석과 맞지만 이 논문은 그 해석을 시험하지 않았습니다. 이 저장소 `spike_sparse_sink/`의 입장과 같습니다.
- 차이의 하나: LLM 쪽 고전적 해결(`streamingllm/`)은 sink를 **보존**하고, 이 논문은 sink 같은 토큰을 **분리**해 출력에서 버립니다.


- 이 저장소: `dinov2/`(이 논문의 대상 모델. 04 C7·D에서 register 모델을 다룸), `vit/`(04 C7), `clip/`, `siglip/`(register 사용 여부는 이 분석에서 확인하지 못함), `eyes_wide_shut/`(DINOv2+CLIP 결합), `prismatic_vlms/`(DINOv2+SigLIP), `attention_sink_emerges/`, `spike_sparse_sink/`, `streamingllm/`, `gated_attention/`.
- 이 저장소 `dinov2/` 04의 측정: CLIP ViT-L/14에서 중앙값 3배 초과 토큰 1.09%, 층 12/24에서 등장. DINOv2 ViT-S/14는 원본·register 모두 고노름 0개(S에서는 효과 시험 불가). 이 논문의 "ViT-L 이상" 및 CLIP 서술과 방향이 같습니다. 이 분석에서 가중치를 새로 받지 않았습니다.

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| facebookresearch/dinov2 | github.com/facebookresearch/dinov2 | Apache-2.0(코드). 가중치는 별도(모델 카드 확인 필요) | 13,576 | 2026-11-05 | 커밋 `7764ea0f`(2026-06-03). register 모델과 설정이 들어 있음 |
| 논문 PDF | arxiv.org/abs/2309.16588 | arXiv 비독점 배포 라이선스 | | v2 2024-04-12 | `paper/paper.pdf` 6.0 MB |
| ICLR 2024 수상 | iclr.cc/virtual/2024/awards_detail | | | | Outstanding Paper 5편 중 하나, 구두 |
