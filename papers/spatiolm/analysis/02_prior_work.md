# 02. 계보와 관련 연구

## 1. 한 장 계보

VLM의 공간 약점 진단(SpatialVLM, 2024; 진단 논문들 Qi 2025, Chen 2025a)에서 시작해 해법이 세 갈래로 갈립니다(논문 §2, 부록 A).

| 갈래 | 대표 | 방식 | SpatioLM의 위치 |
|---|---|---|---|
| (a) 3D 입력 | OmniEVA, 3DRS, RoboRefer, MM-Spatial, GS-Reasoner, SSR | 깊이·점구름·카메라를 센서나 추정기에서 받아 넣음 | 추론 때 3D 입력 없음. 단 **학습 때는 DA3 교사의 토큰·깊이·광선을 의사 라벨로 씀** |
| (b) 외부 공간 인코더 | SpatialLLM, VLM-3R, VG-LLM, Spatial-MLLM, GeoSR(`geometry_matter/`) | VGGT·π³ 같은 3D 기초 모델을 추론 때도 돌려 기하 토큰을 융합 | 추론 때 인코더 없음. 대신 LLM 층에 끼운 **측면 모듈이 VLM 자신의 토큰에서 기하를 읽음** |
| (c) 도구·에이전트 | ViperGPT, VADAR, 검증기 RL | VLM이 외부 도구를 호출 | 해당 없음(저자는 상보적이라 적음) |
| (d) 공간 데이터 미세조정 | SenseNova-SI, Cambrian-S(VSI-590K), VST, DepthLM | 데이터·형식으로 해결 | **기반 모델이 이미 (d)**(SenseNovaSI). SpatioLM은 그 위에 (a)식 증류를 얹은 것 |

핵심은 SpatioLM이 "3D 모델 없이"가 아니라 "3D 모델을 학습 때만 교사로 쓰는 증류"라는 점입니다(저자도 한계 (1)에서 인정). 이것이 (b)와의 실제 차이입니다.

## 2. 구성 요소별 출처

| 요소 | 출처 | 비고 |
|---|---|---|
| 측면 모듈 + 영 초기화 투영 | ControlNet(Zhang 2023)식 측면 튜닝과 영 합성곱 | 논문은 "ControlNet 영감"이라고만 씀. 영 초기화 덕에 초기에는 원래 VLM과 같다 |
| 교번 어텐션(프레임/전역) | VGGT(`vggt/`) | 코드는 두 어텐션을 Qwen 디코더 층(어텐션+MLP) 두 개로 구현 |
| 두 갈래 DPT 헤드, 교사, 깊이·광선 손실 | Depth Anything 3(`depth_anything_3/`) | 교사는 코드 기준 DA3-Large |
| ViT 중간 층을 쓴다 | DeepStack(Meng 2024), Perception Encoder(`perception_encoder/`) | 논문은 "16/24층"을 PE에서 가져옴. PE의 최적 층 효과는 인코더마다 크게 다름(AIMv2 −25.4, DINOv2-g 0.0). InternViT-300M에 이전된다는 층 절제는 없고 **코드는 18층** |
| 깊이를 질문 답으로 | DepthLM(Cai 2025c) | 표식을 이미지에 그리고 "거리는 몇 m" |
| 토큰 Gram 증류 | 표현 증류 일반, 3DRS(MLLMs need 3D-aware representation supervision) | 식은 논문이 프로베니우스, 코드는 코사인 L1(`04` D5) |
| VLA 이식 | VLA-0(이산 행동 토큰), OpenVLA-OFT(연속 회귀) | 공식 체크포인트는 VLA-0만 공개 |

## 3. 가까운 대안과의 차이

- **GeoSR**(`geometry_matter/`, ECCV 2026 구두): VGGT·π³ 기하 토큰을 Qwen2.5-VL에 게이트 융합. 추론 때 3D 인코더가 돌고, 마스킹으로 기하 사용을 유도합니다. 그 분석의 핵심 발견은 "개선 중 기하 *내용*의 몫이 작고 레시피가 컸다"입니다. **SpatioLM에도 같은 질문이 그대로 남습니다**: 증류 손실(VTS, DGS)을 빼고 같은 데이터로 SV 모듈만 학습한 행은 +0.4점(표 5)이고, 큰 몫은 DGS(+1.7)입니다. 그러나 "SV 모듈 없이 같은 데이터로 미세조정한 기준선"은 없습니다(`03` §4).
- **VG3R**(`vg3r/`): 영상 생성 모델로 3D 복원. SpatioLM과 직접 비교 대상이 아니라 "기하 사전지식을 어디서 가져오나"(교사 증류 대 생성 모델 가중치)의 대비입니다.
- **VLM-3R, VG-LLM, Spatial-MLLM**: 외부 3D 인코더를 추론 때 씁니다. 일반 능력 비교(그림 6)의 기준선은 Spatial-MLLM(Qwen2.5-VL-3B 기반 4B, 전체 미세조정)이고 **기반 모델도 크기도 학습 방식도 달라** "비침습 대 침습"의 통제 비교가 아닙니다(`03` §2).
- **Cambrian-S / VSI-590K**: 같은 VSI-590K를 학습 데이터로 씁니다. Cambrian-S-7B 67.5, SenseNovaSI-8B 68.7(재평가)이 71.6 직전 기준선입니다. 절대값은 학습 데이터와 프레임 수가 달라 비교 불가입니다.
- **일반 능력 유지의 대안으로 논문이 든 것은 LoRA 하나입니다.** 그 비교(표 12)는 파라미터 예산이 맞지 않고(`03` §5), 일반 능력은 LoRA에서 측정하지 않았습니다.

## 4. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `geometry_matter/` | 같은 문제의 (b) 접근. "기하 토큰이 쓰이나" 통제 부재와 단일 학습 문제가 공통 |
| `vg3r/` | 기하 사전지식의 다른 공급원 |
| `vggt/`, `depth_anything_3/`, `depth_anything_v2/` | 교번 어텐션, 교사와 DPT 헤드, DA-2K 벤치마크의 출처 |
| `perception_encoder/` | "중간 층이 더 공간적"의 근거. 효과 크기가 모델 의존이라는 단서(그 README 인용 카드) |
| `qwen3_vl/` | DeepStack(ViT 여러 층을 LLM 초기 층에 주입)과 SV 모듈이 모두 "비전 중간 특징을 LLM 층에 더함". 차이는 SV가 LLM 은닉 상태를 읽고(측면 경로) 영 초기화 투영으로 더하며 백본을 얼린다는 점 |
| `cambrian1/`, `agentic_geometric_perception/` | 공간 능력을 데이터·도구로 얻는 다른 길 |


## 5. GitHub와 자료

| 자료 | 라이선스 | 별 | 마지막 push(확인 2026-12-26) | 비고 |
|---|---|---|---|---|
| `xiaomi-research/spatio-lm` | Apache-2.0 | 57 | 2026-08-06 | 공식 코드, 커밋 `9cdbee0`, 6.9 MB |
| HF `xiaomi-research/SpatioLM-*` 5종 | Apache-2.0(모델 카드) | - | - | 가중치 약 16 GB/8B 모델. 받지 않음. 학습 데이터 일부는 비상업 조건(논문 감사의 글) |
| `ByteDance-Seed/Depth-Anything-3` | Apache-2.0 | 6,862 | 2026-07-27 | 교사 |
| `OpenSenseNova/SenseNova-SI` | Apache-2.0 | 319 | 2026-05-14 | 기반 모델 |
| `facebookresearch/vggt` | NOASSERTION | 14,834 | 2026-05-19 | 교번 어텐션 |
| `modelscope/ms-swift` | Apache-2.0 | 16,368 | 2026-12-25 | 학습 프레임워크 |
| `cambrian-mllm/cambrian-s` | Apache-2.0 | 578 | 2026-04-03 | VSI-590K |
