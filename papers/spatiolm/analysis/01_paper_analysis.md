# 01. SpatioLM 논문 분석 (arXiv:2608.01899)

*SpatioLM: Towards General Physical Spatial Intelligence in Vision-Language Models* (Jing Wu*, Jianhua Wu*, Jiayi Guan, Jiahong Chen, Jinghui Lu, Hangjun Ye, Bingzhao Gao, Long Chen. Xiaomi EV, Tongji University). 분석 판은 arXiv v1(2026-08-03, 유일한 판, 27쪽·그림 13·표 16)입니다. **학회: ICML 2026 구두**(ICML 공식 목록 JSON에서 제목으로 확인, 구두 id 71166(`/virtual/2026/oral/71166`), 같은 제목의 포스터 항목 65576도 있음, `Accept (spotlight)`+`Oral`, 확인 2026-12-26). 논문 PDF 첫 쪽은 "Proceedings of the 43rd ICML, PMLR 306, 2026"을 적습니다. 분석일 2026-12-26.

## 1. 문제와 주장

VLM은 상식 추론은 잘하지만 3D 계량 추론과 공간 이해가 약합니다(§1). 기존 해법은 (a) 깊이·점구름·카메라를 입력으로 넣거나(그림 2a), (b) 공간 인코더를 덧붙이는데(그림 2b), 복잡도가 늘고 3D 데이터로 미세조정하면 일반 능력이 떨어진다고 봅니다(초록, §1). 주장은 세 가지입니다.

1. **3D 입력·외부 공간 인코더 없이** 프리즈한 VLM에 부가 모듈(SV-Module)을 끼워 공간 지각·이해를 올린다(§3, 표 1–3).
2. 모듈이 **"비침습"이라 일반 능력 저하가 작다**(§4.3, 그림 6, 표 14).
3. 같은 구조를 VLA로 옮겨 LIBERO에서 경쟁력 있다(§4.4, 표 4). 초록의 VSI-Bench 71.6은 "70을 넘은 첫 모델"입니다.

## 2. 방법 (식 번호는 논문 그대로)

- **입력·출력(식 1–3):** X = (X^v, X^t). 학습 때만 밀집 기하 출력 Y^g = (D̄, R̄)(깊이, 카메라 광선 지도, 의사 라벨)를 더 예측하고, 확률은 P(Y^t, Y^g | X)=P(Y^g | X)·∏P(y_i | y_<i, Y^g, X)로 씁니다.
- **프리즈 백본:** 비전 인코더와 LLM 전체를 얼립니다. 학습 가능한 것은 SV-Module과 투영층뿐입니다(§3.2, §3.3 끝).
- **시각 조건(식 4):** H_0^v = E_v(X^v). "24층 ViT의 16번째 층"의 중간 토큰 H_0^v'을 SV 블록의 첫 입력으로 씁니다(근거로 Bolya et al. 2026, 곧 Perception Encoder를 인용).
- **기하 토큰 추출(식 5):** H_i^g = M_sv(H^v_{j−1} + P_z(H^g_{i−1})), 여기서 H^v_{j−1}은 (j−1)번째 LM 블록 출력 중 비전 토큰, P_z는 **영 초기화 투영**. SV 블록 i와 LM 블록 j는 j = k + i·s로 일대일입니다.
- **주입(식 6):** Ĥ_j^m[I^v] = H_j^m[I^v] + P_z(H_i^g). 이후는 얼린 LM 블록이 처리합니다.
- **SV 블록:** VGGT식 Alternating-Attention. 블록 하나가 Frame Attention(프레임 안)과 Global Attention(프레임 사이)을 한 번씩 합니다. 기본 K=6블록, "블록당 50M 파라미터", 학습 파라미터 약 0.3B.
- **Dual DPT Head(식 9):** Depth Anything V3의 두 갈래 DPT 헤드로 깊이 D̂와 광선 지도 R̂를 예측. 평가 때는 뗍니다.
- **손실(식 7–10):** L = αL_L + βL_d + γL_g, (α,β,γ)=(0.6,0.2,0.2). L_d는 학생·교사(DA3) 비전 토큰의 Gram 행렬 차이의 프로베니우스 노름(식 8, VTS), L_g = L_de + λL_ray(식 9, DGS, λ 값 미기재).
- **추론:** 사전 채우기에서 SV 모듈을 한 번 돌리고 이후는 일반 KV 캐시 디코딩이라 "추가 추론 오버헤드가 없다"고 씁니다(§3.4 평가 설정).
- **학습 설정(§4.1):** H200 64장, AdamW(β=0.9/0.95, 가중치 감쇠 0.1), 코사인, 웜업 0.1. **공간 지각 600에폭, 공간 이해 2에폭.** 학습률·배치 크기·프레임 수·λ는 본문에 없습니다.
- **데이터(부록 B.1):** 지각 = 7개 3D 데이터셋 20,900 장면 샘플(ARKitScenes 8,900, Hypersim 2,000, MVS-Synth 1,000, ScanNet 2,000, ScanNet++ 1,000, Virtual KITTI 2 1,000, Waymo 5,000, 표 9), 이해 = VSI-590K + ScanQA + SQA3D 약 643K.
- **기반 모델 두 개:** SpatioLM-InternVL3.5-8B(Qwen3-8B LLM), SpatioLM-SenseNovaSI-8B(SenseNova-SI 1.1, InternVL3 8B, Qwen2.5-7B LLM). 이미 공간 데이터로 미세조정된 SenseNovaSI를 기반으로 쓴 변형이 헤드라인 수치입니다.

## 3. 실험과 근거 위치

| 주장 | 위치 | 수치 |
|---|---|---|
| 깊이 4종 개선 | 표 1, 10, 11, 13 | MD-S 52.6→83.5, MD-M 37.7→69.0, DA-2K 71.8→83.8, DR 17.5→41.8 (SenseNovaSI-8B 기준) |
| VSI-Bench 71.6 | 표 2 | SenseNovaSI 68.7 → 71.6, InternVL3.5 56.1 → 65.0 |
| ScanQA/SQA3D | 표 3 | CIDEr 70.0→101.8, ER1 50.1→58.6 |
| 일반 능력 유지 | 그림 6, 표 14, 표 16 | 6열 평균 52.8→50.5(−4%), 49.8→48.1(−3%), Spatial-MLLM 49.8→27.9(−44%) |
| LIBERO | 표 4 | VLA0 79.2→91.0, OFT 95.3→96.3 |
| 절제 | 표 5 | SV 없음 68.7 → SV만 69.1 → +VTS 69.6 / +DGS 70.8 → 둘 다 71.6 (VSI-Bench) |
| 손실 가중치·블록 수·어텐션·LoRA | 표 6–8, 12 | VSI-Bench 범위 0.5점, 4→6블록 71.3→71.6, 교번 어텐션 +1.2, LoRA 69.8 대 71.6 |
| 실패 분석 | 표 15 | 경로계획 실패 95% 겹침, 상대 방향 53.3% |

## 4. 저자가 인정한 한계 (§5)

(1) 의사 라벨(DA3) 의존: 라벨 잡음이 상한. (2) **운동·동역학 trade-off:** MVBench의 움직임 방향·속성·개수 과제가 떨어짐(그림 6, 표 16). (3) 안전이 중요한 배치에 신뢰할 수 없음.

## 5. 공식 코드·자료

`xiaomi-research/spatio-lm`(Apache-2.0, 커밋 `9cdbee0`, 2026-08-06, 별 57). 모델 구현, 3D 증류 학습기, 데이터 로더, 평가 과제가 있습니다. 체크포인트 5개가 HF에 있습니다(Understanding×2, Perception×2, Action-VLA0 2B). 벤치마크 데이터와 600에폭 학습 스크립트는 저장소에 없고, 일반 능력(VideoMME·MVBench·MMMU·VideoMMMU) 평가는 `slm_eval`에 과제가 없어(lmms-eval 기본 과제를 쓴 것으로 보이나) 프레임 수·자막 설정을 문서로 확인할 수 없습니다. 대조는 `04`에 있습니다.

## 6. 판본과 학회

- arXiv 제목은 "…in Vision-Language Models", 판은 v1 하나. OpenReview(forum CHavqrN1X9)는 저장소 README가 가리킵니다. 학회 표기는 "ICML 2026 구두"이고 `venue_note`는 "ICML 2026 공식 목록(icml.cc 가상 사이트 JSON)에서 제목으로 확인, 구두 id 71166"입니다.
- 라이선스: arXiv abs 페이지의 라이선스는 **CC BY-NC-SA 4.0**입니다(확인 2026-12-26). CC BY가 아니므로 공개본에 논문 그림을 넣지 않습니다. 논문 PDF에 회사 저작권 고지는 없고 "Copyright 2026 by the author(s)"입니다.

## 7. 논문에서 불명확한 곳

1. **한 모델인가 둘인가.** §3.2는 "하나의 통합 모델이 지각과 이해를 한다"고 쓰지만, 학습은 지각 600에폭과 이해 2에폭으로 나뉘고 공개 체크포인트는 Understanding과 Perception이 따로입니다. 표 5는 한 행에 MD-S, DA-2K, VSI-Bench를 함께 적습니다.
2. 일반 능력 평가(그림 6, 표 14)가 **어느 체크포인트**(지각용, 이해용)인지, 평가 프레임 수와 해상도, VideoMME의 자막 사용 여부.
3. λ(식 9), 학습률, 배치 크기, 학습 프레임 수, 블록당 "50M"의 구성.
4. 베이스라인 SenseNovaSI-8B와 InternVL3.5-8B에는 SpatioLM과 **같은 데이터·같은 학습량의 단순 미세조정 기준선이 없습니다**(LoRA는 이해 과제 한 번뿐).
