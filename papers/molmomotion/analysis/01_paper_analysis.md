# 01. MolmoMotion 논문 분석

*MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction* (Zhang, Zheng, Yang, Argus, Soraki, Han, Anderson, Li, Liu, Duan, Ren, Zhang, Krishna 외 13명; Allen Institute for AI, University of Washington, UNC-Chapel Hill). 분석 판은 **arXiv v2 (2026-10-19, 30쪽, 22.5 MB)** 입니다. v1은 2026-06-17입니다.

## 0. 판본, 학회, 자료

- **v1 대 v2:** 본문 숫자(표 1, 2, 3, 6, 7, 그림 7)는 같습니다. 달라진 것은 관련 연구 한 문단("Trajectory representations and recent world-action models": TrajViT, TrajTok, 3DPWM, PointZero, EgoWAM, ModAR 추가), 참고문헌 7개, 감사의 글 한 사람입니다(v1 PDF 텍스트와 줄 단위로 대조, 인용 번호 제거 후).
- **학회:** NeurIPS 2026 **스포트라이트**. 공식 목록 `neurips-2026-orals-posters.json`에서 제목으로 찾았고(2026-12-24), id 149894, decision "Accept (spotlight)", Atlanta Poster Session 5, 주소 `neurips.cc/virtual/2026/poster/149894`, OpenReview `mRzgdbaTNp`입니다. 목록의 저자는 10명이고 arXiv 저자 13명 중 Taira Anderson, Shuo Liu, Jiafei Duan이 빠지고 "Jason Ren"으로 적혀 있습니다(Zhongzheng Ren으로 보임). 목록 JSON은 확인 뒤 지웠습니다.
- **자료:** 코드 `github.com/allenai/molmo-motion`(Apache-2.0, 커밋 `ab7c5f4`), 가중치 `allenai/MolmoMotion-4B-H3-F30`, `-H1-F32`(둘 다 **자기회귀(AR) 변형만** 공개, 흐름 정합(FM) 변형 코드와 가중치는 저장소에 없음), 데이터 `allenai/molmo-motion-1m`, 벤치마크 `allenai/PointMotionBench`. 영상은 재배포하지 않고 재구성 스크립트로 받습니다.

## 1. 문제

초록과 §2.1: 기준 시각 t0에서 물체 위의 2D 질의 점 N개와 그 3D 위치(카메라 좌표), 짧은 RGB 이력 H프레임, 행동을 묘사한 문장 a가 주어지면, 앞으로 T스텝의 각 점의 3D 위치를 t0 카메라에 고정된 세계 좌표(미터)로 예측합니다. 논문의 논거(§1)는 물체에 붙은 3D 점이 종류에 무관하고, 시점에 안정적이며, 다운스트림(로봇 계획, 영상 생성)에 바로 쓸 수 있다는 것입니다.

## 2. 방법

| 구성 | 내용 | 위치 |
|---|---|---|
| 입력 인코딩 | Molmo2-4B(SigLIP2 ViT 378x378, 연결기 3x3 풀링, Qwen3-4B) 이미지 토큰 + 텍스트 토큰 + 앵커 프레임 특징 지도에서 이중선형 샘플링한 점 토큰 | §2.2, 부록 D.1 |
| 좌표 | 첫 질의점을 앵커로 한 상대 좌표 δ = p − p_anc, 미터 | §2.2 |
| AR 변형 | 상대 좌표를 1 mm로 양자화해 텍스트로 직렬화, 다음 토큰 손실 | §2.2, D.2 |
| FM 변형 | DiT 36블록 + LM 모든 층 교차 어텐션, 직선 보간 δτ=(1−τ)ε+τδ (식 3), 속도 회귀 손실 (식 4), 10단계 오일러 (식 5) | §2.2, D.4 |
| 학습 | 1단계 40K 스텝(N=8, T=8, H=3), 2단계 10K 스텝(T=32, H=3과 H=1 두 가지), H100 16장, 배치 256 | §4.1, D.3 |
| 의사 라벨 파이프라인 | LLM(Qwen3-0.6B)으로 물체구 추출, MolmoPoint로 2D 점, SAM3 마스크, K-means 100점, AllTracker 2D 추적, ViPE 깊이·자세로 3D 들어올리기, 신뢰도 가중 필터·평활(식 1, 2), 움직임 구간 자르기 | §3.1, 부록 B |
| 데이터 | MolmoMotion-1M(영상 1.16M개에서 약 1M 클립, 동사 736개, 물체 5,692개), PointMotionBench(742클립, 물체 111종, 동작 61종) | §3, 부록 C |

## 3. 실험과 근거 위치

| 주장 | 근거 | 우리 판정(상세는 03, 04) |
|---|---|---|
| PointMotionBench에서 기존 방법을 크게 앞선다 | 표 1 (3개 하위 집합, ADE·FDE·PWT) | 9칸 중 8칸 승. 진 칸은 객체 메시를 입력으로 받는 방법 대비 HOT3D FDE. WorldTrack에서는 Static 대비 14% 감소로 작음(C1) |
| 자명한 기준선이 학습된 기준선과 비슷하거나 낫다 | §4.1, 표 1 | 맞음. 픽셀 영상 모델 2개가 6칸 모두 Static보다 나쁨(C2) |
| 3프레임 이력이 대체로 낫다 | §4.1 | DAVIS에서는 AR·FM 모두 1프레임이 낫다(C5) |
| 언어 지시와 앵커 상대 좌표가 가장 큰 기여 | 표 6, 부록 E | 언어 제거 시 ADE +45–54%. 그러나 언어 없는 모델은 WorldTrack에서 Static보다 나쁘고, 캡션이 실제 움직임을 본 뒤 쓰였다(C4, D4) |
| 로봇 조작에 전이된다 | 그림 7a (MolmoSpaces 성공률 56.0% → 76.3%), 그림 7b (DROID L2) | 표본 수·시드 미보고, 에피소드 수 불일치(C6, D6, D7) |
| 영상 생성 운동 품질을 높인다 | 표 2 (VBench 5개 차원) | 차이 대부분 0.001–0.011, 분산 없음(C7) |
| FM이 AR보다 약 150배 빠르다 | 표 7 | 148.4/1.1 = 135배. 공개 가중치는 AR뿐(C8) |

## 4. 한계(논문이 쓴 것)

§6: 점 8개만 쓰므로 조밀한 형상, 세밀한 구조, 복잡한 변형 움직임을 표현하지 못함, 폐루프 실로봇 평가 없음. 부록 E: N=16은 컨텍스트 길이 때문에 쓰지 못함.

## 5. 우리가 본 한계(요약)

1. 의사 라벨의 오차를 독립 3D 정답으로 잰 수치가 없습니다(§3.1은 SpatialTrackerV2보다 "더 정확하다"고만 씀). 벤치마크 DAVIS 90개의 정답도 같은 파이프라인이 만들었습니다.
2. 벤치마크의 캡션은 실제 클립 움직임을 본 뒤(모델이 쓰고 사람이 검수, DAVIS는 사람이 직접) 쓰였습니다. "목표 조건"이라기보다 결과 묘사입니다.
3. 학습 클립 대부분이 1초 안팎이어서 2초 예측은 조작 코퍼스의 7–12%만 끝까지 감독합니다.
4. 논문 인쇄값과 공개 자료의 클립 수가 어긋납니다(HOT3D 497 대 2,475).
5. 표본 오차, 시드, 분산이 어디에도 없습니다.
