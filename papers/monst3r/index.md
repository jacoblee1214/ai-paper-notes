---
title: "MonST3R의 표와 식을 다시 검산했습니다: DepthCrafter 우위는 6칸 중 3칸이고, Sintel 평가의 흐름 모델 문제와 식 10 표기 오류가 있습니다"
date: 2026-12-28
venue: "ICLR 2025 스포트라이트"
venue_note: "ICLR 2025 공식 JSON(iclr.cc/static/virtual/data/iclr-2025-orals-posters.json, 2026-12-28)에서 같은 제목의 항목(id 28524, decision Accept (Spotlight), eventtype Poster, Poster Session 3)을 확인했고 OpenReview 주소(forum id lJpqxFgWCM)는 같은 JSON의 paper_url입니다. 분석 판은 arXiv v2(2025-05-08)이고 게재본과 본문 차이는 비교하지 않음."
tags: [동적 장면, 점 지도, 비디오 깊이, 카메라 자세, 4D 재구성, 검증 모드]
paper: "MonST3R: A Simple Approach for Estimating Geometry in the Presence of Motion (arXiv:2410.03825)"
code: "https://github.com/Junyi42/monst3r"
summary: "MonST3R는 DUSt3R를 약 1.4 M 프레임의 동적 영상으로 디코더·헤드만 미세조정하고 흐름 일관성 전역 최적화를 얹어 영상의 깊이와 자세를 풉니다. 표 2의 DepthCrafter 대비 우위는 2024-09판 기준 6칸 중 3칸이고 최신판에서는 1칸입니다. 표 4의 동시 추정 방법 중 최고는 Sintel에서 ATE 한 칸뿐이고, 기준선 행 일부는 원 논문 값과 다릅니다. Sintel 평가의 흐름 모델이 Sintel 학습 단계를 거친 체크포인트일 수 있습니다(추정). 식 10의 카메라 흐름은 표기 오류이고 코드는 정확합니다. 시퀀스가 5–23개라서 칸 단위 우위는 대부분 시퀀스 단위로 확인되지 않습니다."
---

# MonST3R의 표와 식을 다시 검산했습니다

*MonST3R*(Zhang, Herrmann, Hur, Jampani, Darrell, Cole, Sun, Yang, ICLR 2025 스포트라이트, arXiv:2410.03825)는 정적 장면용 DUSt3R를 동적 영상으로 미세조정해 영상의 깊이와 카메라 자세를 풉니다. 이 글은 학습 규모와 식을 숫자로 검산하고, 논문 표를 다시 계산하고, 공식 코드를 정적으로 읽은 기록입니다. 모델 추론, 가중치와 데이터셋 다운로드, 코드 실행은 하지 않았습니다. 논문 그림은 라이선스상 넣지 않았고 우리가 그린 그래프만 실었습니다.

## 1. DepthCrafter를 능가한다는 서술은 어느 판 기준인가

논문은 표 2에서 MonST3R가 비디오 깊이 전용 방법인 DepthCrafter도 능가한다고 씁니다. 표 2의 DepthCrafter 행(Sintel Abs Rel 0.292, Bonn 0.075, KITTI 0.110)은 DepthCrafter 논문 v1(2024-09) 표 1의 값과 칸마다 일치합니다.

![표 2: MonST3R와 DepthCrafter 두 판의 Abs Rel](images/own_depthcrafter_versions.png)

그래프: 논문 표 2와 DepthCrafter 두 판의 표 1을 우리가 옮겨 그렸습니다.

- 2024-09판 대비 MonST3R는 6칸(세 데이터셋 × Abs Rel, δ<1.25)에서 3승 3패입니다. Sintel 두 칸과 Bonn δ에서 집니다.
- 최신판(v2: 0.270 / 0.071 / 0.104)과 비교하면 1승 4패 1무입니다. Bonn Abs Rel만 이기고 KITTI Abs Rel은 0.104로 같습니다.
- scale 정렬만 쓰는 블록의 6전 6승은 DepthCrafter가 이동 불변 깊이를 내기 때문에 생긴 범주 차이입니다. DepthCrafter의 Abs Rel은 이동 정렬을 빼면 Sintel +137%, Bonn +189%, KITTI +28%로 나빠지고 MonST3R는 +3%대입니다. 이는 MonST3R가 한 척도로 일관된 기하를 낸다는 증거이지 DepthCrafter보다 정확하다는 증거가 아닙니다.
- 표 2에서 ChronoDepth의 Sintel Abs Rel은 0.687인데 DepthCrafter 논문 표에는 0.587입니다. 나머지 기준선 칸은 모두 같아서 오타로 보입니다.

평가 시퀀스는 Bonn 5개, KITTI 13개, Sintel 23개입니다. Bonn 5개는 한 방법이 5개 모두에서 이겨도 양측 부호 검정 p가 0.0625라서 시퀀스 단위로는 5% 유의에 도달할 수 없습니다. 시퀀스별 짝 차이의 변동이 평균의 c배라고 가정하면 Bonn의 DepthCrafter 대비 우위(상대 16%)는 c가 0.18 이하일 때만 z ≥ 2이고 KITTI(5.5%)는 0.10 이하일 때만입니다. 이 c는 가정입니다.

## 2. 자세 표: "동시 추정 방법 중 최고"는 어디까지인가

![표 4 기준선별 칸별 승패](images/own_pose_cell_winloss.png)

그래프: 표 4에서 값이 있는 칸만 셌습니다. 별표는 정답 내부 파라미터를 입력으로 쓰는 방법입니다.

- 논문 §4.3은 깊이·자세 동시 추정 방법 중 Sintel과 ScanNet에서 가장 정확하다고 씁니다. ScanNet은 3칸 모두 맞지만 **Sintel은 ATE만 최고**이고 RPE 병진(0.042 대 CasualSAM 0.035)과 회전(0.732 대 0.615)은 CasualSAM이 낫습니다. TUM에서는 ATE가 CasualSAM(0.045)보다 64% 높습니다(0.074).
- 정답 내부 파라미터를 쓰는 LEAP-VO에는 5승 4패입니다. ATE는 Sintel +21%, TUM +61%, ScanNet −2.9%입니다.
- 표 4의 Sintel 기준선 행을 LEAP-VO 논문 표 2(같은 14개 장면)와 대조하면 DROID-SLAM 행은 같지만 DPVO ATE는 0.115 대 0.076, LEAP-VO ATE는 0.089 대 0.037입니다. 일부 행이 다시 잰 값으로 보이고 표에 표시가 없습니다. LEAP-VO 자기 보고(0.037)를 쓰면 MonST3R(0.108)는 2.9배 나쁩니다. 평가 프로토콜 차이가 원인일 수 있어 우열은 단정하지 않습니다.
- 같은 모델을 다른 논문(π³)이 다시 쟀을 때 시퀀스 스케일 정렬의 Abs Rel이 자기 보고보다 Sintel +15.7%, Bonn +10.8%, KITTI +0.9%입니다.

![재측정 간극](images/own_remeasure_gap.png)

그래프: π³ 논문의 MonST3R 재측정 Abs Rel을 MonST3R 자기 보고와 비교한 상대 차이입니다.

## 3. 식과 공개 코드

- **식 10(카메라 운동 흐름)은 표기 오류입니다.** 점 3개와 카메라 두 대로 정답 투영과 비교하면 식 2와 공개 코드(R_{t′}^⊤R_t, R_{t′}^⊤(T_t − T_{t′}))는 오차 0이고, 식 10은 c2w 규약에서 최대 173.5 픽셀, w2c 규약에서 6.3 픽셀 어긋납니다.
- **식 12(마스크 갱신)는 코드에서 찾지 못했습니다.** 마스크는 초기화 때 쌍별 최소–최대 정규화 후 0.35로 한 번 만들어지고 세 forward 함수는 읽기만 합니다. 식 3의 절대 임계 α는 코드에 없습니다.
- **Sintel 평가의 흐름 모델.** 공개 코드는 Sintel 평가에서만 `raft-sintel.pth`(RAFT v1)를 로드합니다. 저장소 안의 RAFT 학습 스크립트에서 `raft-sintel` 단계는 Sintel training(clean, final)을 학습에 씁니다. 이 체크포인트가 그 스크립트의 산물이라면(체크포인트는 열지 않은 추정) 평가 시퀀스의 정답 흐름으로 학습한 모델이 마스크와 흐름 손실을 만듭니다. 표 5의 흐름 손실(ATE +29.6%)·마스크(+22.2%) 절제가 모두 Sintel이라 이 이득이 일반적인지는 확인되지 않았습니다.
- **정렬 방식.** 비디오 깊이의 scale & shift는 L1을 Adam(lr 1e-4, 1000회)으로 근사합니다. 합성 깊이로 확인하면 이동 3 m 출력의 복원 이동이 0.14 m에 그쳐 중앙값 정렬(Abs Rel 0.155)과 거의 같습니다(0.149). 지표는 유효 픽셀 수 가중 평균입니다.
- **하이퍼파라미터.** KITTI 평가 명령은 흐름 손실을 끄고(`--flow_loss_weight 0`) 병진 가중을 1e-3으로 둡니다. 영상당 하나의 초점거리를 공유하고, 자세 평가에서 실패한 시퀀스는 건너뛰고 남은 것만 평균합니다.

## 4. 학습 규모는 논문과 맞습니다

표 1의 비율 50/25/5/20%는 공개 학습 명령의 쌍 수(10,000 / 5,000 / 1,000 / 4,000)와 정확히 일치합니다. 프레임 1,366,000개, 장면 1,129개, 25 에폭 × 20,000 = 50만 쌍은 DUSt3R 사전학습이 본 쌍(약 48.3 M)의 1.04%입니다. 인코더를 얼리면 학습 대상은 268.07 M으로 전체 571.17 M의 46.9%입니다. 공개 학습 명령은 50 에폭(논문 25)이고 학습 데이터의 실제 영상은 Waymo 하나(20%)입니다. 표 5에서 미세조정은 Sintel ATE를 0.354에서 0.108로 줄이지만 단일 실행입니다.

## 5. 인용할 때

- DepthCrafter 우위는 기준 판을 적어야 합니다(2024-09판 3/6칸, 최신판 1/6칸).
- "동시 추정 방법 중 Sintel 최고"는 ATE 한정입니다.
- Sintel 결과는 흐름 모델 문제가 해결되기 전에는 일반화해 인용하지 마세요.
- 모든 표가 단일 실행이고 시퀀스가 5–23개입니다. 시퀀스 단위 우열은 대부분 확인되지 않았습니다.

재계산 스크립트와 결과는 `analysis/monst3r_checks.py`와 `analysis/monst3r_checks_results.json`에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: MonST3R (arXiv:2410.03825)](analysis/01_paper_analysis.md)
- [02. 계보, 후속 문헌, 이 저장소의 다른 분석과의 관계](analysis/02_prior_work.md)
- [03. 검산: 식, 계산량, 표 재계산, 통계 점검](analysis/03_analysis.md)
- [04. 논문 대 공개 코드 대조, 라이선스, 학회, 주장 검증](analysis/04_code_verification.md)
