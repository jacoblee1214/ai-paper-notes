# 02. 계보와 이후 문헌

## 1. 구성 요소별 출처

| TAPIR의 요소 | 출처 | 새로 한 것 |
|---|---|---|
| 프레임별 전역 비용 볼륨, 히트맵 soft argmax, 가림 헤드 | TAP-Net(TAP-Vid 논문 §6, 2022) | 불확실성 로짓 추가(식 1), 모든 반복에 같은 손실 |
| 국소 7×7 점수 지도 피라미드, 반복 정제, MLP-Mixer | PIPs(Harley 외, ECCV 2022) | 사슬 초기화 제거, 8프레임 청크 제거(깊이별 합성곱), stride-4를 학습 때부터 사용 |
| TSM-ResNet-18 백본 | TAP-Net, Lin 외(TSM) | 공개 모델은 인스턴스 정규화 ResNet으로 교체(§6) |
| Kubric MOVi-E 합성 학습 | Kubric(Greff 외, 2022), TAP-Vid | 카메라 패닝을 넣은 Panning MOVi-E 10만 개 |
| 평가 | TAP-Vid(DAVIS 30, Kinetics, RGB-Stacking, Kubric) | 고해상도 평가(영상 피라미드) |
| 불확실성 | 새 요소(§3.1) | 자기 지도형 목표: 모델 예측이 δ보다 먼지 |

계보: Particle Video(2008) → PIPs(2022)와 TAP-Vid + TAP-Net(2022) → **TAPIR(2023-06)** → RoboTAP(TAPIR 궤적으로 조작 모방, 공식 README가 데이터셋 265영상을 호스팅) → BootsTAPIR(2024, 실영상 자기 학습) → TAPNext, TAPNext++(공식 README가 안내하는 이후 체크포인트, 다음 토큰형 추적).

## 2. 가까운 대안과 구분

- **PIPs**(청크 단위 사슬)는 가림에서 사슬이 끊기고 병렬화가 안 됩니다(§1). TAPIR는 사슬을 전역 매칭으로 바꿉니다.
- **CoTracker**(`../cotracker/`)는 TAPIR와 달리 점들을 한 트랜스포머에서 함께 추적하며 8프레임 창을 겹쳐 온라인으로 갑니다. 이 폴더의 `03` §2(점마다 독립 처리인 TAPIR는 질의 수에 계산이 선형)와 대비됩니다.
- **OmniMotion**(테스트 시간 최적화)과 **MFT**(광류 사슬)는 학습형 단일 점 추적기와 다른 축입니다. CoTracker의 표 1에서 TAPIR와 같이 비교됩니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 | 확인한 내용 |
|---|---|---|
| `../cotracker/` | 직접 비교 기준선. CoTracker 표 1이 TAPIR 수치를 가져다 씀 | CoTracker의 TAPIR 행 DAVIS first 56.2/70.0/86.5, strided 61.3/73.6/88.8은 이 논문 표 3·표 2(Panning)와 같습니다. RGB-S first는 60.3/74.1/85.5로 이 논문의 표 3(55.5/69.7/88.0)과 다릅니다. CoTracker는 RGB-S에서 5프레임마다 하나만 남기는 처리를 쓴다고 캡션에 적었고, 출처 설명이 없는 별도 측정으로 보입니다(`../cotracker/analysis/03` §2) |
| `../cotracker3/` | TAPIR를 **교사**로 씀(의사 라벨) | CoTracker3 표 1의 TAPIR 행(Kinetics 49.6/64.2/85.0, RGB-S 55.5/69.7/88.0, DAVIS 56.2/70.0/86.5)은 이 논문 표 3(Panning)을 그대로 옮긴 값입니다. 파라미터 31M은 공개 체크포인트 31.07M(`03` §3)과 맞고 이 논문 표 1의 29.3M과는 다릅니다. 학습 코드에서 TAPIR 교사는 가려진 점 항을 건너뜁니다(`../cotracker3/analysis/04` D4) |
| `../point4d/` | 2D·3D 점 추적 계보의 일부 | 계보 문장에서 TAPIR/CoTracker3를 같은 줄로 묶습니다(`../point4d/analysis/02`) |

## 4. 이후 문헌이 확인·수정한 내용

- **데이터로 더 좋아진다는 것은 확인됐습니다.** 공식 저장소 README의 표(DAVIS first AJ): TAP-Net 33.0 → TAPIR 58.5 → BootsTAPIR 62.4 → TAPNext 65.25 → TAPNext++ 65.6(512×512는 67.0). 같은 표에 TAPIR의 DAVIS strided 63.3, Kinetics first 50.0이 있습니다.
- **프록시 계보와의 차이:** TAPIR 이후 CoTracker는 점들 사이 상호작용을, BootsTAPIR는 실영상 자기 학습을, CoTracker3는 4D 상관과 의사 라벨을 더했습니다. TAPIR의 구조적 상수(점마다 독립 정제, 질의 계산량 선형)는 유지됩니다.
- **공개 버전과 논문 버전의 차이는 이후 문헌에서 구분 없이 쓰입니다.** CoTracker3의 TAPIR 행은 논문 표 3의 값을 쓰면서 파라미터 31M(공개 체크포인트)을 적어, 한 행에 두 모델이 섞여 있습니다(`03` §3, §6).

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arXiv:2306.08637 | arXiv 비독점 배포 라이선스(기본값, CC 아님) | v2 2023-08-30, ICCV 2023(IEEE DOI 10.1109/ICCV51070.2023.00923, pp. 10027–10038) |
| 공식 코드 | github.com/google-deepmind/tapnet | Apache-2.0 | 별 2,313, 마지막 push 2026-11-02, `ceedd60`, 생성 2022-11-03, 크기 약 6.5 MB(얕은 clone) |
| 체크포인트(TAPIR panning) | storage.googleapis.com/dm-tapnet | Apache-2.0(README) | Jax .npy 124,307,770 B, PyTorch .pt 124,348,474 B, TAP-Net 33.5 MB, BootsTAPIR v2 .pt 218.9 MB. 받지 않음(헤더 크기만 확인) |
| TAP-Vid 평가 데이터 | 저장소 `tapnet/tapvid` 안내 | 주석 CC BY 4.0(TAP-Vid 논문 §3) | 받지 않음. TAP-Vid-Kinetics는 YouTube 영상을 직접 받는 스크립트 |
| 프로젝트 페이지 | deepmind-tapir.github.io | | |
