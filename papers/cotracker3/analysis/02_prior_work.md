# 02. 계보와 관련 분석

## 계보

- **PIPs**(2022): 상관 지도 + 반복 갱신의 창 기반 점 추적. 합성 데이터 학습의 출발점.
- **TAP-Vid, TAPIR**(2022–23): 벤치마크와 전역 매칭 + 시간 정제.
- **CoTracker**(2023–24): 트랙 N개를 한 트랜스포머에서 함께 추적, 프록시 토큰, 창 펼쳐 학습. 이 저장소 `../cotracker/`에서 분석했고 이번 논문의 직계 선행입니다.
- **LocoTrack**(2024): 4D 상관 볼륨 + 전역 매칭 제거. CoTracker3가 4D 상관을 가져온 출처입니다.
- **TAPTR**(2024): DETR식 질의 디코더.
- **BootsTAPIR**(2024): TAPIR에 실영상 1,500만 개 자기 학습(증강, EMA, 손실 마스크 셋).
- **CoTracker3**(2024-10): 위 요소를 합치고 교사 여럿의 의사 라벨로 실영상 15k개를 학습.
- 이후: DELTA, SpatialTrackerV2, TAPIP3D 등 3D 추적은 CoTracker3를 2D 기준선으로 씁니다(`../point4d/`의 표 2).

## 구성 요소별 출처

| 요소 | 출처 | CoTracker3에서의 변화 |
|---|---|---|
| 반복 갱신, 합성곱 특징, 상관 | PIPs | 4단계 피라미드, 반경 3 |
| 4D 상관(질의 격자 x 추정 격자) | LocoTrack | 전용 모듈 대신 MLP 하나(코드에서는 단계 사이 가중치 공유, 논문에 서술 없음) |
| 트랙 축 어텐션 + 프록시 토큰 | CoTracker | 트랜스포머 깊이 6+6에서 3+3 그룹으로 절반(`03` §2) |
| 펼쳐 학습(online) | CoTracker | 그대로, 창 16 |
| 전역 매칭 | TAPIR, BootsTAPIR, LocoTrack | 제거(절제 없음) |
| 실영상 의사 라벨 | BootsTAPIR, DDFlow류 증류 | 교사 여럿 + SIFT 질의 + 증강·마스크·EMA 없음 |
| 신뢰도 | TAPIR 계열 | 반복마다 갱신하는 head, 의사 라벨 단계에서 동결 |

## 가까운 대안과 대비

| 대안 | 실영상 규모 | 절차 | 이 논문과의 차이 |
|---|---|---|---|
| BootsTAPIR | 15M | 자기 학습 + 증강 + 손실 마스크 3종 + EMA + 합성 정답 병행 | 규모 1,000배, 합성 정답을 계속 섞음 |
| Refining pre-trained motion models(Sun 2024) | 사전 생성 소형 세트 | 색 불변성, 순환 일관성 신호 | 교사 예측 대신 광도 신호, 빨리 포화 |
| 이 논문 | 15k(최대 100k 곡선) | 교사 여럿 + 고정 임의 교사 + SIFT | 합성 정답을 미세조정에서 쓰지 않음 |

## 이 저장소의 이웃 분석과의 관계

| 분석 | 관계 |
|---|---|
| `../cotracker/` | 선행 논문(CoTracker). 그쪽 03에서 판(v1–v3) 간 수치가 바뀌고 표 수치가 2023-12 체크포인트의 값이라는 점을 찾았습니다. 이번 논문의 표 1·2의 "CoTracker" 행(DAVIS δ 76.1, RoboTAP 70.6)이 공식 README의 CoTracker2.1 값과 같아, 비교 기준선이 ECCV 판의 수치가 아니라 이후 재학습 체크포인트일 가능성이 큽니다(`03` §7). |
| `../point4d/` | 3D 점 추적 논문. 표 2에서 DA3 + CoTracker3를 2D 기준선으로 씁니다. CoTracker3의 창 단위 처리가 긴 영상 비교의 기준이 됩니다. |
| `../fm4d_memory/` | 4D 모델의 기억 벤치마크. 추적기를 정답 생성에 쓰는 평가 설계와 같은 계열입니다. 다만 그쪽은 SAM2 추적을 쓰므로 CoTracker3 자체와는 직접 연결이 없습니다. |
| `../dinov2/` | 자기 지도 특징. 점 추적의 특징 합성곱 대신 사전학습 특징을 쓸 가능성이 있는 비교 대상입니다. 이 논문은 특징으로 PIPs식 합성곱을 쓰고 비교하지 않았습니다. |
| `../molmomotion/` | 점 궤적 예측 논문으로, 2D 추적에 CoTracker3 후속(AllTracker)이 만든 의사 라벨을 씁니다. 이 논문의 의사 라벨 모델과 같은 "자동 라벨러 위에 쌓은 모델" 구조이고, 라벨 오차를 독립 정답 없이는 잴 수 없다는 점도 같습니다. |

## GitHub·자료 표 (2026-12-28 확인)

| 자료 | 주소 | 라이선스 | 별 / 규모 | 상태 |
|---|---|---|---|---|
| 공식 코드 | `facebookresearch/co-tracker` | CC BY-NC 4.0(`LICENSE.md`, GitHub API는 NOASSERTION; README: Particle Video Revisited MIT, TAP-Vid·LocoTrack Apache-2.0) | 5,251 | 마지막 push 2026-03-03, 분석한 커밋 `82e02e8`(2025-01-21) |
| 체크포인트 | HF `facebook/cotracker3` (`baseline_*`, `scaled_*`) | cc-by-nc-4.0 | 파일 하나 약 101.7 MB | 받지 않음 |
| Kubric 학습 데이터 | HF `facebook/CoTracker3_Kubric` | apache-2.0 | 6,000 시퀀스, 512x512, 120프레임, 약 1.9 TB | 받지 않음 |
| 의사 라벨용 실영상 | 없음 | 해당 없음 | 공개되지 않음(`RealDataset`이 생성 시 예외를 던짐) | 직접 수집해야 함 |
| 프로젝트 페이지 | `cotracker3.github.io` | | | 확인만 |
