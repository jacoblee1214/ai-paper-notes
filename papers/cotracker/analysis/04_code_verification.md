# 04. 논문 대 공식 코드, 주장 검증

작성일 2026-12-04. 공식 코드 `facebookresearch/co-tracker`를 `repo/`에 `--depth 1`로 받아 **정적으로만** 읽었습니다(실행, 설치, 체크포인트 다운로드 없음).

## 0. 어느 코드가 어느 논문 판인가

| 코드 | 해시, 날짜 | 대응 | 근거 |
|---|---|---|---|
| `v1.0` 태그 | `8d364031` (2023-10-30) | 논문 v1 | README: "old version", `build_cotracker_stride_4_wind_8`에 "model used to produce the results in the paper". 프록시 없음 |
| `cotracker2.pth` 체크포인트와 그 시절 코드 | CoTracker2 (2023-12-27) | 논문 v2, 그리고 v3의 표 1 수치 | README 소식 "See the updated paper", v2 표 1과 v3 표 1의 DAVIS 값이 같음(`03` §2.2) |
| `cotracker2v1_release` 브랜치 | `397836a` (2024-09-25) | CoTracker2.1. **논문 v3 표와 다른 재학습 가중치** | README: "fixed some bugs and retrained the model after updating the paper" |
| `main` | `82e02e8` (2025-01-21) | CoTracker3 중심. CoTracker2 코드도 남아 있음 | `build_cotracker(..., v2=True)` |

아래 대조는 구조는 `main`의 `cotracker.py`(CoTracker2, 릴리스 브랜치와 평가기가 다름, D4), 평가기는 릴리스 브랜치, 학습은 `v1.0`의 `train.py`를 읽었습니다. **v3 논문의 학습 코드(CoTracker2용)는 공개 저장소에 없습니다**(main은 CoTracker3 학습 스크립트로 바뀌어 있음, D7).

## 1. 라이선스

- 저장소 `LICENSE.md`: **Attribution-NonCommercial 4.0 International(CC BY-NC 4.0)**. GitHub API는 `NOASSERTION`. README "License": "대부분 CC-BY-NC, Particle Video Revisited는 MIT, TAP-Vid는 Apache 2.0".
- 가중치(HF `facebook/cotracker`, `facebook/cotracker3`): 카드 라이선스 **cc-by-nc-4.0**. v1 가중치(`dl.fbaipublicfiles.com`)는 저장소 라이선스.
- **비상업 한정**입니다. 연구와 교육에는 쓸 수 있고 상업 제품에는 못 씁니다. 코드 파일에는 `Copyright (c) Meta Platforms, Inc.` 헤더가 있습니다(코드의 헤더이고, 논문 PDF에는 저작권 고지가 없음, README의 라이선스 절 참고).

## 2. 평가 코드 확인 (표 1, 7의 방식)

- **지표**(`eval_utils.py` `compute_tapvid_metrics`): 모든 지표는 영상별로 계산하고 벤치마크 값은 영상 평균. 정의는 `03` §2.4. 코드 주석에 `issues/20`의 버그 수정이 있습니다(TAP-Vid 평가 정의 수정, 논문과의 영향은 확인 못 함).
- **질의 방식:** `queried_first=not "strided" in dataset_name`. strided는 `inv_video = video.flip(1)`로 역방향을 한 번 더 돌려 합칩니다(`evaluator.py`). 논문 §4의 설명과 같습니다.
- **지원 점:** `EvaluationPredictor(grid_size=5, local_grid_size=8, single_point=True, n_iters=6)`. `single_point=True`이면 질의 점마다 `_process_one_point`로 **따로** 모델을 돌리고, 질의 1 + 국소 8x8 + 전역 5x5 = 90트랙을 넣습니다. 논문의 25 + 64와 일치합니다. 릴리스 브랜치와 v1.0은 질의 프레임부터 영상을 자릅니다(`video[:, t:]`, `query[0,0,0] = 0`). 지원 점이 질의 프레임에서 시작하므로 정답 점 누출은 없습니다.
- **v1.0 기본값은 다릅니다:** `grid_size=6, local_grid_size=6`(36 + 36점, 논문 v1 설정이며 v3의 25 + 64가 아님).

## 3. 논문 대 코드 차이 (D1–D11)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | §3.2: 일반 트랙은 **프록시에만 교차 어텐션**하고 서로는 아님, 비용 O(NK + K² + T²) | `EfficientUpdateFormer`: 한 층에 ① 프록시←점 교차(`space_virtual2point_blocks`) ② 프록시 자기어텐션(`space_virtual_blocks`) ③ 점←프록시 교차(`space_point2virtual_blocks`) 세 블록을 6층 둡니다. 정보가 **점 → 프록시(64) → 점** 두 번 오가는 병목(Set Transformer식)이고 점→프록시만 있는 것이 아닙니다 | 계산량 차수는 같음(`03` §3.1은 코드 구조로 계산). 트랙 축 블록이 18개(31.9 M, 트랜스포머의 75%)라서 §4.2의 "여섯 개의 교차 층"과 규모가 다름 |
| D2 | §4.2: 교차 층을 시간 층 12개로 바꾼 재학습 모델. 표 4 캡션: "단일 점, 지원 점 유무" | 재학습 시간 전용 모델의 구성이나 체크포인트가 없음. 표 4의 DAVIS "no joint"(55.6/70.1/83.0)는 표 7의 "지원 점 없음" 행과 같음 | 표 4의 DAVIS 열은 재학습 모델이 아니라 같은 모델에서 지원 점만 뺀 값일 가능성. 확인 불가(`03` §2.2) |
| D3 | 식 1: 입력 = (상대 변위, v̂, Q, C, η(상대 변위)) + η'(P̂_1) + η'(t), P̂_1 = 트랙 시작 위치 | 입력 456 = 변위 임베딩 130 + 상관 196 + 트랙 특징 128 + **마스크 1 + 가시 로짓 1**. 상대 변위의 기준은 `coords[:, 0:1]` = **그 창의 첫 프레임** 현재 추정(영상의 첫 프레임이나 질의 위치가 아님). 위치 인코딩은 모델 해상도 격자의 2D sincos를 `coords[:, 0]`에서 쌍선형 샘플 | 식 1의 P̂_1은 창의 첫 프레임 위치로 읽어야 함. 마스크 입력은 논문 식에 없고 부록 D에 설명(창 간 전달) |
| D4 | §4: "first"는 질의 시점부터 인과적으로 예측 | 릴리스 브랜치·v1.0 평가기: 질의 프레임에서 영상을 자름. **`main`의 평가기(CoTracker3용)**: `start_ind = 0`이라 영상을 자르지 않고, 지원 점 질의 시간 채널이 `zeros_like`(프레임 0)이며 국소 격자 중심은 질의 프레임의 좌표 | `main`으로 논문 수치를 재현하려 하면 설정이 다름. 논문 재현에는 릴리스 브랜치 코드 사용 |
| D5 | 표 1 캡션: RGB-S에서 **5프레임마다 하나만 남긴 영상**으로 평가 | 공식 평가 코드(`tap_vid_datasets.py`, `evaluate.py`)에 이 처리가 없음(grep). README 재현값 RGB-S δ 73.4는 논문 83.3보다 9.9 낮음 | 논문 RGB-S 수치는 현재 코드로 재현 못 함. 원인은 확인하지 못한 가설(프레임 수 처리). 기준선이 같은 처리를 했는지도 논문에 없음 |
| D6 | 표 6: 프록시 0, 32, 64, 128 비교, 0은 최대 9.4k트랙 | CoTracker2 코드의 `EfficientUpdateFormer`는 항상 프록시를 붙임. 프록시를 뺀 전체 자기어텐션 경로는 v1.0의 `UpdateFormer`(timm `Attention`)에만 있음. CoTracker2의 `Attention`은 유사도와 softmax를 **명시적으로** 만들고 fused 어텐션을 쓰지 않음 | "0 프록시" 값은 공개 코드로 재현 불가. 메모리 이득(7.4배)은 어텐션 구현에 의존(`03` §3.2) |
| D7 | 식 2: ‖P̂ − P‖(노름), 가시 손실은 교차 엔트로피 | v1.0 `train.py`: `sequence_loss`는 좌표별 절대 오차의 평균(L1, 노름이 아님), 가시 손실은 **양성·음성 균형 교차 엔트로피에 x10**(`balanced_ce_loss`). `main`의 `train_on_kubric.py`는 CoTracker3용: 위치 손실 x0.05, BCE, 신뢰도 손실 | 논문 식 2의 형태와 가중치가 코드와 다름. v3(CoTracker2) 학습 코드는 저장소에 없음 |
| D8 | 부록 D: 학습 시퀀스 6,000개(v3), 배치당 768트랙. v1: 시퀀스 11,000개, 256점 | v1.0 `train.py` 기본값: `traj_per_sample=768`, `num_steps=200000`, `batch_size=4`, `sequence_len=8`. README 학습 명령은 `--batch_size 1 --sequence_len 24`, 50,000 반복 | 논문 v1 본문의 256점과 코드 기본값 768이 다름. README 명령이 논문 설정 |
| D9 | §4: 시험 시 M=6 | 평가기 `n_iters=6`, 학습 `train_iters=4` | 일치 |
| D10 | 초록·§1: "online 알고리즘, 인과적" | 오프라인 API(`model(video, queries)`)는 영상 **전체의 특징 맵을 한 번에** 계산(`self.fnet(video.reshape(...))`)하고 창 단위로 트랜스포머를 돌림. 온라인 모드(`is_online`, `init_video_online_processing`)는 CoTracker2에서 추가. **창 안에서는 시간 어텐션이 양방향**(8프레임 모두를 봄)이라 인과성은 창 단위 | 한 프레임의 출력은 앞으로 최대 T−1 = 7프레임(겹침 4)의 영상을 본 뒤 확정. 실시간 로봇 제어에는 지연이 있음 |
| D11 | §3.3: 창 수 J = ⌈2T'/T − 1⌉ | `num_windows = (T−S+step−1)//step + 1`, T'=24, 56, 100, 300에서 5, 13, 24, 74로 일치 | 일치 |

일치 확인: 상관 특징 196차원, 가시 여부는 마지막에 한 번 σ(W Q^(M)) (`vis_predictor`, 반복 중에는 초기 로짓 10으로 고정), 다음 창 초기화(`replicate` 패딩으로 마지막 값 복사), Q 재초기화(시작 위치 특징을 `repeat`해 창마다 넘기고 창 안에서 갱신된 특징은 저장하지 않음), CNN 구조(PIPs식, 128채널, stride 4), 파라미터 45.5 M(공식 수치 없음, `03` §1.1).

## 4. 주장 검증 (C1–C9)

| 번호 | 논문 주장 | 위치 | 검증 | 결과 |
|---|---|---|---|---|
| C1 | 단일 GPU에서 70k점을 함께 추적 | 초록, 표 6 | 근사 메모리 모델: 프록시 구조의 한도 약 70k(상관 볼륨 N x HW가 지배). 논문 69.2k와 1% 안, 실행 안 함 | 조건부 지지. 해상도 384x512, 창 8, 80 GB. 메모리 이득은 어텐션 구현 의존(D6) |
| C2 | 함께 추적하면 정확도가 크게 오른다 | 초록, 표 4, 7 | DAVIS의 이득은 **지원 점 문맥**(AJ +6.6, σ_d ≤ 16에서 z > 2). 트랙 어텐션만의 이득은 v2 (g 대 a)에서 AJ −0.7. 기준선 값이 판마다 크게 바뀜 | 지원 점 효과는 지지. "트랙 어텐션 자체"의 효과는 불분명(D2) |
| C3 | TAP-Vid-DAVIS 최고 | 표 1 | 격차 AJ +4.6–6.0, δ +5.7. README 재현 δ 74.6(논문 75.7). 영상 30개, σ_d 8이면 z 3–4, 16이면 1.6–2.1 | 방향 지지, 격차 크기는 표본 오차 가정에 의존 |
| C4 | RGB-Stacking 최고 | 표 1 | OmniMotion 대비 AJ +2.1, δ +0.9, OA −0.7(영상 50개, z 0.4–1.9). README 재현 δ 73.4(논문 83.3, −9.9) | **약함. 현재 코드로 재현되지 않음**(D5) |
| C5 | 가림 점과 장기 추적에 강함 | 표 2, 3, 4 | Dynamic Replica δ_occ +9.1(대 최고 기존), Survival +8.2. 가림 길이별 곡선과 표류 정량은 없음 | 부분 지지 |
| C6 | 프록시로 더 높은 정확도 | §4.2, 표 6 | AJ 0 대 64가 +0.6, 프록시 개수 사이 변동 2.0 | **지지 안 됨**(정확도는 떨어지지 않는 수준까지만) |
| C7 | 펼친 학습이 중요(AJ +18) | 표 5 | +17.6, σ_d ≤ 16에서 z ≥ 6 | 지지 |
| C8 | Kinetics에서 TAPIR과 비슷 | 표 10 | AJ −0.8(1,144영상, σ_d 8이면 z −3.4), δ +0.3, OA +0.8 | 지지("비슷하다"까지) |
| C9 | 시험에서 학습보다 10배 이상 긴 영상 | 표 5 | 창 수 24, 74 대 5, 프레임 4.2–12.5배 | Dynamic Replica(12.5배)에서만 성립 |

## 5. 공식 README 재현 표 (CoTracker2 대 2.1, query first)

| | Kinetics δ_vis | DAVIS δ_vis | RoboTAP δ_vis | RGB-S δ_vis |
|---|---|---|---|---|
| CoTracker2.1 (2024-09-25) | 63 | 76.1 | 70.6 | 79.6 |
| CoTracker2 (2023-12-27) | 61.8 | 74.6 | 69.6 | 73.4 |
| 논문 v3 표 1, 10 | 64.5 | 75.7 | (없음) | 83.3 |

README는 "논문을 고친 뒤 버그를 고치고 재학습했다. 이 값들이 현재 코드와 공개 체크포인트로 재현할 수 있는 값"이라고 쓰고, 평가는 모두 query first 모드입니다. 논문의 Kinetics 값 64.5는 코드·체크포인트 조합으로 확인되지 않습니다.

## 6. 하지 않은 것

실행, 가중치 받기, TAP-Vid·Kubric 받기, 학습, 설치(코드는 `torch`, `einops`(v1.0은 `timm`도) 의존). `repo/`는 gitignore되고 `.scratch/repo_v1/`(v1.0 태그 스냅샷)도 같습니다.
