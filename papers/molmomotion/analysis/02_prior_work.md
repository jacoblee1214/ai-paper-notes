# 02. 계보, 가까운 대안, 구성 요소 출처, 자료 표

## 1. 계보(논문이 스스로 놓은 위치, §1, §5)

| 줄기 | 대표 | MolmoMotion과의 관계 |
|---|---|---|
| 지난 움직임 추정 | Lucas-Kanade, RAFT, TAP-Vid, TAPIR, BootsTAP, CoTracker3, AllTracker | 이미 일어난 움직임을 잰다. 여기서는 의사 라벨을 만드는 도구로만 쓴다(AllTracker) |
| 2D 점 궤적 예측 | Track2Act (ECCV 2024), Forecasting Motion in the Wild (arXiv:2604.01015, 모델 미공개) | 같은 과제의 2D 판. 카메라 움직임과 물체 움직임이 섞인다는 점을 3D 세계 좌표로 푼다 |
| 3D 예측 | ObjectForesight (arXiv:2601.05237, 공저자 Soraki), EgoScaler(Yoshida 외, CVPR 2025, 6자유도 물체 궤적), PointWorld (arXiv:2601.03782, 모델 미공개), Robot4DGen (arXiv:2507.01099) | 강체 포즈(메시 필요)나 장면 흐름을 낸다. 점 궤적은 형상 가정이 없다 |
| 픽셀 영상 예측 | Wan2.2, Cosmos-Predict-2.5, Genie | 일반적이지만 3D 점 궤적을 다시 추적해야 해서 오차가 섞인다(표 1) |
| 3D 점 추적 | SpatialTrackerV2, St4RTrack(WorldTrack), D4RT, ViPE+AllTracker | 관측 구간만 추적한다. 이 논문은 추적기+깊이 조합을 라벨러로 쓴다 |
| 인간 영상에서 로봇으로 | Track2Act, VidBot, Dream2Flow(arXiv:2512.24766), 잠재 행동 계열(LAPA 등) | 객체 3D 궤적 자체를 사전학습 목표로 삼는다는 점이 차이 |
| 최근 같은 시기 | EgoWAM(arXiv:2607.08436), PointZero(arXiv:2609.19142), 3DPWM(arXiv:2607.00148), ModAR(arXiv:2609.17524) | v2에서 관련 연구에 추가됨 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 새로움 |
|---|---|---|
| 비전·언어 백본 | Molmo2-4B(Ai2, arXiv:2601.10611) = SigLIP2 + Qwen3-4B | 없음(그대로 초기화, 전 파라미터 학습) |
| 점 좌표를 텍스트로 | Molmo2의 좌표 표현, MolmoPoint | 3D 앵커 상대 좌표를 mm로 양자화해 직렬화 |
| 흐름 정합 헤드 | MolmoBot의 DiT 전문가 설계, Lipman 흐름 정합(식 3-5), RoPE를 점·시간 두 축에 | 설계 재사용. 공개 코드에 없음 |
| 물체 접지 | MolmoPoint로 점, SAM3 마스크, K-means | "손이 쥐고 든 {obj}"라는 행동 조건 프롬프트(부록 B.3) |
| 추적·3D 들어올리기 | AllTracker(arXiv:2506.07310), ViPE(arXiv:2508.10934) | 두 모델을 쌓은 순서. SpatialTrackerV2보다 낫다는 근거 수치는 없음 |
| 필터·평활 | Stereo4D의 깊이 광선 평활, MAD 이상치 기준 | 앵커 기반 신뢰도 가중(식 1, 2), 다중 보폭 가속 벌점 |
| 지표 | Thakkar 외(arXiv:2604.01015)의 점 궤적 예측 지표를 3D 미터로 변경 | 3D ADE·FDE·PWT, 최선 5개 중 평가 |
| 영상 조건 | DaS(arXiv:2501.03847, CogVideoX-5B 기반) | 예측 궤적을 조건으로 넣음 |
| 로봇 정책 | MolmoBot(arXiv:2603.16861), MolmoSpaces(arXiv:2602.11337) | 백본 초기화만 바꿈 |

## 3. 이 저장소의 관련 분석(폴더가 있는 것만)

README 인용 카드를 읽고 비교했습니다.

| 폴더 | 관계 |
|---|---|
| `../cotracker/` | 점 추적기의 계보. 이 논문의 2D 추적은 CoTracker 후속(AllTracker)이고, CoTracker3 자체도 의사 라벨로 학습한 모델이어서 "의사 라벨 위에 쌓은 모델" 구조가 같다. 라벨 오차가 평가에 미치는 영향을 독립 정답 없이 못 잰다는 점도 같다 |
| `../vggt/`, `../dust3r/`, `../depth_anything_v2/`, `../depth_anything_3/`, `../relation_vggt/`, `../vg3r/` | 기하 기초 모델 계열. 이 논문은 ViPE(단안 SLAM+깊이)를 쓰고 VGGT류는 쓰지 않는다. DAv2 분석이 짚은 교사-학생 의사 라벨 구조와 달리, 여기서는 3D 정답이 없는 영상에서 라벨러 조합의 오차를 따로 재지 않는다 |
| `../sam3/`, `../sam2/` | 라벨 파이프라인의 마스크 단계(SAM3), 벤치마크 WorldTrack 군집 병합(SAM2) |
| `../qwen2_vl/`, `../paligemma/`, `../siglip/` | 좌표를 텍스트로 내는 VLM 계열의 비교점. Molmo2도 점 좌표를 텍스트 토큰으로 낸다 |
| `../dead_salmons/`, `../little_power/`, `../eval_error_bars/` | 통제 조건과 표본 오차 점검 관점. 03 §3, §6의 민감도 표가 이 관점 |


## 4. GitHub·자료 표

| 자료 | 라이선스 | 규모·상태 | 비고 |
|---|---|---|---|
| `allenai/molmo-motion` (코드) | Apache-2.0 (+ THIRD-PARTY-NOTICES) | 별 159, 마지막 push 2026-10-19, 커밋 `ab7c5f4`, 49 MB clone | AR 학습·평가, 데이터 생성 파이프라인, 로봇 재료. FM 코드 없음 |
| 데이터 생성 파이프라인의 동봉 모델 | SAM 3은 Meta SAM License, ViPE 의존성 UniDepth는 CC BY-NC 4.0 | - | 파이프라인은 상업 사용 제한 |
| `allenai/MolmoMotion-4B-H3-F30`, `-H1-F32`, `-H3-Pretrain` | Apache-2.0 | AR 변형만 | 받지 않았다 |
| `allenai/molmo-motion-1m` | "other, mixed-per-subdataset" | 2026-06-18 수정, 7개 하위 코퍼스(EgoDex 122 GB, MolmoSpaces 127 GB, Xperience 33 GB 등), 영상은 재구성 | 주석 JSON만 받았다(6개, 85 MB) |
| `allenai/PointMotionBench` | 필드 없음(원천 데이터 약관 따름) | 2026-06-22 수정, DAVIS 트랙 68 MB, HOT3D 3.0 GB | DAVIS 3D·메타 90개 트랙만 받았다(54 MB) |
| 상위 데이터 | Xperience는 Ropedia 약관, EgoDex·HD-EPIC·Stereo4D·YT-VIS·DROID는 각자 약관 | - | 받지 않았다 |

받은 자료는 모두 `data/`(gitignore)에 있고 합계 136 MB(DAVIS 54 + 주석 82)로, 파일당 50 MB 이하입니다.
