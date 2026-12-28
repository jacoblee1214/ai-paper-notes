# WAFT (arXiv:2506.21526) 선행 연구와 계보

## 1. 계보: 워핑 → 상관 볼륨 → 다시 워핑

| 시기 | 방법 | 흐름 읽기의 단위 | WAFT와의 관계 |
|---|---|---|---|
| 1981–2004 | Horn–Schunck, Brox 외(2004) 등 고전 변분법 | 대응점의 밝기 차이, 거친 해상도에서 세밀로 가는 워핑 | WAFT가 §5.5에서 "워핑과 순환 갱신은 고정점 반복이라는 이론(Brox)"을 근거로 인용 |
| 2015 | FlowNet, FlowNetC | 상관층(correlation layer) | 상관을 신경망에 처음 도입 |
| 2017 | FlowNet2, SpyNet | 이미지 공간 워핑을 쌓거나 피라미드로 | 논문이 "워핑으로 상위권이던 마지막 시기"로 지목(§5.3). 감소율 비교의 기준선 |
| 2018 | PWC-Net | 피라미드 + 워핑 + 부분 상관 | 부분 상관 볼륨의 원형(§3.1) |
| 2020 | RAFT(ECCV) | 전체 쌍 상관 볼륨 + 순환 GRU 갱신 + 룩업 | WAFT가 "RAFT와 비슷하지만 상관 볼륨을 워핑으로 바꾼다"고 정의 |
| 2022–2025 | FlowFormer, GMA, SKFlow, SEA-RAFT, DPFlow, CCMR+ 등 | 상관 볼륨을 트랜스포머로 처리하거나 부분 볼륨 + 단순화 | WAFT의 비교 대상. SEA-RAFT에서는 MoL 손실과 convex upsampling을 가져옴(§4) |
| 2023–2024 | CroCoFlow, DDVM | 직접 회귀(큰 사전학습 ViT) | WAFT가 T = 1 변형으로 "직접 대 반복"을 같은 구조 안에서 비교(§4, §5.5) |
| 2025 | **WAFT** | 특징 공간 고해상도 워핑 + ViT/DPT 갱신 | 이 문서의 대상 |

이 저장소에는 RAFT 분석 폴더가 아직 없어 RAFT 쪽 식은 논문 §3.1의 식으로만 적었습니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 라이선스·비고 |
|---|---|---|
| 입력 인코더 Twins-SVT-Large(ImageNet) | Chu 외 2021 | 몸통만 얼림(a2) |
| 입력 인코더 DAv2-S(깊이 사전학습) | Yang 외 2024(Depth Anything V2) | 이 저장소 `depth_anything_v2/` 분석 참조. a1은 DPT 머리까지 얼림 |
| 입력 인코더 DINOv3-ViT-S | Siméoni 외 2025 | 이 저장소 `dinov3/` 분석 참조 |
| 갱신 모듈 DPT-Small | Ranftl 외 2021, 공식 코드는 DAv2의 `DPTHead`를 복사해 `thirdparty/`에 둠 | 코드에서 ViT-S 블록은 timm `vit_small_patch16_224`(`pretrained=True`)에서 가져옴(`04` D4) |
| MoL 손실, convex upsampling | SEA-RAFT(Wang, Lipson, Deng, ECCV 2024), RAFT | 같은 연구실 |
| 학습 데이터 | TartanAir, FlyingChairs, FlyingThings, HD1K, Sintel, KITTI, Spring | 각 데이터셋 약관은 읽지 않음 |
| 벤치마크 | Sintel, KITTI 2015, Spring | 시험 제출은 서버 평가 |

## 3. 가까운 대안

- **상관 볼륨을 쓰는 가벼운 흐름 모델**: RPKNet(137 GMAC), SEA-RAFT(L)(655 GMAC, 108 ms), DPFlow(414 GMAC, 131 ms). 표 2에서 WAFT(732–1020 GMAC, 212–290 ms)보다 빠르고 DPFlow는 Sintel final(1.97)도 더 낮습니다(`03` §2).
- **직접 회귀**: CroCoFlow, DDVM, Win-Win, GMFlow. WAFT의 T = 1 변형이 같은 구조에서 크게 못 미칩니다(표 5).
- **하이브리드 상관**: Hybrid cost volume(Zhao 외 2024), 반지름 분포 직교 볼륨(Xu 외 2023a). 둘 다 상관 볼륨의 메모리 비용을 줄이는 방향이라 WAFT가 "상관 볼륨의 메모리 문제"의 근거로 인용합니다.

## 4. 이후 문헌: WAFT가 불러온 것 (2026-12-28 확인, arXiv API 메타데이터와 초록만 읽음)

| 논문 | 날짜 | 요지 | WAFT 주장과의 관계 |
|---|---|---|---|
| WAFT-Stereo(arXiv:2603.24836, Wang, Deng) | 2026-03(v3 2026-06) | 스테레오 매칭에서 상관 볼륨을 워핑으로 바꿔 ETH3D, Middlebury, KITTI 1위, 영점 오류 81% 감소, 경쟁 방법보다 1.8–6.7배 빠름 | 같은 저자가 같은 논지를 스테레오로 확장. 독립 검증은 아님 |
| CoWTracker(arXiv:2602.04877, Lai, Insafutdinov, Sucar, Vedaldi) | 2026-02 | 밀집 점 추적에서 상관 볼륨 대신 워핑과 시공간 트랜스포머. 광학 흐름에서도 Sintel, KITTI, Spring에서 "때로 전용 방법을 능가" | 다른 연구실이 워핑 설계를 점 추적으로 옮겨 같은 방향을 확인(초록 수준) |
| SAGE(arXiv:2611.23822, Liping Zhang) | 2026-11 | WAFT의 단일점 색인을 위치마다 이방성 가우스 기댓값으로 대체(단일점은 극한 경우). MAC 1.5%만 늘려 Chairs→Things 영점 Sintel clean EPE 24.2%, final 16.4%, KITTI Fl-epe 7.2%, Fl-all 11.6% 감소 | 단일점 워핑이 최선이 아닐 수 있다는 반례 성격(초록 수준, 기준선 설정은 읽지 않음) |
| FATE(arXiv:2611.11738, Hsieh, Yu) | 2026-11 | WAFT가 매칭과 흐름 추정을 같은 거친 격자에서 하고 학습된 업샘플링으로 밀집화한다고 지적. 가려지거나 프레임 밖인 화소가 유효 화소의 약 10%이면서 WAFT 전체 오차의 약 50% | 워핑이 대응점이 없는 화소에서 약하다는 정량 근거(초록 수준) |

WAFT를 기준선으로 쓰는 후속이 위 넷 외에도 있을 수 있지만, 이 문서에서는 arXiv API의 `all:WAFT` 검색과 워핑·상관 볼륨 키워드 검색으로 찾은 것만 적었습니다(웹 검색 0회).

## 5. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `cotracker/` | 점 추적기는 상관 볼륨을 트랙 특징과 영상 특징 맵의 내적으로 만들어(`cotracker/analysis/03`의 N × HW 상관 볼륨 산술) 트랜스포머에 넣습니다. WAFT의 "상관 볼륨 대신 워핑" 논지가 점 추적에 그대로 옮겨진 것이 CoWTracker입니다. |
| `depth_anything_v2/` | WAFT의 a1·a2 입력 인코더 가운데 DAv2-S와 DPT 머리의 출처입니다. 깊이 사전학습이 흐름에 도움이 된다는 WAFT 주장(표 5 "DAv2 w/o pre-train": Sintel clean 1.18→1.42)은 DAv2 분석이 다루지 않는 영역입니다. |
| `dinov2/`, `dinov3/` | DINOv3-ViT-S가 세 번째 몸통입니다. 밀집 특징(Gram anchoring)이 흐름 정확도로 이어지는지는 표 4에서 DINOv3 변형이 KITTI 영점에서 가장 나쁜 점(Fl-all 12.9)과 연결해 볼 대목입니다. |
| `vggt/`, `dust3r/` | 기하 전용 모델도 흐름·대응을 암묵 처리합니다. 워핑이 "대응을 어텐션에 맡기는" 설계라는 점에서 같은 계열의 질문입니다. 아직 비교 분석은 하지 않았습니다. |

## 6. 공식 자료 표 (2026-12-28 `gh api`)

| 자료 | 라이선스 | 별 | 마지막 push |
|---|---|---|---|
| `princeton-vl/WAFT` | BSD-3-Clause | 297 | 2026-03-26 |
| `princeton-vl/WAFT-Stereo` | BSD-3-Clause | 184 | 2026-05-05 |
| `princeton-vl/SEA-RAFT` | BSD-3-Clause | 732 | 2026-03-26 |
| `princeton-vl/RAFT` | BSD-3-Clause | 4,137 | 2025-08-24 |

`repo/`에 `princeton-vl/WAFT`를 `--depth 1`로 clone했고(HEAD `b152ff1c`, 2026-03-26, 22 MB) 정적으로만 읽었습니다. 체크포인트(Google Drive)와 데이터셋은 받지 않았습니다.
