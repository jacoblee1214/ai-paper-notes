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

RAFT는 이제 `raft/`에서 분석했습니다(`raft/analysis/03_analysis.md` §2). 거기서 색인은 쌍선형 샘플링이고 반지름 0의 중심 채널은 ⟨f₁, Warp(f₂)⟩/√D와 같음을 테스트로 확인했으므로, WAFT의 "워핑은 중심 한 칸"이라는 결과가 RAFT 쪽에서도 같은 형태로 나옵니다. 또 RAFT 식 2는 L1 반지름 r의 이웃(r = 4에서 41칸)으로 적혀 있으나 공식 코드의 창은 정사각 (2r+1)²(81칸)입니다(`raft/analysis/04_claim_verification.md` D1). 이 문서의 RAFT 쪽 식은 논문 §3.1 기준이고 코드와의 차이는 `raft/`를 보세요.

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

## 4. 이후 문헌: WAFT가 불러온 것 (2026-12-28 확인, arXiv API 메타데이터와 초록을 읽은 뒤 같은 날 R 실행으로 본문 표를 읽음)

| 논문 | 날짜 | 요지 | WAFT 주장과의 관계 |
|---|---|---|---|
| WAFT-Stereo(arXiv:2603.24836, Wang, Deng) | 2026-03(v3 2026-06) | 스테레오 매칭에서 상관 볼륨을 워핑으로 바꿔 ETH3D, Middlebury, KITTI 1위, 영점 오류 81% 감소, 경쟁 방법보다 1.8–6.7배 빠름 | 같은 저자가 같은 논지를 스테레오로 확장. 독립 검증은 아님(본문 표 읽음, 아래 대조) |
| CoWTracker(arXiv:2602.04877, Lai, Insafutdinov, Sucar, Vedaldi) | 2026-02 | 밀집 점 추적에서 상관 볼륨 대신 워핑과 시공간 트랜스포머. 광학 흐름에서도 Sintel, KITTI, Spring에서 "때로 전용 방법을 능가" | 다른 연구실이 워핑 설계를 점 추적으로 옮겨 같은 방향을 확인(본문 표 읽음: 기준선 수치의 출처가 불명확, 아래 대조) |
| SAGE(arXiv:2611.23822, Liping Zhang) | 2026-11 | WAFT의 단일점 색인을 위치마다 이방성 가우스 기댓값으로 대체(단일점은 극한 경우). MAC 1.5%만 늘려 Chairs→Things 영점 Sintel clean EPE 24.2%, final 16.4%, KITTI Fl-epe 7.2%, Fl-all 11.6% 감소 | 단일점 워핑이 최선이 아닐 수 있다는 반례 성격(본문 표 읽음: 이득은 DINOv3 기반에 한정, 아래 대조) |
| FATE(arXiv:2611.11738, Hsieh, Yu) | 2026-11 | WAFT가 매칭과 흐름 추정을 같은 거친 격자에서 하고 학습된 업샘플링으로 밀집화한다고 지적. 가려지거나 프레임 밖인 화소가 유효 화소의 약 10%이면서 WAFT 전체 오차의 약 50% | 워핑이 대응점이 없는 화소에서 약하다는 정량 근거(본문 표 읽음, 아래 대조) |

### 본문 표 대조 (R4, 2026-12-28, arXiv PDF 네 편을 `pdftotext`로 읽음)

WAFT 논문의 수치는 표 2(벤치마크 제출, Sintel test 등), 표 4(Chairs → Things 영점, Sintel·KITTI 훈련 분할), 부록의 레시피(Chairs 50k → Things 50k, 배치 32, 학습률 1e-4)를 기준으로 했습니다.

| 후속 | 기준선(WAFT) 수치 | WAFT 논문 표와 같은가 | 설정이 같은가 |
|---|---|---|---|
| SAGE(2611.23822) 표 4, 5, 7 | DINOv3-a2: Sintel clean 1.28, final 2.56, KITTI Fl-epe 3.49, Fl-all 12.9. Twins 1.02/2.46/9.9/2.98, DAv2 1.01/2.49/10.9/3.28 | **같음**(WAFT 표 4의 a2 행과 모두 일치, 복사로 보임) | SAGE의 영점 레시피(표 3: Chairs 50k, Things 50k, 학습률 1e-4)가 WAFT 논문의 영점 레시피와 같음. SAGE 모델은 다시 학습한 것이고 WAFT 쪽은 복사한 값 |
| FATE(2611.11738) 표 1 | WAFT: 1.28, 2.56, KITTI EPE 3.49, Fl 12.9, 732 GMAC | **같음**(표 4의 DINOv3-a2와 표 2의 732 GMAC) | Chairs → Things 영점으로 WAFT와 같은 프로토콜. 다만 FATE의 통제 비교(표 3)는 새로 학습한 WAFT-H/4(Sintel clean 1.07, final 2.57, KITTI EPE 3.75, Fl 12.6)를 쓰며 공개 WAFT와 값이 다름 |
| CoWTracker(2602.04877) 표 2 | WAFT twins-a2: Sintel 0.94/2.09, KITTI-train EPE 1.15, Fl-all 5.29, Spring val 0.11/0.74. Dv3-a2: 1.01/1.86/1.35/6.41/0.13/0.70 | **다름**. WAFT 논문의 영점 값(Twins-a2 Sintel 1.02/2.46, KITTI 2.98/9.9)보다 훨씬 낮고 벤치마크 표(표 2)의 어느 행과도 맞지 않음 | 표 제목은 "Zero-shot"인데 WAFT 행은 체크포인트·학습 데이터가 적혀 있지 않음. 값이 낮은 것은 Sintel·KITTI 등을 학습에 쓴 공개 체크포인트(공식 README에 `kitti.pth` 등이 있음)를 평가한 것으로 보이나 확인되지 않음 |
| WAFT-Stereo(2603.24836) | 광학 흐름 수치 없음(스테레오 과제) | 해당 없음 | 표 5의 절제로 간접 대조(아래) |

- **SAGE**: 이득은 **DINOv3 기반에 한정**됩니다. SAGE 표 7에서 DAv2 기반은 Sintel clean 1.01 → 1.24, KITTI Fl-all 10.9 → 13.05로, Twins 기반은 Sintel clean 1.02 → 1.11, Fl-all 9.9 → 10.89로 **WAFT보다 나빠집니다**. 초록의 감소율(Sintel clean 24.2%, KITTI Fl-all 11.6%)은 DINOv3 ViT-S 기반의 한 조합입니다. Spring sub-val의 WAFT 값(0.18, 1.02, 0.43)은 WAFT 논문에 없어 대조하지 못했고, SAGE의 Spring 1px는 1.317로 WAFT 1.02보다 나쁩니다. 단일 실행이고 시드 분산은 없습니다.
- **FATE**: 공개 WAFT 대비 감소율은 Sintel clean −19.5%(1.28 → 1.03), final −18.0%(2.56 → 2.10), KITTI EPE −10.9%(3.49 → 3.11), Fl −7.8%(12.9 → 11.9)입니다. 같은 방식으로 새로 학습한 WAFT-H/4(주의 포함)와 비교하면 clean −3.7%(1.07 → 1.03), final −18.3%(2.57 → 2.10), EPE −17.1%(3.75 → 3.11), Fl −5.6%(12.6 → 11.9)로, **Sintel clean의 큰 감소는 공개 WAFT와 같은 설정으로 다시 학습한 H/4 격자 변형만으로도 상당 부분 사라집니다**(공개 WAFT 1.28 대 재학습 1.07 사이의 차가 FATE 이득 0.25의 84%이며, 재학습 효과와 격자 변경 효과는 이 표에서 분리되지 않습니다). 가림·프레임 밖 화소가 유효 화소의 6.4–13.9%이고 WAFT 전체 오차의 41.9–52.7%라는 서술은 FATE 표 2에서 확인되며, 이 표의 오차는 화소를 모아 계산한 EPE라 WAFT 논문의 이미지별 평균 EPE와 정의가 다릅니다.
- **CoWTracker**: 위 이유로 "다음으로 좋은 전용 흐름 모델(0.94/1.86)보다 17%/20% 낫다"는 비교는 **영점이 아닌 기준선**(학습에 쓴 데이터 불명)과의 비교입니다. 기준선이 해당 데이터를 봤다면 CoWTracker에 불리한 방향이라 "워핑 설계가 점 추적과 흐름에 통한다"는 방향은 유지되지만, WAFT 행의 수치를 WAFT 논문의 수치로 인용하면 안 됩니다. WAFT 자신의 영점 값(Twins-a2 Sintel 1.02/2.46, KITTI 2.98/9.9)과 비교해도 CoWTracker(0.78/1.48, 1.04/4.87)가 낮습니다.
- **WAFT-Stereo**(표 5, ETH3D BP-1-all / Middlebury-Q BP-2-all, 1.6M 쌍 부분 집합, 영점, 단일 실행): 비용 볼륨 분류 변형은 기준(분류 1회 + 회귀 3회) 1.48/4.62 대 1.53/4.74로 **이득이 없다고** 적습니다(논문 4.6절). 회귀만 4번(분류 없음)은 2.59/6.45로 나빠 WAFT 식 순수 회귀 갱신이 큰 변위에서 약하다는 서술의 근거가 되지만, 이 변형은 WAFT-Stereo의 다른 변경(고해상도 블록 등)을 함께 가져서 순수한 WAFT 기준선이 아닙니다. L1 손실은 MoL보다 2.44/6.39로 나빠 WAFT의 MoL 손실 서술과 같은 방향입니다. 즉 "상관 볼륨은 필수가 아니다"는 스테레오에서도 같은 저자의 절제로 지지되지만 독립 확인은 아닙니다.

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
