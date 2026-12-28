# 02. 계보와 가까운 연구: SAM 3D

## 1. 계보

| 줄기 | 이 논문이 가져온 것 | 출처(논문의 인용) |
|---|---|---|
| 인식이 3D 복원을 가능하게 한다 | 서론의 중심 통찰("recognition enables 3D reconstruction"). 낯선 물체도 본 적 있는 부분의 조합으로 일반화 | Roberts 1963, Debevec 외, Kar 외 2015, Gkioxari 외 2019(Mesh R-CNN), Xiang 외 2025(TRELLIS) |
| 이미지에서 3D로 가는 두 단계 잠재 flow | 거친 구조 복셀을 먼저 내고 희소 복셀에서 질감과 세부를 정제하는 구조, 구조 잠재(SLAT)와 두 디코더(메시·가우시안) 공유 | TRELLIS(Xiang 외 2025). 이 논문은 단일 고립 물체 대신 배치까지 낸다 |
| 다중 모달 한 모델 | MoT: 모달리티별 트랜스포머 가중치와 공동 자기어텐션, 구조화 어텐션 마스크 | Mixture-of-Transformers(Liang 외 2025a), BAGEL(Deng 외 2025). 이 저장소 `../mixture_of_transformers/` |
| 흐름 매칭과 증류 | rectified flow, CFG 증류를 포함한 shortcut 모델 | Liu 외 2022(`../sd3_rectified_flow/`), Frans 외 2024, `../classifier_free_guidance/`, `../progressive_distillation/`, `../meanflow/`(이웃 한 단계 흐름) |
| LLM식 다단계 학습 | 사전학습, 중간학습, 후학습(SFT, DPO)의 단계 구성과 "합성 먼저, 실제 나중" | Llama 3, OLMo 2, 중간학습 서베이(Mo 외 2025) |
| 선호 정렬 | Diffusion-DPO를 flow matching에 맞춘 DPO(식 2·3) | Rafailov 외 2023, Wallace 외 2024. 메시 생성의 선호 후학습은 이 저장소 `../postmesh/`가 가까움 |
| 사람이 후보를 고르는 데이터 엔진 | 사람이 생성하는 대신 후보 N개 가운데 고르는 best-of-N 검증, 전문가 반복(ExIt) | Anthony 외 2017, RAFT(Dong 외 2023), 이 저장소 `../sam2/`, `../sam3/`의 데이터 엔진 |
| 합성 데이터로 자연 이미지 조건 | 렌더한 3D 물체를 자연 이미지에 붙이는 render-paste(RP-3DO) | FlowNet의 Flying Chairs(Dosovitskiy 외 2015), FlyingThings3D |
| 비전 인코더 | DINOv2로 물체 이미지, 전체 이미지, 각각의 마스크를 인코딩 | Oquab 외 2023(`../dinov2/`). 후속 `../dinov3/`는 이 논문에 쓰이지 않음 |
| 점 지도 | 단안 깊이로 점 지도를 만들어 조건에 쓰거나 센서 깊이를 쓴다 | Wang 외 2025a(공식 코드는 MoGe 모듈). 이 저장소 `../vggt/`, `../pi3_geometry/`, `../dust3r/`는 다시점 쪽 계열 |

## 2. 가까운 대안과 달라진 점

- **TRELLIS, Hunyuan3D-2.0/2.1, Direct3D-S2, TripoSG, Hi3DGen(표 2의 기준선)**: 고립된 단일 물체 입력과 렌더된 합성 학습 데이터 중심입니다. SAM 3D는 마스크와 전체 이미지를 함께 받고, 실제 이미지에서 사람이 고른 3D를 후학습에 씁니다. 배치(R, t, s)를 같은 모델이 냅니다.
- **MIDI, 파이프라인(형상 모델 + Megapose 또는 FoundationPose)**: 형상과 배치를 분리하거나 장면 수준 합성 학습에 의존합니다. SAM 3D는 물체 하나씩 공동으로 냅니다. 한 번에 한 물체라 물체 사이 물리적 상호작용은 모릅니다(한계 F).
- **SAM, SAM 2, SAM 3 계열 데이터 엔진**: SAM(마스크)은 사람이 마스크를 직접 편집하고, SAM 2는 사람이 프레임별 수정, SAM 3는 AI 검증자가 사람을 대체하는 비율을 늘립니다. SAM 3D는 마스크를 SAM 계열에서 받고 사람은 **고르고 맞추기만** 합니다(메시를 만들지 않음). 이 저장소의 `../sam2/analysis/03_analysis.md` 3절과 `../sam3/analysis/03_analysis.md` 5·6절이 각각의 처리량 산술과 AI 검증자 정확도를 다룹니다.
- **PostMesh(`../postmesh/`)**: 메시 생성기를 규칙 보상과 DPO형 손실로 후학습합니다. SAM 3D의 DPO가 사람 선호를 쓰는 점과 대비됩니다.
- **LLM 정렬과의 대응(A.8)**: SAM 3D가 스스로 쓴 대로, 데이터 수집은 정책 평가이고 갱신은 SFT와 DPO입니다. 알고리즘 1은 RAFT·ExIt의 변형이며 "앙상블과 사람 선택"이 증폭 단계입니다.

## 3. 구성 요소별 출처

| 구성 요소 | 새로움 | 출처 |
|---|---|---|
| 두 단계 구조(기하 + 질감) | 이어받음 | TRELLIS |
| MoT로 형상과 배치 공동 모델링 | 새로 조합 | Liang 외, Deng 외 |
| 배치 6D 회전과 정규화 | 적용 | Zhou 외 2019(6D 회전), 부록 E.4의 정규화 추가 |
| render-paste 중간학습(FO, OS-R, OS-A) | 새로움 | Flying Chairs류 아이디어 |
| MITL 후보 선택과 점 구름 정렬 | 새로움(핵심) | ExIt, RAFT, 사람 비교 |
| 아티스트 메시를 가장 어려운 표본에만 | 새로움 | A.3 |
| Depth-VAE(보이는 복셀에만 역투영) | 개선 | TRELLIS SLAT VAE |
| shortcut 증류에 CFG 포함 | 적용 | Frans 외 2024 |
| 보상 모델 best-of-N 복구(VLM, DPO 암묵 보상) | 새로움 | Lambert 외 2024(RewardBench) 아이디어 |
| 레이아웃 시험 시점 최적화(렌더 비교) | 오래된 기법 | Megapose, FoundationPose류 |

## 4. 이 저장소 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../sam3/` | 같은 Meta SAM 계열의 최근 논문(ICLR 2026). 데이터 엔진의 AI 검증자 처리량 산술(2.21배는 음성 비중 88.5% 가정)과 같은 종류의 "사람 대 모델 역할 분담" 점검이 이 분석 `03` §6의 대응 항목입니다. SAM 3D는 마스크 입력을 SAM 3가 줄 수 있다고 쓰지만(E.9) 논문 본문의 평가는 정답 마스크나 SAM 계열 마스크를 쓰는지 분명하지 않습니다 |
| `../sam2/` | 데이터 엔진 단계별 시간·품질 산술 형식. SAM 3D는 1단계 10초, 2단계 80초, 3단계 150초를 평균으로만 줍니다 |
| `../postmesh/` | 메시 생성의 선호 후학습. 보상이 규칙이냐 사람이냐가 다르고 DPO 계열이라는 점이 같습니다 |
| `../mixture_of_transformers/` | SAM 3D의 MoT 원천 |
| `../dinov2/`, `../dinov3/` | SAM 3D의 조건 인코더가 DINOv2임 |
| `../vggt/`, `../pi3_geometry/`, `../deja_view/` | 점 지도를 직접 회귀하는 다시점 기하 계열. SAM 3D는 단일 이미지 생성 모델이고 점 지도를 선택적 조건으로만 씀 |

## 5. 공식 자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push | 확인일 |
|---|---|---|---|---|---|
| github.com/facebookresearch/sam-3d-objects (`main` f91db41, 274 MB, 이 저장소에는 19 MB만 sparse clone) | 추론 코드, 레이아웃 최적화, shortcut 모델 클래스, 환경 설정 | SAM License(GitHub API NOASSERTION, 파일은 2025-11-19판) | 7,961 | 2026-06-02 | 2026-12-28 |
| Hugging Face `facebook/sam-3d-objects` | 체크포인트(접근 승인 필요, setup.md), 인코더 가중치(2026-06-01) | 확인 못함(승인제) | - | - | 크기 확인 못함 |
| ai.meta.com/datasets/sa-3dao-sam-3d-artist-objects | SA-3DAO 벤치마크와 HF 리더보드(2026-06-02 공개) | **CC BY-NC 4.0**(데이터 카드, 2026-12-28 확인) | 이미지-메시 쌍 1,000개 중 100개(이미지·마스크·3D)만 공개하고 900개는 대회용으로 비공개(데이터 카드). 영상 수는 적혀 있지 않음 | 2026-12-28 | 받지 않음(카드 읽기만) |
| github.com/facebookresearch/sam-3d-body | 자매 모델(SAM 3D Body, 인체 메시) | 확인 못함 | - | - | 읽지 않음 |
| 온라인 데모, 프로젝트 페이지 | ai.meta.com/sam3d | - | - | - | 열지 않음 |

TRELLIS, Hunyuan3D, MIDI 등 비교 대상의 저장소 정보는 확인하지 않았습니다(웹 검색 0회, 범위 밖).
