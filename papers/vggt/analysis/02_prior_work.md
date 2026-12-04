# 02. 계보, 후속 문헌, 이 저장소와의 관계

작성일 2026-12-04. 계보의 논문 번호와 날짜는 arXiv API로 확인했고(웹 검색 0회), 후속 문헌은 arXiv 메타데이터(제목, 번호, 날짜)까지만 확인했고 본문은 읽지 않았습니다. GitHub 정보는 `gh api`(2026-12-04), 모델 카드 정보는 Hugging Face API입니다.

## 1. 계보 (이전)

| 구성 요소 | 출처 | 이 논문과의 관계 |
|---|---|---|
| 점 지도(point map)와 쌍 회귀 | DUSt3R (arXiv:2312.14132, 2023-12-21), MASt3R (arXiv:2406.09756, 2024-06-14) | 점 지도 표현, 첫 카메라 좌표계, 우연 불확실도 손실을 이어받음. 두 장씩 풀고 **전역 정렬 후처리**로 합치던 방식을 다중 이미지 단일 forward로 대체. DUSt3R는 이 저장소 109번 `dust3r/` 예정 |
| 미분 가능 SfM | VGGSfM (arXiv:2312.04563, Wang 외, 2023-12-07) | 같은 제1 저자(Jianyuan Wang). 카메라 파라미터화(쿼터니언 + 이동 + FoV), 순서 없는 추적기, 표 1·10의 최강 기준선(VGGSfM v2). VGGT + BA는 이 파이프라인의 삼각측량·반복을 신경망 초기값으로 대체 |
| 자세 회귀 | PoseDiffusion(표 1 기준선 `PoseDiff`), RelPose++, SparsePose 등(부록 E) | 카메라를 직접 회귀하는 계열. 표 1의 평가 프로토콜 출처(`[124]`) |
| 조밀 예측 헤드 | DPT (arXiv:2103.13413) | 깊이·점 지도·추적 특징 헤드. 블록 4/11/17/23 사용(DINOv2의 중간층 선택을 따름) |
| 이미지 토큰화 | DINOv2 (arXiv:2304.07193) | `patch_embed`. 공식 코드에서 24층 ViT-L/14 + register 4개를 통째로 씀(`04` D1) |
| register 토큰 | ViT Needs Registers (arXiv:2309.16588) | 프레임마다 register 4개를 AA 트렁크에 추가. 이 저장소 `vit_registers/`(71번). 원 논문은 고노름 artifact 제거용이고 VGGT는 첫 프레임과 나머지를 구분하는 용도로 별도 학습 토큰을 씀 |
| 추적 모듈 | CoTracker (arXiv:2307.07635), CoTracker2 구조 | 추적 헤드와 표 8의 백본 교체 실험 대상. CoTracker3(arXiv:2410.11831)는 인용만 하고 표 8에 넣지 않음. 108번 `cotracker/` 예정 |
| 최소 귀납 편향 | LVSM (arXiv:2410.17242), LRM, GS-LRM | 표 7의 새 시점 합성 프로토콜과 "특수 3D 구조 없이 데이터로" 철학 |
| 구조 선택 | QKNorm, LayerScale(CaiT), flash attention | 부록 B. 학습 안정화 |
| 교대 프레임·전역 어텐션 | 관련 아이디어: 객체 추적의 프레임·전역 모듈(부록 E, [138], 교차 어텐션 기반) | VGGT 자체의 새 부분. 이후 StreamVGGT 등이 이 교대 구조를 바꿔 쓴 것으로 보임(제목 기준 추정) |

## 2. 가까운 대안 (논문 본문에서)

| 대안 | 논문의 비교 | 우리 메모 |
|---|---|---|
| 동시기 피드포워드: Fast3R, CUT3R, FLARE, MV-DUSt3R | 표 1의 ‡ 행. 같은 열에서 VGGT가 Re10K 85.3 대 78.8(FLARE), CO3Dv2 88.2 대 83.3 | 해상도, 프레임 수, 학습 데이터가 같은지 논문에 없음. 평가를 저자가 직접 돌렸는지 각 논문 값을 가져왔는지 적혀 있지 않음 |
| 최적화 기반: COLMAP + SuperPoint/SuperGlue, PixSfM, VGGSfM v2, DUSt3R·MASt3R + 전역 정렬 | 표 1, 3, 10 | 표 1은 10프레임 설정. 시간은 H100에서 측정했다고 적혀 있으나 기준선 구현이 같은 하드웨어인지는 불명 |
| 정답 카메라를 쓰는 MVS: Gipuma, MVSNet, CIDER, PatchmatchNet, GeoMVSNet, MASt3R(삼각측량) | 표 2 | VGGT는 정답 카메라 없이 이들과 비교. 4/6에서 이기고 GeoMVSNet, MASt3R에는 짐 |
| 2뷰 매칭: SuperGlue, LoFTR, DKM, CasMTR, Roma | 표 4 | Roma 대비 +1.8~2.5 |
| 동적 점 추적: TAPTR, LocoTrack, BootsTAPIR, CoTracker | 표 8 | 같은 과제 전용 모델과 비교하되 VGGT는 CoTracker의 특징 추출기만 교체 |
| 새 시점 합성: LGM, GS-LRM, LVSM | 표 7 | VGGT는 입력 카메라 없이, 224 해상도, 20% 데이터 |

## 3. 후속 문헌 (arXiv 메타데이터까지 확인)

| 논문 | 번호·날짜 | VGGT의 어느 약점에 대응하는지 (제목과 이 분석의 `03` 결과에서 본 추정, 본문 미확인) |
|---|---|---|
| Fast3R: Towards 3D Reconstruction of 1000+ Images in One Forward Pass | arXiv:2501.13928 (2025-01-23) | 병렬화로 1000장. VGGT 논문이 텐서 병렬 예로 인용 |
| CUT3R: Continuous 3D Perception Model with Persistent State | arXiv:2501.12387 (2025-01-21) | 순차·상태 기반이라 프레임 수에 메모리가 고정. VGGT 표 1의 ‡ 기준선 |
| Streaming 4D Visual Geometry Transformer (StreamVGGT) | arXiv:2507.11539 (2025-07-15) | VGGT의 전역 어텐션을 인과·캐시 방식으로 바꿔 스트리밍. 동적 장면과 긴 영상에 해당 |
| π³: Permutation-Equivariant Visual Geometry Learning | arXiv:2507.13347 (2025-07-17) | VGGT의 "첫 프레임 기준" 설계를 순열 등변으로 일반화(제목 기준 추정) |
| MapAnything: Universal Feed-Forward Metric 3D Reconstruction | arXiv:2509.13414 (2025-09-16) | **미터 스케일**(VGGT가 다루지 않은 것)과 다양한 입력. |
| Depth Anything 3: Recovering the Visual Space from Any Views | arXiv:2511.10647 (2025-11-13) | 같은 계열의 다음 세대. 이 저장소 253번 `depth_anything_3/` 예정 |
| VGGT-Omega (프로젝트 `vggt-omega.github.io`) | 공식 README 2026-05-18 항목 | **공식 README에서만 확인.** 같은 README는 2026-05-15에 중간 텐서 유지 문제를 고쳐 "같은 메모리로 2–3배 많은 프레임"이라 적음(`04` D11). 논문 번호는 확인하지 못함 |

## 4. 같은 저장소 내 관련 분석

| 폴더 | 관계 |
|---|---|
| `vit_registers/`(71번) | VGGT는 register를 두 곳에 씁니다. (1) DINOv2의 register(`patch_embed` 안, 출력 버림), (2) AA 트렁크의 프레임별 register 4개(첫 프레임/나머지 두 벌). `vit_registers/`가 보인 "register 1개면 artifact 사라짐"과 달리 VGGT의 register는 무엇을 하는지 절제 실험이 없습니다(`03` §6) |
| `mae/`(88번), `simclr/`(87번) | 직접 관계 없음. 대형 ViT를 사전학습해 쓰는 흐름의 배경 |
| `sam2/`(105번) | 같은 Meta 계열, 영상 대 다시점이라는 다른 축. 모두 메모리 길이·해상도에 따른 어텐션 비용이 주된 배포 제약 |
| `depth_anything_v2/`(106번), `dust3r/`(109번), `cotracker/`(108번) | 같은 묶음. 이 분석이 끝나는 순서대로 서로 링크할 예정 |



## 6. GitHub·자료 표 (2026-12-04, `gh api`와 Hugging Face API)

| 항목 | 값 |
|---|---|
| `facebookresearch/vggt` | 별 14,723, 포크 1,579, 마지막 push 2026-05-19, 열린 이슈 252, GitHub 자동 판별 라이선스 NOASSERTION(맞춤 라이선스) |
| 코드 라이선스 | `LICENSE.txt` "VGGT License v1, 2025-07-29 갱신". 상업 사용 허용, **군사 용도 제외**, 허용 사용 정책(AUP) 포함. AUP는 사람의 사망·상해 위험이 있는 활동 중 군사·핵·ITAR, 무기, **중요 기반시설·운송 기술·중장비 운용** 등을 금지(`04` §2) |
| 가중치 `facebook/VGGT-1B` | 모델 카드 라이선스 **CC BY-NC 4.0(비상업)**, 다운로드 약 90만, 좋아요 154, `model.pt` 5,026,874,952 바이트 |
| 가중치 `facebook/VGGT-1B-Commercial` | 상업 사용 허용 체크포인트. HF에서 수동 승인(gated manual), 라이선스 `other`, 좋아요 181 |
| 학습 코드 | 2025-07-06 공개(`training/`), 저자가 "재구현"이라 밝힘. 기본 설정은 Co3D 미세조정(`04` D6–D8) |
| 평가 코드 | `evaluation` 브랜치에 **Co3D 카메라 자세만**(2025-05-03). 표 2, 3, 4, 8, 10의 평가 코드는 공개되지 않음 |
| 관련 저장소 | naver/dust3r 별 7,405(NOASSERTION), naver/mast3r 별 3,190(NOASSERTION), facebookresearch/co-tracker 별 5,226 |
