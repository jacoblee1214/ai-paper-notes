# 02. 계보와 이웃 연구 (3D Gaussian Splatting, arXiv:2308.04079)

## 1. 구성 요소별 출처 (논문 §2, §4, §6, 참고문헌)

| 구성 요소 | 출처 | 논문이 한 일 |
|---|---|---|
| 부피 렌더링 이미지 형성(식 1–2) | NeRF(Mildenhall 2020), 고전 알파 합성 | 점 기반 알파 합성(식 3)과 같은 이미지 형성 모델임을 §2.3에서 지적하고 렌더 알고리즘만 래스터화로 바꿈 |
| Gaussian 투영(식 5) | EWA 부피 스플래팅(Zwicker 2001a), EWA 표면 스플래팅(Zwicker 2001b) | 3D 공분산을 아핀 근사로 투영. 평면 점+법선 대신 법선이 필요 없는 완전 3D Gaussian을 사용 |
| 점 기반 미분 가능 렌더링 | Neural Point-Based Graphics(Aliev 2020), Point-Based Neural Rendering with Per-View Optimization(Kopanas 2021), ADOP, Pulsar(Lassner 2021) | MVS 대신 SfM 점으로 초기화, CNN 없이 직접 합성. Pulsar의 타일·정렬 구조를 받되 순서를 지키는 알파 합성과 무제한 기울기 전달로 바꿈 |
| 타일 기반 정렬 래스터화 | Pulsar의 타일 렌더러, 기수 정렬(Merrill 2010) | 화면 전체를 (타일, 깊이) 키 하나로 한 번 정렬 |
| 구면조화 색 | Plenoxels, Instant-NGP의 SH 사용 관행 | 색을 SH 4밴드로 직접 저장 |
| 공분산 R S Sᵀ Rᵀ 분해 | 타원체 표현의 일반 관행 | 양의 준정부호를 최적화 매개변수화로 보장 |
| 밀도 제어(복제·분할·불투명도 재설정) | 점 기반 방법의 densification·pruning(Point-NeRF, Kopanas 2021) | 위치 기울기 크기를 기준으로 하는 규칙으로 단순화 |
| 위치 학습률 지수 감쇠 | Plenoxels | 위치에만 적용 |

한 줄 계보: 점 스플래팅(Zwicker 2001) → 미분 가능 점 렌더링(Pulsar, ADOP, Kopanas 2021) + NeRF의 이미지 형성과 최적화 관행 → **3DGS(2023)** → 후속 가지(아래 §3).

## 2. 가까운 대안 (논문 시점)

- **암묵 방사장:** NeRF, Mip-NeRF360(품질 기준), 격자·해시로 가속한 Plenoxels, Instant-NGP, DVGO, TensoRF. 표 1에서 앞의 네 개와 비교합니다.
- **점 기반:** Point-NeRF, Pulsar, ADOP. 정렬이 없거나 MVS가 필요한 점이 다릅니다.
- **메시·이미지 기반 렌더링:** Deep Blending, Soft3D 계열. 이 논문은 데이터셋(Deep Blending)만 가져옵니다.

## 3. 이후 계보 (본 폴더에서 확인한 것: arXiv 메타데이터와 초록, 상세는 `04`)

| 방향 | 논문 | 3DGS의 어느 부분을 바꿨나 |
|---|---|---|
| 앨리어싱·샘플링 속도 | Mip-Splatting(arXiv:2311.16493) | 식 5 뒤에 더하는 2D 팽창(공식 코드의 +0.3)을 2D Mip 필터로 바꾸고 3D 평활 필터로 Gaussian 크기를 입력 시점의 최대 표본화 주파수로 제한 |
| 정렬·가시성 | StopThePop(arXiv:2402.00525, TOG 2024) | 단일 시점 깊이 정렬이 만드는 popping을 계층적 재정렬·컬링으로 제거 |
| 광선 추적 | 3D Gaussian Ray Tracing(arXiv:2407.07090, SIGGRAPH Asia 2024) | 래스터화 대신 BVH와 광선 추적으로 Gaussian을 렌더 |
| 투영 오차 | Error Analysis of 3DGS(arXiv:2402.00752, ECCV 2024) | 식 5의 국소 아핀 근사가 만드는 투영 오차를 분석하고 최적 투영 전략을 제안 |
| 밀도 제어 | Revising Densification(arXiv:2404.06109), AbsGS(arXiv:2404.10484), 3DGS-MCMC(arXiv:2404.09591) | 위치 기울기 기준을 화소 오차 기준(앞의 것), 같은 방향 기울기 기준(AbsGS), SGLD 상태 전이(MCMC)로 바꿈. 복제 시 불투명도 편향도 지적 |
| 표면 기하 | 2D Gaussian Splatting(arXiv:2403.17888) | 3D Gaussian이 다중 시점 비일관적이라 표면을 못 나타낸다고 보고 2D 원판으로 대체 |
| 구현 | gsplat(arXiv:2409.06765, JMLR MLOSS) | 같은 방법을 학습 시간 최대 10%, 메모리 최대 4배 적게(초록) |
| 조망 | A Survey on 3D Gaussian Splatting(arXiv:2401.03890, ACM Computing Surveys) | 분류 축 참고(리뷰용) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../nerf/` (111) | 이 폴더의 알파 합성 테스트(`test_alpha_compositing_equals_nerf_quadrature`)가 NeRF 식 1과 식 2·3의 등가를 독립적으로 확인합니다. NeRF 쪽이 확인한 "앞에서 뒤로와 뒤에서 앞으로의 재귀가 같음, 순서를 섞으면 달라짐"(`../nerf/analysis/03_analysis.md` §1.3)은 여기 `03`에서 같은 결과를 얻었습니다. 다른 점은 α의 출처입니다: NeRF는 구간 상수 σ에서, 3DGS는 투영한 2D Gaussian의 값에서 가져옵니다(`03` §4) |
| `../voda_3dgs_seg/` | 렌더 감독의 기울기가 T_i α_i에 비례한다는 그 폴더의 진단(식 1–2)은 여기 테스트 `test_gradient_wrt_color_is_the_blending_weight`로 같은 식이 확인됩니다. 조기 종료(T < 1e-4)와 α < 1/255 건너뜀 규칙이 가려진 Gaussian의 기울기를 0으로 만드는 코드 근거가 `04` D6입니다 |
| `../postmesh/` | 직접 연결은 없습니다. 3DGS 논문 결론(§8)이 "Gaussian에서 메시를 복원"을 후속 과제로 적은 점만 접점입니다 |
| `../sam3d/` | 이 저장소 분석에서는 3DGS와 연결된 서술을 찾지 못했습니다. 연결 주장은 하지 않습니다 |
| `../vggt/` | 3DGS는 카메라 자세와 희소 점을 SfM(COLMAP)에서 받습니다(§3). VGGT 분석 `03`의 표가 보여 주듯 피드포워드 자세 추정은 아직 정밀 임계값에서 BA에 못 미치므로, VGGT 출력을 3DGS 입력으로 바꾸는 것은 가설 단계입니다 |

## 5. 자료 표

| 항목 | 값 |
|---|---|
| 공식 코드 | github.com/graphdeco-inria/gaussian-splatting, HEAD `54c035f7834b564019656c3e3fcc3646292f727d`(2024-10-30), 마지막 push 2025-10-17, 별 약 24,800(GitHub API, 2026-12-28) |
| 라이선스 | "Gaussian-Splatting License": Inria와 MPII가 소유하고 연구·평가 목적의 비상업적 사용만 허용(LICENSE.md, GitHub API는 NOASSERTION) |
| 래스터라이저 | `submodules/diff-gaussian-rasterization`: 고정된 커밋 `9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0`(`dr_aa` 브랜치, 깊이 출력·안티앨리어싱 옵션 포함)와 main(`59f5f77e`)을 `gh api`로 읽음. 같은 라이선스 계열 |
| 서브모듈 | `simple-knn`, `fused-ssim`, `SIBR_viewers`는 clone에 비어 있고 읽지 않음 |
| 논문 | arXiv 라이선스 CC BY 4.0, ACM 판 PDF에 "© 2023 Copyright held by the owner/author(s). Publication rights licensed to ACM." 고지 |
