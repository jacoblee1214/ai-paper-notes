# 02. 선행 연구와 계보

## 1. 계보: 렌더된 특징 맵으로 Gaussian 특징을 배우는 흐름과 VODA의 자리

| 갈래 | 대표 | 감독이 Gaussian에 닿는 길 | VODA와의 관계 |
|---|---|---|---|
| NeRF 특징 증류 | Semantic-NeRF(In-place scene labelling), N3F, DFF, Panoptic Lifting, Contrastive Lift, SA3D 등 | 렌더된 특징·라벨 맵 손실 | 같은 기울기 경로(식 2). 논문은 3DGS 이후만 다룬다 |
| 렌더 기반 지도 학습(3DGS) | LangSplat, LEGaussians, FMGS, Feature 3DGS, GOI, LangSurf(CLIP), Gaussian Grouping(SAM 정체성), ILGS(둘 다) | 렌더된 맵을 외부 목표에 맞춤 | **베이스라인 GG, ILGS.** 추가 직접 항을 얹음 |
| 렌더 기반 자기 지도(3DGS) | OpenGaussian, LaGa, SAGA, Click-Gaussian, 3D 공간 열린 어휘 분할 | SAM 마스크 안은 당기고 밖은 밂(대조) | **베이스라인 OG, LaGa** |
| 직접 2D→Gaussian 연관 | Lifting by Gaussians(화소당 최대 기여 Gaussian에 라벨), Dr. Splat(CLIP을 지배적 또는 상위 k Gaussian에 등록), Quantile Rendering(분위 샘플링) | 렌더 최적화 없이 소수 기여자에만 배정 | 논문 그림 2b. "화소당 희소" 연관이라 VODA의 직접 비교 대상이지만 **표에는 없음**(재현 비교 없음) |
| 재구성 시점 대응 | Segment then Splat(STS) | 사전 마스크로 Gaussian을 물체 집합으로 나누고 최적화 | 부록 A.3, 표 7–8. 재구성이 달라 대응 효과를 분리하지 못한다고 저자도 인정 |
| 물체 인식 재구성 | ObjectGS | 재구성 중 물체 ID | 인용만 |

- 논문의 위치 주장: 두 패러다임(지도, 자기 지도)이 **같은 w_i 가중 경로**를 공유하므로 "어떤 Gaussian에 감독이 가는가"를 바꾸는 것이 별개의 축이라는 것(§3.1, §2).
- 이 구분은 새롭지만 새 손실의 형태는 단순합니다. 분리된 목표를 군집 구성원에 평균내어 거는 방식은 **의사 라벨 전파(self-training)** 의 한 형태입니다. 목표가 렌더 F(p)에서 오므로, 지배적 기여자가 틀리면 그 오류가 같은 군집 전체로 퍼집니다. 이것이 저자가 인정한 한계(맞닿은 물체 병합)의 원인이고 푸시 손실이 일부만 막는 이유입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 새로움 |
|---|---|---|
| 알파 블렌딩, T_i α_i 가중, α < 1/255 건너뛰기, T < 1e-4 조기 종료 | 3DGS(Kerbl 외, TOG 2023, arXiv:2308.04079) | 없음. VODA는 조기 종료를 끈 포워드를 따로 둠 |
| Gaussian별 특징을 렌더 맵으로 학습 | Feature 3DGS, LangSplat, Gaussian Grouping 등 | 없음 |
| 코사인 거리 대조 목적함수 | LaGa(식 10의 기준) | 직접 손실의 거리만 교체 |
| 깊이 간격 군집(식 3–4) | 이 논문(깊이 간격과 중앙값 기반 임계값) | 있음. 단순한 휴리스틱 |
| 분리된 알파 가중 목표 집계(식 5) | 이 논문 | 있음 |
| 푸시 손실(식 7) | 대조 학습의 마진 형태 | 작음 |
| 물체 제거로 완전성 진단(Removal-3D, RDE) | SPIn-NeRF류 제거·인페인팅 평가의 아이디어, 합성 짝 깊이는 이 논문 | 있음(미공개) |

## 3. 가까운 대안과 차이

- **Lifting by Gaussians, Dr. Splat, Quantile Rendering:** 렌더 손실을 쓰지 않고 소수 기여자에게 직접 배정. 완전성 문제를 "기여 규칙이 희소하다"로 보고 VODA는 "군집 전체"로 해결합니다. 이 비교는 논문 안에서 정성(그림 2)일 뿐 정량 표가 없습니다.
- **Segment then Splat:** 재구성 때 물체 집합을 고정합니다. 표 7에서 mIoU는 GG보다 높지만 mRDE는 더 나쁩니다(62.10). 단 STS는 다른 재구성이라 PSNR 28.2로 장면 품질도 낮아 비교가 섞여 있습니다.
- **기울기 재조정(Normalize, Clamp)과 KNN 전파(표 6):** 저자가 만든 대조군입니다. 정의와 하이퍼파라미터가 본문에 없습니다(`04` C7).

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `sam2/` | VODA의 목표(SAM 마스크)는 SAM 계열 분할이 만든 2D 마스크에 의존한다. 마스크의 품질과 객체 ID 일관성(LaGa는 SAM 마스크 레벨 3개, ScanNet은 큰 레벨 하나)이 그대로 상한이 된다. SAM 2의 영상 메모리는 다시점 일관성에 쓸 수 있는 대안 경로 |
| `vggt/` | 다시점 기하를 피드포워드로 구하는 갈래. VODA는 장면별 최적화된 3DGS를 전제하고 COLMAP 카메라를 쓴다. 두 갈래의 접점은 "3D 구조에 직접 감독이 닿는가"라는 질문 |
| `construct_validity/` | "렌더 마스크 mIoU가 3D 선택 완전성의 대리 지표인가"는 구성 타당도 질문이다. 그 논문의 점검 틀(구성 정의, 대리 지표, 상관)에 Removal-3D/RDE를 놓고 볼 수 있다(`03` §4) |
| `benchmark_health_index/`, `evaluation_cards/` | 새 벤치마크(Removal-3D)의 문서화 항목(장면 수, 물체 수, 정답 생성, 공개 여부)이 평가 카드 항목에 해당. 이 논문은 장면 수만 적고 물체 수와 공개는 비어 있다 |
| 3D Gaussian Splatting 원전(이 저장소에 아직 분석 없음) | 렌더 가중과 조기 종료의 원전 |

## 5. 코드와 자료 표

| 자료 | 라이선스 | 별 | 마지막 push | 메모 |
|---|---|---|---|---|
| jhxcho/voda (이 논문) | GitHub 라이선스 없음(최상위 LICENSE 없음), `rasterization/`은 Inria 비상업 연구 라이선스 | 33 | 2026-11-26 | 65 MB(clone `--depth 1`), 커밋 `7c9bfce`. LaGa 위 VODA와 CUDA 래스터라이저만. Removal-3D, RDE, 나머지 세 베이스라인 구현 없음 |
| SJTU-DeepVisionLab/LaGa | 표시 없음 | 68 | 2025-06-03 | `baselines/laga/`는 이 저장소를 가져온 사본(VODA.md에 변경 3건 기재) |
| yanmin-wu/OpenGaussian | NOASSERTION | 224 | 2025-05-27 | 논문의 베이스라인. VODA 구현은 미공개 |
| lkeab/gaussian-grouping | Apache-2.0 | 1,082 | 2024-07-04 | 같음 |
| graphdeco-inria/gaussian-splatting | NOASSERTION(Inria 비상업) | 24,702 | 2025-10-17 | 래스터라이저의 기반. VODA 래스터라이저가 이 파일 머리말과 라이선스를 이어받음 |
| 프로젝트 페이지 jhxcho.github.io/voda/ | - | - | - | 영상, 정성 비교. "Removal-3D soon" 표시(2026-12-10) |
| Removal-3D, RDE | 미공개 | - | - | README TODO |

(GitHub 정보는 `gh api`로 2026-12-10에 확인했습니다. ILGS 저장소는 확인하지 않았습니다.)
