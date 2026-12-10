# 01. 논문 분석: The Mask Is Not the Object (VODA)

*The Mask Is Not the Object: Volumetric Supervision for 3D Gaussian Segmentation* (Jeonghwan Cho, Minsu Kim, Junyoung Hong, Seon Joo Kim, 연세대). arXiv:2611.21383 **v1**(2026-11-16, 하나뿐, 분석일 2026-12-10), cs.CV. 제목은 v1에서 확인했고 다른 논문과 섞이지 않았습니다. 프로젝트 페이지 jhxcho.github.io/voda/, 코드 github.com/jhxcho/voda.

## 0. 판본, 학회, 라이선스

- **학회:** NeurIPS 2026 **포스터**(메인 트랙). 공식 목록 `neurips.cc/static/virtual/data/neurips-2026-orals-posters.json`(2026-12-10 확인)에서 id 153386, decision "Accept (poster)", eventtype Poster, sourceurl이 OpenReview의 NeurIPS.cc/2026/Conference 그룹입니다. 주소 `neurips.cc/virtual/2026/poster/153386`, OpenReview `openreview.net/forum?id=Lm87XRTCbZ`. arXiv comment도 "Accepted at NeurIPS 2026"입니다.
- **라이선스:** arXiv abs 페이지가 arXiv 비독점 배포 라이선스(`arxiv.org/licenses/nonexclusive-distrib/1.0/`)를 표시합니다. CC BY가 아니므로 논문 그림은 공개본에 넣지 않습니다.
- **코드 공개 범위(2026-11-26 커밋 `7c9bfce`):** 깊이 인지 래스터라이저(CUDA)와 LaGa 위의 VODA, LERF-OVS·ScanNet 평가 스크립트. **Removal-3D 벤치마크와 RDE 평가는 TODO로 남아 있고(README, 프로젝트 페이지 "Removal-3D soon"), OpenGaussian, Gaussian Grouping, ILGS 위의 구현은 없습니다**(`04` D8).

## 1. 문제

3DGS 분할 방법(LangSplat, LEGaussians, OpenGaussian, Gaussian Grouping, ILGS, LaGa 등)은 Gaussian별 특징 f_i를 **렌더된 2D 특징 맵**에 대한 손실로 학습하고, 평가도 렌더된 마스크나 보이는 표면 라벨로 합니다. 저자의 주장은 이렇습니다.

1. 알파 블렌딩 특징 감독은 각 Gaussian에 기여 가중 w_i = T_i α_i에 비례하는 기울기를 줍니다(식 1–2). 지배적 기여자 몇 개만 맞춰도 렌더 마스크는 맞습니다.
2. 그래서 가려졌거나 기여가 낮은 같은 물체의 Gaussian은 약하게(또는 전혀) 감독되고, 선택하면 **렌더 마스크는 맞는데 3D 선택은 불완전**합니다(그림 1). 물체를 지우면 잔여가 보입니다.
3. 그 간극을 재는 평가가 없습니다: ScanNet 라벨은 보이는 표면만 덮습니다(§4.1).

## 2. 방법 (식 번호는 논문 그대로)

VODA는 베이스라인의 특징 학습에 **손실 두 개를 더하는 플러그인**입니다. 재구성된 장면(기하, 불투명도), 특징 표현, 추론 시 선택은 바꾸지 않아 추론 비용이 없습니다(§3.4).

| 단계 | 식 | 내용 |
|---|---|---|
| 렌더 | (1) | F(p) = Σ_{i∈G(p)} w_i(p) f_i, w_i = T_i α_i |
| 기울기 | (2) | ∂L_rend/∂f_i = Σ_{p: i∈G(p)} w_i(p) ∂L_rend/∂F(p) |
| 깊이 군집 | (3) | 인접 기여자 깊이 간격이 τ(p) = clip(γ·median(간격), τ_min, τ_max)를 넘으면 자른다. 래스터라이저는 조기 종료를 끈다 |
| 군집 선택 | (4) | C*(p) = argmax_k Σ_{i∈C_k} w_i(p) (총 기여가 가장 큰 군집) |
| 목표 집계 | (5) | F̂_i = sg[Σ_{p∈P_i} α_i(p) F(p) / (Σ α_i(p) + ε)], P_i = 군집 C*(p)에 i가 든 화소 |
| 직접 손실 | (6) | L_direct = (1/\|G_sel\|) Σ \|\|f_i − F̂_i\|\|²₂. LaGa는 코사인(식 10) |
| 푸시 손실 | (7) | L_push = (1/\|Q\|) Σ_{(p,q)} max(0, cos(F(p),F(q)) − m), 서로 다른 마스크의 화소쌍 |
| 합 | (8) | L = L_base + λ_direct L_direct + λ_push L_push |

- **핵심 아이디어:** 목표 F̂_i는 전체 렌더 F(p)에서 만들어 **분리(sg)**하고, 손실을 Gaussian 특징에 직접 걸어 w_i 가중을 우회합니다. 지배적 기여자가 이미 잘 맞춘 F(p)를 같은 깊이 군집의 저기여 Gaussian에게 나눠 주는 방식입니다(§3.3).
- **하이퍼파라미터(부록 A.1):** γ = 15, [τ_min, τ_max] = [0.05, 1.0], λ_direct = 0.5, λ_push = 0.1, m = 0.3. 네 베이스라인이 공유하고 베이스라인별 조정은 없다고 합니다. T_int = 5(OpenGaussian, LaGa: 기존 특징 단계 안), Gaussian Grouping·ILGS는 기하·외형·분류기를 얼리고 **5,000 반복의 특징 미세조정 단계를 덧붙이며** T_int = 1.
- **이 논문이 하는 구별:** 직접 연관 방법(Lifting by Gaussians, Dr. Splat, Quantile Rendering)은 화소마다 지배적 또는 상위 k 기여자에만 라벨을 붙이므로 희소하다는 것(§2, 그림 2b). VODA는 깊이 군집 전체에 감독을 줍니다.

## 3. 평가 도구 (§4.2, 부록 A.2)

- **Removal-3D:** Blender와 BlenderKit 자산으로 만든 합성 실내 장면 **3개**(Table, Kitchen, Room). 대상 물체마다 전체 장면과 물체를 뺀 장면의 깊이 맵 쌍, 마스크, COLMAP 카메라. 물체 수는 본문에 없습니다. 테스트 시점은 장면마다 8개(frame_00, 20, …, 140).
- **RDE:** 예측 Gaussian 집합을 지운 렌더 깊이(식 12: D = Σ T_i α_i z_i, 정규화 없음)의 전후 차이 ΔD_pred를 참 차이 ΔD_gt(식 11)와 비교합니다. 전체 장면 깊이에 전역 스케일·오프셋(식 13)을 맞추고, ΔD_pred를 |ΔD_gt|로 **클립**(식 14)한 뒤 GT 마스크 Ω_o 안에서 평균 절대 오차(식 15)를 구합니다. 집계는 시점 → 물체 → 장면 → 3장면 평균(식 16–18). mIoU를 보완 지표로 같이 냅니다.

## 4. 실험과 인쇄된 결과

| 표 | 내용 | 핵심 수치 |
|---|---|---|
| 1 | LERF 선택 후 렌더 방식(select-then-render) mIoU, mAcc@0.25 | 평균 mIoU: OpenGaussian 37.12→42.98, LaGa 56.80→60.28, GG 22.75→43.73, ILGS 30.00→49.62 |
| 2 | ScanNet 텍스트 질의 3D 의미 분할(19/15/10 클래스) | OpenGaussian 26.20→29.00, LaGa 32.20→33.20 (19클래스), 다른 분할은 +0.02~+2.8 |
| 3 | Removal-3D mIoU, mRDE | 평균 mRDE: OG 39.31→27.34, LaGa 36.93→21.66, GG 50.05→38.12, ILGS 49.98→35.65. 12칸 모두 mRDE가 내려가고 mIoU가 오름 |
| 4–5 | 절제: 감독 전달(렌더 대 직접), 푸시, 알파 가중 | GG에서 렌더 변형 LERF mIoU 12.40, 직접 43.73 |
| 6 | 대안: Normalize, Clamp, KNN | 모두 Removal-3D에서 베이스라인보다 나쁨(OG mRDE 39.3 → 69–73) |
| 7–8 | Segment then Splat 비교 | STS mIoU 38.37, mRDE 62.10, PSNR 28.2 |
| 9, 그림 7 | 회수된 Gaussian의 렌더 기여 | 회수 집합이 max w < 1/255 비율이 +10.2~15.9%p(Removal-3D 세 장면) |
| 10–12 | γ, τ 클램프, 주입 시점 민감도 | mIoU 폭 0.43, 1.03 pt |
| 13 | 내부 대 경계 mRDE | 감소폭이 내부와 경계에서 비슷 |
| 14 | 학습 비용(RTX A5000) | 반복당 +47.7%(OG), +299%(GG), 전체 파이프라인 +10분, +20분 |
| 15–17 | VODA 3회 반복(평균 ± 표준편차), 기준선은 고정 | LERF, ScanNet, Removal-3D |
| 18–20 | 실세계 쌍 촬영(SPIn-NeRF 10, 360-USID 7), VLM 판정 80건 | 프록시 RDE 거의 불변, VLM 41 대 12 |

## 5. 주장과 근거 위치 (검증 결과는 `04`)

| # | 논문의 주장 | 근거 위치 | 우리 판정 |
|---|---|---|---|
| A1 | 렌더 기반 감독의 기울기가 w_i에 비례해 저기여 Gaussian이 약하게 감독된다 | 식 (1)–(2), §3.1 | 식은 맞음. 기울기가 w에 비례하는 것은 사실이나, 이것이 곧 약한 **학습**은 아님(Adam은 크기를 정규화, `03` §2). 정확한 0은 조기 종료 때만 |
| A2 | 깊이 군집 직접 감독이 w 가중을 우회한다 | 식 (5)–(6), §3.3 | 식 기준 맞음(기울기에 w 없음). 공개 코드와 사소한 차이 있음(`04` D1–D4) |
| A3 | 네 베이스라인에서 Removal-3D 볼륨 분할이 일관되게 개선 | 표 3 | 12칸 모두 개선(표 일치). 장면 3개라 군집 구간은 OG, ILGS에서 0을 포함(`03` §5) |
| A4 | LERF, ScanNet에서 유지·개선 | 표 1–2 | 평균은 맞음. ScanNet 개선은 시드 3회로도 개별 유의하지 않음 |
| A5 | 직접 감독이 주 이득의 원천 | 표 4 | 방향은 지지. 단 "렌더 변형"이 기준선보다 나쁜(12.40 < 22.75) 점은 통제 설계 의문 |
| A6 | 회수 Gaussian은 낮은 기여 쪽 | 그림 7, 표 9 | 수치 일치. 선택 효과(회수 집합은 정의상 남은 집합)라 인과 증거가 아님 |
| A7 | 가중 재조정, 공간 전파는 같은 이득을 못 낸다 | 표 6 | 방법 정의와 튜닝이 본문에 없고 일부는 붕괴(mIoU 1.5)해 약한 증거 |
| A8 | Removal-3D, RDE는 선택 완전성을 잰다 | §4.2, 부록 A.2 | 클립과 Ω 한정 때문에 과제거를 벌하지 않음(`03` §4). 벤치마크 미공개 |

## 6. 저자가 적은 한계(§5)와 우리가 더하는 한계

- **저자:** 깊이 군집은 맞닿은 물체를 합치거나 속이 성긴 물체를 쪼갤 수 있고, 가려진 Gaussian은 특징 정답이 없어 간접으로만 평가하며, 정확한 볼륨 평가는 합성 세 장면에서만 됩니다.
- **더하는 것:** (1) 베이스라인 반복 분산이 없음(VODA만 3회). (2) 장면 군집 수가 3–4개. (3) GG·ILGS는 베이스라인이 없는 추가 5,000 반복 단계를 받아 학습 예산이 다름(`03` §6). (4) LERF mAcc의 분모가 방법마다 다름(`03` §5.4). (5) τ가 절대 단위라 장면 척도에 의존(`03` §3). (6) Removal-3D, RDE 미공개라 이 논문의 핵심 표를 외부에서 재현할 수 없음.

## 7. 체크리스트와 본문의 어긋남(보고용)

- NeurIPS 체크리스트 5번(데이터·코드 공개)은 "N/A, We will provide it later"인데 코드는 일부 공개, 13번(새 자산)은 "새 자산 없음"인데 Removal-3D가 새 벤치마크입니다.
- 16번(LLM 사용)은 "글 다듬기"라 답했으나 부록 A.7의 VLM 판정(GPT-5.6)은 평가 구성 요소입니다.
