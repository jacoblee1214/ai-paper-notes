# 02. 계보와 주변 연구

이웃 논문의 요약은 **초록 수준**입니다(arXiv API로 제목·초록만 확인, 2027-01-02). 본문을 읽지 않았고 수치는 초록에 적힌 것만 인용합니다. 예외로 iCT(2310.14189), ECT(2406.14548), sCM(2410.11081)은 2027-01-02에 PDF 본문을 읽었고(`03` §10.1, `04` C16, C17) 아래 해당 행에 본문 수준 내용을 붙였습니다.

## 1. 계보: 이 논문 이전

| 구성 요소 | 출처 | 이 논문에서의 위치 |
|---|---|---|
| PF ODE와 점수 기반 모형 | Song 외 2021(SDE) | 식 1–3의 바탕. 이 저장소 `../score_sde/`. 일관성 함수는 PF ODE의 흐름 사상 |
| 설계 공간, σ(t) = t, ρ = 7 격자, 헌 솔버, c_skip·c_out 꼴 매개화, σ_data = 0.5 | EDM(Karras 외 2022) | 모든 실험의 교사와 초기화, 식 5의 꼴, 시간 격자, T = 80, ε = 0.002. 이 저장소 `../edm/`(60번). 표 1·2의 EDM 행(NFE 35, 79)이 같은 모델 |
| 결정적 DDIM 표집 | Song, Meng, Ermon 2020 | 표 1의 DDIM 행(NFE 50, 20, 10). 이 저장소 `../ddim/` |
| 점진적 증류(PD) | Salimans, Ho 2022 | 직접 비교 대상. 합성 데이터 없이 증류하는 유일한 선행(§2). 이 저장소 `../progressive_distillation/` |
| 지식 증류, DFNO | Luhman 2021, Zheng 2022 | 큰 합성 데이터가 필요한 증류(표 1의 별표 행) |
| 정류 흐름 + 증류 | Liu 외 2022 | 표 1의 1, 2, 3-정류 흐름(+증류) 행. 이 저장소 `../rectified_flow/`(61번) |
| 신경 흐름 | Biloš 외 2021 | 자기 일관성의 정의가 같되 가역성을 요구하지 않는 점이 다름(§3) |
| 목표망, 모멘텀 인코더 | DQN(Mnih 2015), BYOL(Grill 2020), MoCo(He 2020) | 식 8의 EMA + stopgrad(§4, §7). 이 저장소 `../byol/` |
| 솔버 | 오일러, 헌(Karras 외 2022) | 식 6의 Φ |
| LPIPS, RAdam | Zhang 외 2018, Liu 외 2019 | CD·CT의 거리와 최적화기(부록 C) |

## 2. 이후 연구: 이 논문이 무엇을 바꿨나 (초록 수준)

| 논문 | arXiv | 초록에서 확인한 내용 | 이 분석과의 관계 |
|---|---|---|---|
| Consistent Diffusion Models (Daras 외) | 2302.09057 | 확산 샘플링의 표류(drift)를 줄이려고 일관성을 학습 | **이름만 비슷한 다른 방법**. 이 논문(일관성 함수)과 무관하며 인용을 섞지 않도록 주의 |
| Improved Techniques for Training Consistency Models (iCT, Song, Dhariwal) | 2310.14189 | CT가 "이전에 간과된 결함"을 가졌다며 교사의 EMA를 없애고, LPIPS 대신 Pseudo-Huber, 로그정규 잡음 스케줄, 주기적 이산화 단계 두 배 증가를 제안. LPIPS가 평가에 편향을 준다고 적음. 1스텝 FID CIFAR-10 2.51, ImageNet 64 3.25, 2스텝 2.24와 2.77을 보고 | 정리 2와 표 1·2의 LPIPS 사용을 직접 고침. **본문 정독(2027-01-02): 고친 "결함"은 정리 2의 논거 (i)(θ⁻ ≠ θ에서 CT ≈ CD라는 추론)이고 델타 분포 토이의 명제 1로 보입니다(`04` C16). `03` §4의 유한 N 옌센 간극과는 다른 문제입니다.** 표 2·3의 FID는 단일 값이고 FastGAN·StyleGAN-XL 계열은 ImageNet 특징을 판별기에 쓴다는 이유로 비교에서 제외 |
| Consistency Trajectory Models (CTM, Kim 외) | 2310.02279 | CM을 일반화해 한 네트워크가 점수와 임의 시각 사이의 이동을 모두 출력. 품질–속도 교환을 자연스럽게 제공 (ICLR 2024) | 일관성 함수의 (t → ε)를 (t → s)로 일반화. `../meanflow/`의 (r, t) 평균 속도와 같은 계열 |
| Latent Consistency Models (LCM) | 2310.04378 | 사전학습 잠재 확산(Stable Diffusion)에 CD를 적용해 2–4스텝 추론 | CD의 대규모 응용 |
| Multistep Consistency Models | 2403.06807 | CM과 TRACT를 통합해 1스텝 CM과 ∞스텝 확산 사이를 보간. 2–8스텝으로 ImageNet 64에서 FID 1.4(8스텝)를 보고 | `03` §5의 다단계 표집 분석의 확장(구간을 나눠 학습) |
| Consistency Models Made Easy (ECT, Geng 외) | 2406.14548 | 확산 모델을 CM의 특수한 경우로 보고 사전학습 확산 모델에서 출발해 일관성 조건을 점점 강하게 조인다. CIFAR-10 2스텝 FID 2.73을 A100 1장 1시간에 달성해 CD(수백 GPU 시간)에 맞먹는다고 적음 | 이산화 Δt → 0 커리큘럼. 본문 정독(2027-01-02): 초록의 2.73은 q = 256 고정의 1시간 설정이고 표 1의 2스텝은 2.11–2.20, 1스텝 3.60은 iCT-deep 2.51보다 나쁨(`04` C17). `03` §10.2의 닫힌 식 고정점 계산은 커리큘럼의 고정점 열이 사슬 길이 K^{−0.34}로만 줄어 같은 K에서 ρ = 7 격자와 같다고 보임(학습 동역학은 모델링하지 않음). 이 저장소 `../decoupled_meanflow/`가 인용하는 계열 |
| Truncated Consistency Models (TCM) | 2410.14895 | 모든 중간 시각의 잡음 제거까지 학습하는 패러다임이 1스텝 생성에 불리하다고 보고, 시간 구간을 잘라 학습 (ICLR 2025) | `03` §2의 F\* 크기 관찰(작은 t에서 목표가 매우 작음)과 같은 종류의 지적 |
| Simplifying, Stabilizing and Scaling Continuous-Time CMs (sCM, Lu, Song) | 2410.11081 | 확산 과정과 CM의 매개화를 통합하고 연속시간 불안정의 원인을 분석해 1.5B 모델까지 확장. 2스텝 FID CIFAR-10 2.06, ImageNet 64 1.48, 512 1.88 (ICLR 2025 구두) | 부록 B의 연속시간 손실이 실제로 규모에서 작동하게 됨. `03` §6의 g = ∂_t f + ∂_x f · v 잔차가 그 손실의 핵심 항. 본문 정독(2027-01-02): 한계 절이 "참 사상의 접선이 서포트가 끊긴 다봉 데이터에서 병리적일 수 있다"고 추측으로 적음(`03` §1의 L\*와 같은 현상, 수치는 없음). 교사 FID 2.01, 1.33, 1.73 대비 2스텝이 10% 이내 |
| Consistency Flow Matching | 2407.02398 | 속도 일관성으로 직선 흐름을 정의 | 일관성을 속도장에 적용. `../csfm_flow_source/` 계열 |
| One Step Diffusion via Shortcut Models | 2410.12557 | 노이즈와 스텝 크기에 조건을 준 한 네트워크로 1단계 생성 | `../meanflow/`, `../alphaflow/`와 같은 계보 |
| Towards a mathematical theory for consistency training (Li 외) | 2402.07802 | 일관성 학습이 Wasserstein 거리 ε 안의 표본을 내려면 학습 스텝 수가 d^{5/2}/ε 차수를 넘으면 충분함을 보임 | 정리 2의 유한 N 비자명 버전. `03` §4(CT 고정점이 N^-0.33로 수렴)는 1차원 토이의 수치이고 이 논문의 상한과 직접 비교하지 않음 |
| Consistency Policy (Prasad 외) | 2405.07503 | 사전학습 Diffusion Policy에서 일관성 증류로 visuomotor 정책을 한 자릿수 빠르게 추론 | 로봇 응용(한 스텝 visuomotor 정책) |
| One-Step Diffusion Policy | 2410.21257 | 확산 정책을 한 스텝으로 증류 | 같은 맥락 |

## 3. 같은 저장소의 다른 분석과의 관계

| 분석 | 관계 |
|---|---|
| `../edm/` (60번) | **같은 닫힌 식 잡음 제거기 방식**(1차원 가우시안 혼합, 분위수 격자, 가우스-에르미트 구적법)과 표기(σ = t, ρ = 7, 헌)를 씁니다. EDM은 샘플러와 전처리가 주제였고, 여기서는 그 위에서 **PF ODE의 흐름 사상 자체**(정확한 일관성 함수)를 닫힌 식으로 구해 CD·CT 손실을 검산합니다. EDM의 F 목표 분산 1 성질은 일관성 함수의 F\*에는 유지되지 않음을 `03` §2에서 보입니다(작은 t에서 E[F\*²] = 6e-4 ~ 2e-2) |
| `../rectified_flow/` (61번) | 1차원에서는 흐름의 단조성 때문에 최적 운송 결합이 분위수 사상이라는 같은 사실을 씁니다. 여기서 f\*(x, t) = Q_ε(F_t(x))는 PF ODE의 (시각 t → ε) 결합이고, 정류 흐름에서 "reflow의 고정점이 단조 결합"인 것과 같은 구조입니다. 정류 흐름 쪽은 경로의 직선성, 여기는 경로의 **끝점**이 주제 |
| `../progressive_distillation/` | 직접 비교 대상(표 1·2의 PD 행). PD는 "학생 한 스텝 = 교사 두 스텝"의 반감, CD는 "학생 한 스텝 = 교사 N − 1 스텝 전체"를 한 번에 학습합니다(`03` §3: CD 고정점의 한 번 평가 = 격자 위 교사 표집기의 출력) |
| `../dmd/` | 같은 "확산을 한 스텝 생성기로 증류"이되 노이즈–이미지 쌍 대신 분포를 맞춤. CM은 쌍(궤적 끝점)을 맞춤 |
| `../meanflow/`, `../alphaflow/`, `../decoupled_meanflow/` | MeanFlow는 CM을 (r, t) 두 시각의 평균 속도로 일반화합니다(`../meanflow/` 02가 "경로를 데이터 쪽에 고정(r ≡ 0)한 계열"로 분류). α-Flow는 이산 일관성 훈련을 한 매개변수 α 가족의 한 점으로 둡니다. 이 폴더의 결과(CT 고정점의 옌센 간극, f\*의 큰 립시츠 상수)는 그쪽이 "일관성 항"을 어려운 최적화로 본 이유의 닫힌 식 쪽 근거입니다 |
| `../sd3_rectified_flow/`, `../ddim/`, `../score_sde/`, `../byol/` | 각각 정류 흐름 스케일링, σ-축 오일러 스텝, PF ODE의 출처, 식 8의 EMA + stopgrad의 출처 |
| `../consistency_dilemma/` | **이름만 겹칩니다.** LLM의 생성자–평가자 일관성을 다루는 무관한 논문입니다. 혼동을 피하려고 이 폴더는 `consistency_models/`로 이름을 정했습니다 |


## 4. GitHub·자료 표

| 자료 | 내용 | 라이선스 | 크기·별·마지막 push | 확인 |
|---|---|---|---|---|
| arXiv:2303.01469 | 논문 v2(2023-05-31, 31 MB), v1(2023-03-02, 48 MB) | arXiv 비독점 배포 라이선스(CC가 아님, abs 페이지) | 두 판 | v2를 받아 `pdftotext`로 변환, v1도 받아 표와 수치를 대조 |
| github.com/openai/consistency_models | 공식 PyTorch 구현(ImageNet 64, LSUN 256), guided-diffusion 기반 | MIT(GitHub API) | 저장소 59 KB, 별 6,472, 포크 432, 마지막 push 2024-03-22 | `repo/`에 얕은 clone, 커밋 `e32b69e`, 정적으로만 읽음 |
| github.com/openai/consistency_models_cifar10 | 공식 JAX 구현(CIFAR-10), score_sde 기반 | Apache-2.0(GitHub API) | 저장소 2.7 MB, 별 155, 마지막 push 2023-08-22 | `repo/`에 얕은 clone, 커밋 `d086e77`, 정적으로만 읽음 |
| ICML 2023 공식 일정 데이터 | `icml.cc/static/virtual/data/icml-2023-orals-posters.json` | — | 2,020건 | 2027-01-02 확인: 제목 "Consistency Models", Accept (Poster), Poster Session 4, 2023-07-26 |
| PMLR v202 | `proceedings.mlr.press/v202/song23a.html` | — | 쪽 32211–32252, 공개일 2023-07-03 | 페이지 메타데이터 확인 |
| 사전학습 체크포인트 | 저자 공개(ImageNet 64, LSUN 등 CD·CT·EDM) | — | 받지 않음 | 크기를 확인하지 않았고 모델 추론은 이 맥 범위 밖 |
