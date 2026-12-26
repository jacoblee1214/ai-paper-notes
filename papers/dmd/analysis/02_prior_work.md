# 02. 계보와 관계

## 1. 구성 요소 출처

| 구성 | 출처(논문 인용) | 이 논문이 한 일 |
|---|---|---|
| 확산 모델, 점수와 잡음 제거 | DDPM [21], Score-SDE [73,74], EDM [31] | 진짜·가짜 점수를 **확산된 분포의 점수**로 정의(식 3–5) |
| 증류 | Luhman 등 [47]·DSNO [93](노이즈–이미지 쌍 회귀), Progressive Distillation [51,65], InstaFlow [42,43], Consistency Models [48,75], TRACT [3], BOOT [16] | 쌍 회귀를 **보조 정규화**로만 남기고 주된 신호를 분포 일치로 바꿈 |
| 분포 일치 | GAN [15], GMMD [10,39] | 판별자 대신 **두 확산 모델의 점수 차**를 신호로 씀 |
| 점수 증류 | DreamFusion SDS [58], ProlificDreamer VSD [80], Diff-Instruct [50], Score Mismatching [85] | VSD의 "가짜 분포 점수를 따로 학습"을 **생성기 학습 전체**로 확장, 회귀 손실과 가중 식 (8) 추가 |
| 회귀 손실 | pix2pix [24], LPIPS [89], CM·InstaFlow의 LPIPS | 쌍 예시 수가 적어도(CIFAR는 교사 계산의 1% 미만이라고 서술, §3.3) 정규화로 충분하다고 주장 |
| 가이던스 | CFG [20] | 진짜 점수만 가이드된 예측으로 대체(§3.4) |

## 2. 이후 문헌이 바꾼 것 (arXiv 초록 수준, 2026-12-26 arXiv API)

| 논문 | 바꾼 것 |
|---|---|
| DMD2 (2405.14867, 같은 저자) | 회귀 손실과 쌍 데이터셋 제거, 가짜 점수가 생성 분포를 정확히 못 따르는 것이 불안정의 원인이라며 **두 시간 척도 갱신 규칙(TTUR)**, GAN 손실 추가, 다단계 생성기 |
| Diff-Instruct (2305.18455) | DMD 이전. 적분 KL(IKL)로 같은 형태의 기울기를 얻음. DMD가 비교(표 1, 6) |
| Score identity Distillation (2404.04057) | 가짜 점수 네트워크 학습 대신 세 가지 점수 항등식으로 손실을 만듦(초록) |
| Adversarial Distribution Matching (2507.18569, ICCV 2025) | 역 KL이 모드 붕괴를 유발할 수 있다며 확산 기반 판별자로 대체 |
| Phased DMD (2510.27684) | DMD를 다단계로 직접 늘리면 메모리·불안정이 커져 SNR 구간별로 나눔, 다양성 저하 지적 |
| Diversity-Preserved DMD (2602.03139) | DMD 최적화가 다양성을 줄인다고 보고, 첫 단계는 교사 목표 예측으로, 나머지는 DMD 손실로 학습 |
| A Better Critic Matters for DMD (2610.42135) | 큰 교사에 작은 비평가(가짜 점수)를 두면 학습 붕괴, 교사와 함께 비평가를 키우고 단계 조건 비평가(STAC) |
| DMD without Fake Score Network (2605.19256, NeurIPS 2026) | flow map 생성기에서는 가짜 점수 네트워크를 생성기 유도 대리항으로 대체 |
| DMD meets RL (2511.13649, ECCV 26) | 보상을 섞은 분포 일치, DMD를 보상 해킹 완화 정규화로 |
| Multi-Bandwidth DMD (2610.10989) | DMD와 Drifting Models의 목적이 사실상 같다는 동치 주장 |
| Disagreement-Aware DMD (2611.11898) | 교사–가짜 점수 불일치 크기를 갱신 세기 조절에 사용 |

초록만 읽었습니다(`04` 머리말).

## 3. 이 저장소의 다른 분석과의 관계

- `../ddpm/`, `../score_sde/`: 식 (3)–(5)의 `x_t = αx + σε`와 점수·평균 예측의 관계. 이 분석은 같은 가우스 닫힌 식 방식을 씁니다.
- `../classifier_free_guidance/`: 진짜 점수를 가이드된 예측으로 바꾸는 §3.4의 배경. 가이드된 예측은 어떤 확산된 분포의 점수와도 일치하지 않는다는 점이 DMD에서는 "진짜 분포"가 가이던스에 의존한다는 뜻입니다.
- `../ddim/`: 쌍 데이터를 만드는 결정적 ODE 풀이기. 가우스 데이터에서 ODE 사상이 아핀이라는 확인이 `03` §6에 있습니다.
- `../meanflow/`, `../consistency_dilemma/`는 이름이 비슷할 뿐 다른 논문입니다(`consistency_dilemma`는 LLM 일관성). 한 스텝 생성의 다른 길(평균 속도)은 `../meanflow/`입니다.
- `../stochastic_interpolants/`: 같은 묶음. 확산된 분포와 점수·속도의 관계를 일반 틀로 정리.
- `../progressive_distillation/`: 같은 묶음의 구현 모드(작성 중). 교사 궤적 정렬 증류의 출발점이라 이 논문의 반대편 계열입니다.
- 로봇 쪽 연결(05에서 다룸): flow·diffusion 정책을 적은 스텝으로 만드는 것.

## 4. 자료 표

| 항목 | 내용 | 확인 |
|---|---|---|
| 논문 라이선스 | CC BY 4.0 (arXiv abs) | 2026-12-26 |
| DMD(1) 코드 | 프로젝트 페이지에서 확인되지 않음 | 2026-12-26 |
| `tianweiy/DMD2` | DMD2 코드, CC BY-NC-SA 4.0(README), GitHub 메타데이터 license `NOASSERTION`, 별 1,490, 마지막 push 2025-03-05 | `gh api` 2026-12-26 |
| 학회 | CVPR 2024, DOI 10.1109/CVPR52733.2024.00632, 6613–6623 (Crossref) | 2026-12-26 |
