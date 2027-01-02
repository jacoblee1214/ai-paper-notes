# 02. 계보와 주변 연구

이웃 논문의 요약은 초록 수준입니다(arXiv API로 제목·초록만 확인, 2027-01-02). 다만 2209.14577(Liu), 2405.20320, 2410.07303은 2027-01-02에 본문을 읽었고 그 내용은 `03` §10.2, §10.4와 `04` C4, C5, C7에 있습니다. 나머지는 본문을 읽지 않았고 수치를 인용하지 않습니다.

## 1. 계보: 이 논문 이전

| 구성 요소 | 출처 | 이 논문에서의 위치 |
|---|---|---|
| 신경 ODE와 최대우도 학습 | Chen 외 2018 [6] | 식 (19): 종점 분포만 맞추므로 경로가 불특정이고 시뮬레이션과 시간 역전파가 필요하다고 비판(4절). 정류 흐름은 경로(보간 곡선)를 먼저 정해 회귀로 푼다 |
| 점수 기반 모형, 확률 흐름 ODE | Song 외 2021 [73] | VP, sub-VP, VE ODE가 비선형 정류 흐름이라는 명제 3.11의 대상. 코드 기반도 [73]의 코드를 고쳐 씀(5.2절) |
| DDPM, DDIM | Ho 외 2020 [23], Song 외 2021 [70] | VP ODE가 DDIM의 연속시간 극한과 같다고 서술(2.3.1절). 한 스텝 결과의 비교 대상 |
| 확산 설계 공간 정리 | EDM [29] (이 저장소 `edm/`), iDDPM [54] | 관련 연구에서 "설계 공간이 복잡하다"는 배경으로만 인용. 정류 흐름은 보간을 선형으로 고정해 이 공간을 없앤다는 입장 |
| 최적 운송과 1차원 단조 결합 | Santambrogio [65], Villani [84, 85] | 정리 3.10(1차원에서 직선 결합 = 단조 결합 = 모든 볼록 c 최적)의 근거. 논문은 보조정리 2.8, 정리 2.9를 인용 |
| 영상 변환 | CycleGAN [100], SDEdit [50], EGSDE [97] | 5.3절의 비교 서술. 정류 흐름은 ODE의 가역성으로 주기 일관성이 자동이라고 주장 |
| Nadaraya–Watson 추정량 | 고전 비모수 통계 | 식 (5), 토이용 속도장 추정 |
| LPIPS, DDPM++ U-Net, AdamW | 각각 [96], [73], [45] | 증류 손실(k = 1), 신경망 구조, 변환 실험의 최적화기 (부록 A) |

## 2. 동시기 연구 (2022년 9–10월)

이 논문은 arXiv 2209.03003(2022-09-07)이고, 같은 시기에 거의 같은 학습 목표가 독립적으로 나왔습니다.

| 논문 | arXiv | 초록에서 확인한 내용 | 이 논문과의 관계 |
|---|---|---|---|
| Rectified Flow: A Marginal Preserving Approach to OT (Liu) | 2209.14577 (v1 2022-09-29) | 특정 볼록 비용 c를 줄이는 단일 목적 변형. 주변분포 제약을 자동으로 보존하며 c를 단조 감소시키는 "내부 접근" | 이 논문의 3.4절이 "별도 논문 [42]"로 미루는 것(기울기장 제한과 2차 최적). 같은 연구실 |
| Flow Matching for Generative Modeling (Lipman 외) | 2210.02747 | 고정된 조건부 확률 경로의 벡터장을 회귀하는 시뮬레이션 없는 CNF 학습. 확산 경로를 포함하는 가우시안 경로 족 | 같은 조건부 목표를 동시에 제안. 로봇 쪽 이웃 저장소의 `flow_matching/`에 분석이 있으나 rectified flow와의 수치 비교는 없음(그 분석이 "동시기 연구, 수치 비교 안 함"이라고 적음) |
| Building Normalizing Flows with Stochastic Interpolants (Albergo, Vanden-Eijnden) | 2209.15571 | 기저와 목표 사이를 보간하는 시간 의존 밀도의 확률 흐름으로 속도를 추정. 속도에 대한 단순한 이차 손실, ODE만 사용 | 명제 3.11과 같은 "보간 → 속도 회귀" 구조. 이 저장소 `score_sde/`의 04가 이미 비교 대상으로 언급 |

## 3. 이후 연구: 이 논문이 무엇을 바꿨나

| 논문 | arXiv | 초록 수준의 내용 | 이 분석과의 관계 |
|---|---|---|---|
| Minimizing Trajectory Curvature of ODE-based Generative Models (Lee 외) | 2301.12003 | 확산, 정류 흐름, 흐름 매칭의 느린 샘플링을 궤적의 높은 곡률 탓으로 돌리고, 순방향 과정을 학습해 곡률을 줄임 | 곡률 = 직선성 S의 동기. 본문 §5에서 S를 재는 것과 같은 문제의식 |
| Improving and generalizing flow-based generative models with minibatch OT (Tong 외) | 2302.00482 | 일반화 조건부 흐름 매칭(CFM), 기저가 가우시안일 필요 없음, 미니배치 OT로 결합을 고름 | 결합을 고르는 다른 경로: reflow 대신 OT 결합을 처음부터 사용 |
| InstaFlow (Liu 외) | 2309.06380 | Stable Diffusion에 reflow를 적용해 한 스텝 생성기를 만듦. reflow가 잡음과 이미지의 대응(결합)을 개선하는 핵심 | 이 논문의 reflow를 대규모 텍스트-이미지로 옮김. `progressive_distillation/`의 02가 같은 계보로 언급 |
| Scaling Rectified Flow Transformers (SD3, Esser 외) | 2403.03206 | 정류 흐름과 시간 표본 분포, MM-DiT를 대규모로 평가 | 이 저장소의 `sd3_rectified_flow/`. 비교: 그쪽 03의 식 (10)–(13)은 같은 정류 흐름 손실의 가중 변형 |
| PeRFlow (Yan 외) | 2405.07510 | 샘플링 과정을 시간 창으로 나눠 창마다 reflow로 곧게 함(조각별 선형) | reflow의 "전체를 한 번에 곧게"를 구간으로 분할 |
| Improving the Training of Rectified Flows (Lee 외) | 2405.20320 | 현실적 조건에서는 reflow 한 번이면 거의 직선 궤적을 얻으므로 여러 번은 불필요하다고 주장하고, U자형 시간 분포와 LPIPS-Huber 전제 거리로 개선해 CIFAR-10 1-NFE의 FID를 이전 2-정류 흐름보다 75% 낮춤 | 본문 §2와 §6이 정확한 v^X에서 1차원·가우시안은 reflow 한 번이 고정점임을 보인 것과 같은 방향. 논문의 3-정류 흐름 실험(표 1(a))은 불필요했다는 뜻 |
| Rectified Diffusion: Straightness Is Not Your Need (Wang 외) | 2410.07303 | 정류의 핵심은 사전학습 확산 모델로 얻은 잡음-표본 쌍으로 재학습하는 것이고 직선성은 필수 목표가 아니라고 주장. 1차 근사 ODE 경로로 일반화하고 DDPM, sub-VP에도 정류를 적용 | 논문의 "VP, sub-VP는 reflow로 직선화되지 않는다" 서술을 수정. 본문 §5: 같은 보간으로 reflow하면 sub-VP의 S가 0.487에서 멈춤. 직선이 아니어도 쌍 결합을 쓰면 된다는 주장과 양립 |
| 연속시간 일관성·평균 흐름 계열 (MeanFlow, α-Flow, Decoupled MeanFlow, CSFM) | 2505.13447 등 | 한 스텝 생성을 흐름 사상의 직접 학습으로 푸는 계열 | 이 저장소의 `meanflow/`, `alphaflow/`, `decoupled_meanflow/`, `csfm_flow_source/`. 이 논문의 한 스텝 오일러 = 평균(§1 of `03`)에서 출발하는 문제의식을 같은 토이 도구(닫힌 식 속도장)로 다룸 |

## 4. 같은 저장소의 다른 분석과의 관계

- **`sd3_rectified_flow/`(SD3, 검증 모드):** SD3의 통합 손실 (10)–(13)은 이 논문의 식 (6)(가중 w_t)의 특수한 경우입니다. 그쪽은 가우시안 혼합 토이와 정확한 속도장을 같은 방식으로 썼고 시간 분포가 주제입니다. 이쪽은 시간 분포(t ~ U[0, 1])를 고정하고 **결합의 성질**(비용 감소, 직선성, reflow)을 봅니다.
- **`meanflow/`, `alphaflow/`, `decoupled_meanflow/`:** 한 스텝 평균 속도를 직접 학습합니다. 이 논문의 정류 흐름이 한 스텝에서 E[X1]을 주는 것(`03` §1)은 그쪽이 "한 스텝이 평균 한 점인 문제를 평균 속도로 푼다"고 서술하는 동기와 같습니다.
- **`edm/`(60번):** 같은 닫힌 식 잡음 제거기 방식과 분위수 격자, 구적법을 썼습니다. EDM은 σ 파라미터화에서 **ρ = 3, ρ = 7 같은 시간 격자**로 국소 오차를 평탄화하는 것이 주제이고, 여기서는 **보간 곡선과 결합**이 주제입니다. 두 분석의 접점: EDM의 σ(t) = t, s(t) = 1(VE 꼴)에서 오일러 한 스텝이 D(x; t)로 정확히 가는 성질은 여기서의 "t = 0에서 한 스텝 = 평균"과 같은 종류의 항등식입니다.
- **`score_sde/`, `ddim/`, `ddpm/`, `progressive_distillation/`:** 이 논문의 비교 대상(VP, sub-VP, VE ODE, DDIM)의 원전과 증류 계보입니다.
- **로봇 쪽 이웃 저장소:** `flow_matching/`(동시기 연구), `pi0/`(흐름 행동 헤드의 원전 인용: π0는 rectified flow를 인용) 등.

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 메모 |
|---|---|---|---|---|---|
| 공식 코드 (논문 v1은 코드 주소를 적지 않음, README가 공식 구현이라고 밝힘) | github.com/gnobitab/RectifiedFlow | 없음(GitHub API가 라이선스를 찾지 못했고 LICENSE 파일도 없음) | 1,666 | 2024-07-20 | 커밋 `5a1fd4d`, `repo/`에 얕게 clone, 정적 읽기만. CIFAR-10, LSUN, CelebA-HQ, AFHQ용 `ImageGeneration/` |
| InstaFlow | github.com/gnobitab/InstaFlow | MIT | 1,406 | 2024-06-07 | 이 분석에서는 읽지 않음 |
| 곡률 최소화 | github.com/sangyun884/fast-ode | 없음 | 91 | 2025-02-14 | 읽지 않음 |
| 개선된 학습 | github.com/sangyun884/rfpp | BSD-3-Clause-Clear | 134 | 2024-10-18 | 읽지 않음 |
| 소개 사이트 | cs.utexas.edu/~lqiang/rectflow | | | | README가 링크. 열어 보지 않음 |

(GitHub 정보는 `gh api`로 2027-01-02에 확인.)
