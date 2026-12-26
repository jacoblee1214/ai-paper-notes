# 02. 계보와 이후 연구: Stochastic Interpolants가 무엇을 가져오고 후속이 무엇을 바꿨나

증거 수준: 논문 자신의 관련 연구 절(§1.3)과 본문에서 읽은 것은 "논문"으로, 후속 논문은 arXiv API(2026-12-26)로 번호·제목·초록·코멘트만 확인한 것은 "초록"으로 적습니다. 후속 논문 본문은 읽지 않았고 목록에 없는 후속이 있을 수 있습니다("찾지 못함"은 "없음"이 아닙니다). 웹 검색은 쓰지 않았습니다.

## 1. 구성 요소별 출처 (논문 기준)

| 요소 | 출처 | 이 논문이 바꾼 것 |
|---|---|---|
| 연속 시간 변환(ODE)과 학습 | Chen 2018, Grathwohl 2019 (연속 정규화 흐름; 최대우도 학습에 ODE를 풀어야 해 확장이 어려움) | 시뮬레이션 없는 이차 회귀로 드리프트를 학습(식 2.13) |
| 점수 기반 확산, 확률 흐름 | Song 외 2021b (SDE), 2021a (우도 제어와 확률 흐름), Ho 2020, Maoutsa 2020 | 한쪽 끝이 N(0,I)일 필요 없음, 유한 시간 [0,1], ϵ(t)를 학습 뒤에 정함 (§1.1, 5.1) |
| 확률 다리 | Peluchetti 2022, Liu 외 2022·2023a, Somnath 2023 | 브라운 다리의 도브 h-변환 없이 **보간 + 잠재변수**로 같은 법칙을 직접 표집(§3.1) |
| 직선 경로 | Liu 2023b rectified flow, Liu 2022 | 정류를 편향 없는 형태로 재해석(5.3절). 정류는 끝 사상을 안 바꾼다(정리 47) |
| 조건부 확률 경로 | Lipman 2023 flow matching, Tong 2023 | Lipman은 가우스 잡음 합성곱을 쓰되 편향이 있다고 평가(§1.3). 여기서는 γ z와 ϵ가 편향 없는 방식으로 잡음을 도입 |
| 원형 | Albergo & Vanden-Eijnden 2023 (`arXiv:2209.15571`, ICLR 2023) | **잠재변수 γ(t)z, 결합 ν, ϵ(t)가 있는 SDE, 우도 제어, 한쪽·거울 보간, 슈뢰딩거 다리** |
| 슈뢰딩거 다리 | Léonard 2014, Benamou–Brenier 2000, De Bortoli 2021, Bunne 2022 (가우스 닫힌 식) | 보간 위의 max-min으로 수송 비용 최적화(정리 41), 수치 검증은 후속으로 미룸 |
| 우도 제어 | Song 2021a, Lu 2022(확률 흐름은 점수 학습만으로 우도가 안 눌림), Chen 외 2022a·2023, Lee 외 2022·2023 | PDE 기법(KL의 시간 미분)으로 ODE와 SDE를 한 틀에서 비교(보조정리 21–22) |
| 확률 국소화 | Eldan 2013, El Alaoui–Montanari 2022, Montanari 2023 | SBDM의 역방향 SDE와 같은 것으로 연결(5.1절). 자세한 대응은 본문에 없음 |

## 2. 이후 연구가 바꾼 것 (읽은 범위: arXiv 초록, 2026-12-26 arXiv API)

| 방향 | 논문(arXiv) | 초록에 적힌 것 | 이 논문의 주장과의 관계 |
|---|---|---|---|
| 실제 확장 가능성 | **SiT** (Ma 외, 2401.08740, ECCV 2024) | DiT 구조 그대로 보간 틀로 연속 시간·목적·보간 경로·ODE/SDE 표집을 모듈로 비교, DiT를 모든 크기에서 앞서고, 학습과 따로 조절하는 확산 계수를 탐색해 ImageNet 256×256 FID-50K 2.06, 512×512 2.62 | 이 논문이 이미지에서 정량 지표를 미룬 부분(§7.3)을 채움. ϵ를 사후에 고르는 설계(C8)의 대규모 실험 |
| 같은 틀의 다양한 쓰임 | **SD3** (Esser 외, 2403.03206) | rectified flow 변환기 대규모. 이 저장소 `../sd3_rectified_flow/` 참조 | `α=1−t, β=t` 한쪽 선형 보간의 산업 규모 사례(C1) |
| 결합을 데이터에 맞춤 | Albergo 외 2310.03725 (ICML 2024) | 데이터 의존 결합 ν로 보간 | 이 논문이 열어둔 ν를 구체화(정의 1의 3번) |
| 정칙성·이론 | **Gaussian Interpolation Flows** (Gao 외, 2311.11475) | 가우스 잡음 제거로 만든 흐름의 속도장 립시츠 정칙성, 흐름 존재·유일성, 흐름 사상의 립시츠 | 이 논문의 γ z 매끄러움 주장(정리 6, 비고 11)을 엄밀히 하는 방향(C4) |
| 결정적 표집 오차 | **Error Bounds for Flow Matching** (Benton 외, 2305.16860) | 완전 결정적 표집, L² 오차 + 정칙성 조건 하의 flow matching 오차 한계 | 정리 23이 "결정적 모델은 b만으로 KL이 안 눌린다"고 한 것을 추가 정칙성 가정 아래서 제어하는 방향(C6) |
| 확률 흐름 ODE의 수렴 | **The probability flow ODE is provably fast** (Chen 외, 2305.11798) | 보정 단계를 더한 PF-ODE의 첫 다항시간 수렴 보장, DDPM보다 나은 차원 의존 √d | ODE가 SDE보다 "더 까다롭다"는 비고 24를 보정 단계가 있으면 뒤집을 수 있음(C6) |
| 점수 학습만으로 | Sampling is as easy as learning the score (Chen 외, 2209.11215) | 최소 가정에서 점수 학습으로 표집 보장 | 이 논문이 §1.3에서 같은 계열(Chen 2022a)로 인용 |
| 한 단계 생성 | **Flow map matching with stochastic interpolants** (Boffi 외, 2406.07507) | 보간 위에서 두 시각 흐름 사상을 직접 학습하는 틀, 증류와 직접 학습 목적, 일관성 모델을 통일 | 5.3절 비고 50(일관성 모델 해석)의 정식화. 같은 저자 |
| 자기증류 | **How to build a consistency model** (Boffi 외, 2505.18825, NeurIPS 2025) | 속도장과 흐름 사상 변화율의 관계로 증류를 직접 학습 알고리즘으로 바꿈 | 같은 저자의 후속. 이 저장소 `../meanflow/`, `../alphaflow/`, `../decoupled_meanflow/`와 같은 흐름 |
| 더 일반적인 틀 | **Generator Matching** (Holderrieth 외, 2410.20587) | 임의의 마르코프 과정(연속·이산·점프)으로 일반화 | 이 논문은 확산·ODE에 한정 |
| 해설서 | **Flow Matching Guide and Code** (Lipman 외, 2412.06264) | flow matching 입문과 코드 | 용어·표기가 이 논문과 다름: `α̇η0+β̇η1` 꼴 속도의 "조건부 flow matching" 서술 |
| 설계 공간 | **EDM** (Karras 외, 2206.00364) | 확산 모델의 설계 공간 정리 | 이 논문이 Heun SDE 적분기를 빌려 씀(§6.2, §7) |
| 미니배치 OT 결합 | Tong 외 2302.00482 (TMLR) | 미니배치 OT로 흐름 직선화 | 이 저장소 `../semidiscrete_fm/`가 이를 계승한 최신 변형 |

## 3. 이 저장소의 관련 분석 (README 인용 카드만 읽음, 폴더가 있음을 `ls`로 확인)

- [`../ddpm/`](../../ddpm/) (arXiv:2006.11239): VP 이산 시간 확산. 이 논문 5.1절의 한쪽 VP 보간과 η_z(ε-예측)가 같은 대상(`03` §5).
- [`../ddim/`](../../ddim/) (arXiv:2010.02502): 결정적 DDIM 갱신이 식 (5.14)의 형태와 같음(`03` §5.3).
- [`../score_sde/`](../../score_sde/) (arXiv:2011.13456): 연속 시간 SDE와 확률 흐름 ODE. 그쪽 §7(`03` §7)이 "PF-ODE 속도 = flow matching의 주변 속도"를 이미 닫힌 식으로 확인했고 이 논문 정리 6·10과 같은 구조입니다.
- [`../sd3_rectified_flow/`](../../sd3_rectified_flow/) (arXiv:2403.03206): 직선 보간의 대규모 실증.
- [`../meanflow/`](../../meanflow/) (arXiv:2505.13447), [`../alphaflow/`](../../alphaflow/) (2510.20771), [`../decoupled_meanflow/`](../../decoupled_meanflow/) (2510.24474): 이 논문의 5.3절 비고 50이 예고한 "일관성·흐름 사상" 계열.
- [`../semidiscrete_fm/`](../../semidiscrete_fm/) (2509.25519), [`../csfm_flow_source/`](../../csfm_flow_source/) (2602.05951): 결합 ν와 근원 분포(ρ0)를 학습하는 방향. 이 논문 정의 1의 ν와 3.2절의 ρ0 선택을 확장.
- [`../classifier_free_guidance/`](../../classifier_free_guidance/) (arXiv:2207.12598): 이 논문은 조건부 생성을 다루지 않음(결합 ν에 조건을 넣는 것은 후속).
- 같은 저장소 안에 이 논문(arXiv:2303.08797)을 이미 다룬 폴더는 없습니다(`grep`으로 확인).

## 4. 자료 표

| 자료 | 주소 | 확인 |
|---|---|---|
| arXiv | https://arxiv.org/abs/2303.08797 (v4 = JMLR 판) | 2026-12-26 |
| JMLR | https://jmlr.org/papers/v26/23-1605.html (26(209):1−80, 2025) | 2026-12-26 |
| 저자 코드 | https://github.com/malbergo/stochastic-interpolants (논문·arXiv·JMLR 페이지에는 주소 없음. README가 이 논문과 arXiv:2209.15571의 구현이라고 밝힘, LICENSE 없음, 커밋 `c9bc956`) | 2026-12-26 `gh api`, 정적으로만 읽음(`04` D1–D6) |
| 후속 구현 | SiT의 코드(`willisma/SiT`)는 SiT 논문 코멘트에 적힘 | 실행·열람하지 않음 |
