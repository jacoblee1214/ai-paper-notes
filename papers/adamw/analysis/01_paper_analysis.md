# 01. 논문 분석: Decoupled Weight Decay Regularization (AdamW, arXiv:1711.05101)

분석 판은 arXiv v3(2019-01-04, 19쪽: 본문 9쪽, 참고문헌 2쪽, 부록 8쪽)입니다. v1(2017-11-14)과 v2(2018-02-14)의 제목은 "Fixing Weight Decay Regularization in Adam"이었고 v3에서 지금 제목으로 바뀌었습니다(arXiv API로 확인). v1·v2 본문과 v3의 차이는 읽지 않았습니다. 절·식·그림 번호는 모두 v3 기준입니다. **이 논문에는 결과 표가 없고 실험 결과가 전부 그림(Figure 1–4, SuppFigure 2–6)이라, 표 재계산은 할 수 없습니다.** 식과 명제만 검산합니다(`03`).

## 1. 문제

"Adam은 SGD+모멘텀보다 일반화가 나쁘다"는 통념(Wilson et al. 2017)이 있고, 저자들은 그 한 원인이 라이브러리가 Adam에 **L2 정규화만** 구현한 채 이를 "weight decay"라고 부르는 데 있다고 봅니다(§1). 질문은 세 가지입니다.

1. L2 정규화와 weight decay는 같은가. SGD에서는 학습률로 계수를 바꾸면 같지만(명제 1), 적응형 방법에서는 같지 않다(명제 2).
2. 같지 않다면 감쇠를 경사에서 떼어 내면(decoupling) 일반화가 나아지는가.
3. 떼어 내면 학습률 α와 감쇠 계수 λ의 최적값이 서로 독립이 되는가(§4.2).

## 2. 방법 (식 번호 그대로)

| 단계 | 내용 | 위치 |
|---|---|---|
| 원래 weight decay | θ_{t+1} = (1−λ)θ_t − α∇f_t(θ_t) | 식 (1), Hanson & Pratt 1988 |
| 명제 1 | SGD: weight decay λ = L2 정규화 λ' = λ/α (모멘텀 없음) | §2, 증명 부록 A 식 (5)–(6) |
| SGDW | 알고리즘 1의 9행: θ_t ← θ_{t−1} − m_t − η_t λ θ_{t−1}. 6행의 +λθ(L2)는 쓰지 않음 | 알고리즘 1 |
| 명제 2 | M_t ≠ kI인 O에서는 어떤 L2 계수 λ'로도 weight decay와 같아지지 않음 | §2, 증명 식 (7)–(8) |
| AdamW | 알고리즘 2의 12행: θ_t ← θ_{t−1} − η_t(α m̂_t/(√v̂_t+ε) + λθ_{t−1}). 6행의 +λθ(L2)는 쓰지 않음. **감쇠 항은 η_t·λ이고 α를 곱하지 않는다** | 알고리즘 2 |
| 명제 3 | 고정 전처리 M = diag(s)^{-1}에서 weight decay = 크기 조정된 L2 정규화(‖θ⊙√s‖²) | §2 식 (2), 증명 식 (9)–(13) |
| 베이즈 필터링 해석 | Aitchison(2018)의 이론에서 상태 전이 N((I−A)θ_t, Q)의 A = λI가 곧 decoupled weight decay | §3 식 (3)–(4) |
| 정규화된 weight decay | λ = λ_norm √(b/(BT)), b 배치 크기, B 학습 데이터 수, T 총 에폭(AdamWR이면 현재 restart의 에폭). λ_norm은 "배치 패스가 한 번만 허용될 때의 weight decay" | 부록 B.1 |
| 코사인 일정과 warm restart | η_t = η_min + 0.5(η_max−η_min)(1+cos(πT_cur/T_i)), η_max=1, η_min=0이면 0.5+0.5cos(πT_cur/T_i). T_i를 restart마다 T_mult배 | 부록 B.2 식 (14), (15), 부록 C |

알고리즘 1·2의 색칠(분홍 = L2 판에만 있는 줄, 연두 = decoupled 판에만 있는 줄)은 `pdftotext`로는 사라져 두 줄이 한 알고리즘에 같이 있는 것처럼 보입니다. PDF 렌더링으로 확인했습니다.

## 3. 실험 (그림 번호)

| 실험 | 설정 | 결과 | 위치 |
|---|---|---|---|
| 학습률 일정 | 26 2x64d ResNet(11.6M), CIFAR-10, 100 epoch, 배치 128, α와 λ의 격자 | 고정·계단·코사인 모두 AdamW가 Adam+L2보다 낫고 코사인이 가장 좋음 | 그림 1, §4.1 |
| α와 λ의 분리 | 같은 모델, 100 epoch | SGD(L2)와 Adam(L2)의 좋은 영역은 대각선, SGDW와 AdamW는 축에 정렬 | 그림 2, §4.2 |
| 긴 학습 | 26 2x96d(25.6M), 1800 epoch, α=0.001 고정, Adam 12개 λ와 AdamW 7개 λ_norm | AdamW가 훈련 손실과 테스트 오차 모두 낮고, 같은 훈련 손실에서도 테스트 오차가 낮음. 상대 15% 개선(§4.4) | 그림 3, SuppFigure 4(ImageNet32x32), §4.3 |
| warm restart | SGDWR, AdamWR | 첫 restart에서 AdamW의 최대 10배 빠름 | 그림 4, SuppFigure 5·6, §4.4 |
| 다른 데이터·구조 | 타 연구실의 얼굴 검출, EEG(Deep4Net 73.68% 대 71.37%, ResNet 72.04% 대 61.34%), Radford et al. 2018 등 | 보고된 사례 | §4.5 |
| 정규화 효과 | 같은 λ_norm이 CIFAR-10과 ImageNet32x32에서, SGDW와 AdamW에서 거의 최적 | λ_norm = 0.025, 0.05 | SuppFigure 3, 부록 D |

## 4. 주장과 근거 위치 (P1–P8)

| ID | 주장 | 근거 | 우리가 본 것 |
|---|---|---|---|
| P1 | SGD에서 L2 = weight decay (λ' = λ/α) | 명제 1, 식 (5)–(6) | 모멘텀 없는 SGD에서 정확히 성립. 알고리즘 1(모멘텀)과 실험은 모멘텀 SGD라 그대로는 아님(`03` §2, `04` C1) |
| P2 | 적응형 방법에서는 L2 = weight decay인 계수가 없음 | 명제 2, 식 (7)–(8) | 한 스텝 반례와 최소제곱 잔차로 확인(`03` §3) |
| P3 | 고정 전처리에서는 크기 조정된 L2와 같음 | 명제 3, 식 (2), (9)–(13) | 부록 증명의 형태는 맞고 **본문 식 (2)에 계수 1/α가 하나 더 있음**(`03` §4) |
| P4 | AdamW는 α와 λ를 거의 독립으로 만든다 | 그림 2 | 그림 판독이며 단일 실행, 시드·분산 미보고 |
| P5 | AdamW는 Adam+L2보다 일반화가 좋다(상대 15%) | 그림 3, 4, §4.4 | 수치 표가 없어 재계산 불가. 시드 수가 본문에 없음 |
| P6 | 최적 λ는 총 배치 패스 수에 의존하고 √ 정규화가 이를 줄인다 | 부록 B.1, D, SuppFigure 3 | 식은 확인(`03` §5). 논문 스스로 "few experiments", "not very comprehensive"라고 적음 |
| P7 | Adam도 코사인 일정과 warm restart로 크게 좋아진다 | 그림 1, 4 | 일정 식은 확인(`03` §6) |
| P8 | 베이즈 필터링에서 decoupled weight decay가 자연스럽게 나온다 | §3 | Aitchison 이론의 요약이며 본문에 새 식 없음. 인용된 arXiv 번호가 틀림(§5의 4) |

## 5. 한계와 읽으면서 본 것

1. 논문 자신의 한계(§5): 이미지 분류 결과이며 "더 넓은 과제에서 확인해야 한다". AdaGrad, AMSGrad에도 같을 것이라는 것은 믿음("we believe")으로만 적음.
2. **시드·반복·오차 막대 정보가 본문에 없다**(`grep`으로 seed, repeated, variance, standard deviation 검색, 통계적 유의성은 EEG 사례 한 곳). 15% 상대 개선은 단일 곡선에서 읽은 값이다.
3. 비교 대상의 하이퍼파라미터 탐색이 대칭인지 알 수 없다. Adam+L2는 λ 12개, AdamW는 λ_norm 7개(§4.3), α는 0.001 고정.
4. **참고문헌 오류**: Aitchison(2018)을 "arXiv:1507.02030"으로 적었는데, arXiv API로 이 번호를 조회하면 "Beyond Convexity: Stochastic Quasi-Convex Optimization"(2015-07-08)이 나옵니다. Aitchison의 논문(제목: A unified theory of adaptive stochastic gradient descent as Bayesian filtering)은 arXiv 제목 검색에서 찾지 못했습니다. 그 논문의 올바른 번호는 확인하지 못했습니다.
5. **식 (2)의 1/α**: 본문 식 (2)의 f_sreg 계수는 λ'/(2α)인데 부록 식 (9)는 계수 λ'/2이고 둘 다 λ' = λ/α로 둡니다. 식 (9)–(13)이 맞고 식 (2)는 α가 하나 많습니다(`03` §4).
6. 명제 2는 O의 반복이 θ_{t+1} = θ_t − αM_t∇f_t로 쓰일 때 M_t를 L2 항과 무관한 주어진 행렬로 둔다. 실제 Adam의 M_t는 L2 항이 섞인 기울기에서 계산되므로 명제는 "형태"에 대한 말이고 Adam 자체의 증명은 아니다. 우리는 실제 Adam 알고리즘으로 한 스텝 반례와 기울기 크기별 감쇠 크기를 확인했다(`03` §3).
7. 분리의 의미는 매개변수화에 달려 있다. 논문의 λ는 "스텝당 감쇠율"(η_t·λ)이라 α와 무관하게 정의됐다. torch.optim.AdamW의 weight_decay는 lr을 곱하는 값이라 λ = lr·weight_decay이고, 논문이 보인 "최적 λ는 α와 독립"을 PyTorch 값으로 옮기면 최적 weight_decay ∝ 1/lr이 되어 결합이 다시 생긴다(`03` §1.3).
8. 공식 코드는 Lua Torch(fb.resnet.torch 기반)이며 PyTorch 구현은 별개다(`04`).
