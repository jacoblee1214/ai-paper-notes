# 02. 계보와 관련 분석 (AdamW, arXiv:1711.05101)

## 1. 구성 요소별 출처

| 요소 | 출처 (논문이 인용한 것) | AdamW 논문이 바꾼 것 |
|---|---|---|
| weight decay θ ← (1−λ)θ − α∇f | Hanson & Pratt 1988 (식 1) | 원래 형태를 되살려 Adam의 갱신에서 분리 |
| Adam | Kingma & Ba 2014 (arXiv:1412.6980) | 알고리즘 2의 6행(L2)을 지우고 12행에 η_t·λ·θ를 둠 |
| SGD + 모멘텀, 학습률 일정 | 모멘텀 SGD, SGDR(Loshchilov & Hutter, arXiv:1608.03983) | 코사인 일정과 warm restart를 Adam에 옮김(AdamWR, 부록 B.2) |
| 총 학습량에 따른 감쇠 보정 | Li et al. 2017(배치가 작을수록 weight decay 효과가 두드러짐) | λ = λ_norm √(b/(BT)) 정규화(부록 B.1). 저자들도 "하나의 선택일 뿐"이라고 함 |
| 베이즈 필터링 해석 | Aitchison 2018 | A = λI가 decoupled weight decay라는 요약(§3). 새 이론은 아님 |
| 실험 틀 | Gastaldi 2017 Shake-Shake 코드(fb.resnet.torch 기반), ImageNet32x32(Chrabaszcz et al. 2017) | 같은 코드에서 옵티마이저만 교체 |
| 동시기 비교 | Zhang et al. 2018(arXiv:1810.12281): SGD, Adam, K-FAC에서 L2 대 weight decay | 논문 §4.5가 "결합 방식보다 분리가 일관되게 낫다"고 소개 |

AdamW 논문의 기여는 새 알고리즘 구성 요소가 아니라 **(a) 두 정규화의 동치 조건을 명제로 정리하고, (b) 이를 Adam 계열에서 분리하는 한 줄 수정과 정규화 규칙, 일정을 묶어 제시한 것**입니다. weight decay 자체가 원래 형태였다는 점은 저자들이 인정합니다(§2: "recover the original formulation").

## 2. 이후 계보 (이 폴더가 확인한 것 표시)

| 논문 | 번호 / 학회 | 무엇을 했나 (읽은 범위) | 이 폴더 확인 |
|---|---|---|---|
| Three Mechanisms of Weight Decay Regularization (Zhang et al.) | arXiv:1810.12281, ICLR 2019 포스터(OpenReview의 dblp 기록) | 학습률 유효값 증가, 입출력 야코비안 노름 정규화, K-FAC의 damping 감소 세 메커니즘을 제시, L2 대비 literal weight decay가 낫다는 보고(초록) | 초록만 |
| Understanding Decoupled and Early Weight Decay (Bjorck et al.) | arXiv:2012.13841, AAAI 2021(Crossref) | 초기에만 weight decay를 걸어도 가중치 노름이 작게 유지되어 유효 갱신이 커지는 정규화 효과를 보고, 일반화 지표가 이를 놓친다는 주장(초록) | 초록만 |
| Rotational Equilibrium (Kosson et al.) | arXiv:2305.17212 | weight decay가 뉴런의 가중치 크기와 각도 갱신을 정상 상태로 모으고 이 균형 회전이 AdamW가 Adam+L2보다 나은 이유를 설명한다고 주장(초록) | 초록만 |
| Why Do We Need Weight Decay in Modern Deep Learning? (D'Angelo et al.) | arXiv:2310.04415 | 비전은 손실 안정화(암묵적 정규화의 강화), 거의 한 에폭인 LLM은 편향-분산 균형으로 훈련 손실과 안정성을 개선한다는 서술(초록) | 초록만 |
| How to set AdamW's weight decay as you scale model and dataset size (Wang & Aitchison) | arXiv:2405.13698 | AdamW 가중치를 갱신의 지수이동평균(EMA)으로 해석하고, 최적 EMA 시간 척도(에폭 단위)가 크기에 따라 거의 일정하다는 주장. 데이터가 커지면 weight decay를 줄이고 모델이 커지면(μP 학습률에서) 늘리라는 규칙(초록) | 초록 + EMA 항등식 직접 검산(`03` §5) |
| Weight Decay may matter more than μP for Learning Rate Transfer in Practice | arXiv:2510.19093, ICLR 2026 포스터 | μP 가정은 학습 초반에만 성립하고 이후 폭에 걸친 갱신 안정성은 weight decay가 만든다. μP의 학습률 스케일은 일종의 암묵적 warmup이라는 해석. μP가 좋은 전이를 위해 독립(independent) weight decay를 요구하는 이유를 설명할 수 있다고 함(초록) | 초록. 본문은 [`wd_lr_transfer/`](../../wd_lr_transfer/)에서 읽음(`04` C3·C4, 조건부 확인) |
| Why Gradients Rapidly Increase Near the End of Training (Defazio) | arXiv:2506.02285 | 학습 말기 기울기 노름 증가가 weight decay, 정규화 층, 학습률 일정의 상호작용 때문이라는 짧은 노트와 보정(초록) | 초록만 |
| Cautious Weight Decay | arXiv:2510.12402, ICLR 2026(OpenReview venueid) | 갱신과 부호가 같은 좌표에만 감쇠를 거는 한 줄 수정. AdamW, Lion, Muon에 적용, 수백만–수십억 파라미터 규모에서 최종 손실과 정확도 개선(초록) | 초록만 |
| Adam-family Methods with Decoupled Weight Decay in Deep Learning | OpenReview, TMLR 채택 | 비매끄러운 비볼록 문제에서 decoupled weight decay를 가진 Adam 계열 틀의 수렴 보장, AdamD 제안(초록) | 초록만 |
| Correction of Decoupled Weight Decay | OpenReview, ICLR 2026 투고(Rejected) | decoupled weight decay를 lr에 비례로 두는 관행을 문제 삼아 γ²에 비례로 두면 가중치 노름이 안정된다고 주장(초록). 채택 논문이 아니므로 인용에 쓰지 않음 | 초록만 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [`muon_scalable/`](../../muon_scalable/) (79번) | Muon에 AdamW식 분리 weight decay(W ← W − η(O + λW))를 넣은 것이 기법 1. 각주 2는 동시기 구현의 토론을 인용하며 새 기법이라기보다 AdamW 방식을 옮긴 것. 그쪽 `03` §4가 평형 가중치 RMS = u√(η/(λ(2−ηλ)))를 쓰고, 이 폴더 `03` §5의 EMA 시간 상수 1/(ηλ)와 같은 양을 다른 말로 한 것 |
| [`small_scale_proxies/`](../../small_scale_proxies/) (81번) | 분리(independent) weight decay 1e-4와 결합 0.1이 η = 1e-3에서만 같다는 관찰(그쪽 `03` §6)이 이 폴더 `03` §5의 스텝당 감쇠 표와 같은 계산. 그쪽 D7은 optax의 wd = λ/η_peak으로 분리 감쇠를 흉내 낸 식 |
| [`fantastic_optimizers/`](../../fantastic_optimizers/) (80번) | AdamW를 기준선으로 두고 weight decay를 포함한 하이퍼파라미터를 모두 조정(최적 AdamW WD ≈ 0.1, 그쪽 `03`). "AdamW 기준선이 약하다"는 반론에서 이 논문의 λ 매개변수화(lr 곱 여부)가 변수가 됨 |
| `adam/` (82번) | Adam의 갱신 규칙과 편향 보정. 같은 시기에 진행 중이며 이 폴더는 그 식을 다시 유도하지 않고 알고리즘 2를 그대로 구현 |

## 4. 자료 표 (확인 2026-12-03)

| 자료 | 링크 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| loshchil/AdamW-and-SGDW | https://github.com/loshchil/AdamW-and-SGDW | BSD-3-Clause | 308 | 2019-01-09 | Lua Torch(fb.resnet.torch/Shake-Shake 기반). `repo/`에 얕게 clone(HEAD `0ae5185b3c655e45cc249adaca4457cd881874cc`, 288 KB), 정적으로만 읽음 |
| PyTorch 구현 | https://github.com/pytorch/pytorch/pull/4429 | — | — | — | 논문 감사의 글이 가리킴. 열어 읽지 않음. 동작은 `torch.optim.AdamW`를 우리 구현과 수치로 대조(`03` §1.2) |
| 논문 (arXiv v3) | https://arxiv.org/abs/1711.05101 | arXiv 비독점 배포 라이선스(`licenses/nonexclusive-distrib/1.0/`) | — | 2019-01-04 | ICLR 2019 포스터(OpenReview dblp 기록) |
