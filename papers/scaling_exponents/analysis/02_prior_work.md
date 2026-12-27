# 02. 계보와 관련 분석

## 1. 계보

| 줄기 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 무한 폭 극한 | NTK(Jacot 외 2018), 평균장(Mei 외 2018, Bordelon & Pehlevan 2022), Sohl-Dickstein 외 2020 | 표 1의 NTK·MFP의 출처. 이 논문은 이름을 초기화·곱으로 쓰고 학습률은 별도 처방으로 둡니다(§2.1) |
| abc 매개변수화 | Tensor Programs IV(Yang & Hu 2021), Tensor Programs V(Yang 외 2022, `../mup/`) | SGD의 (a, b, c)와 안정성·비자명성 제약. 이 논문이 α, ω, u로 일반화 |
| Adam의 abc | Yang & Littwin 2023 (Tensor Programs IVb) | Adam 제약과 ε를 매개변수화의 일부로 본 첫 연구. 이 논문의 층별 ε(§4.3)가 그 처방 |
| 폭 이외의 축 | 깊이: Yang 외 2023b(TP VI), Bordelon 외 2023, Chizat & Netrapalli 2023. 스펙트럴 노름: Yang 외 2023a(arXiv:2310.17813) | 이 논문은 폭만 다룸(§6). 정렬을 스펙트럴 조건으로 바꿔 쓰는 대안은 후속 |
| 실증 | μTransfer(Yang 외 2022, ≤6.7B), Cerebras-GPT(Dey 외 2023, ≤2.7B), Lingle 2024(arXiv:2404.05728, ≤10B) | μP가 전역 학습률 STP를 이긴다는 선행 비교. 이 논문은 비교 조건(층별 학습률, 상수 조정)이 μP 쪽에만 유리했다고 지적(§4.2.1) |
| ε 문제 | Wortsman 외 2023(arXiv:2309.14322, `../small_scale_proxies/`) | 1.2B에서 기울기가 1e-8에 접근, ε 1e-8→1e-15가 4.6B 손실을 개선. 이 논문이 폭 지수로 일반화 |
| 옵티마이저 | Adam(`../adam/`), Adafactor(Shazeer & Stern 2018) | 세 폭 레짐(SGD, Adam, Adafactor)의 대표 |

## 2. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 안정성·비자명성·특징 학습 정의 | Yang & Hu 2021 (정의 B.2, B.3 인용) |
| 동치류 (a,b)→(a+θ, b−θ) | Yang & Hu 2021(SGD), Yang & Littwin 2023(Adam). Adafactor의 c 불변은 이 논문이 제안 |
| 정렬 변수 α, ω, u, 정렬 비율 | 이 논문(새로움). 선행 가정 α = 1, ω_{L+1} = 1이 특수 경우 |
| 층별 학습률 상수 γ 조정 | μTransfer의 상수 조정과 같은 발상. 이 논문은 모든 매개변수화에 800회 베이지안 최적화(Golovin 외 2017, Vizier) |
| Adam-atan2 | 이 논문. 작은 각 근사, 크기 불변성. Kevin Yin의 a·atan2(x, λy) 제안(감사 절) |
| NanoDO 모델 | Liu 외 2024 |

## 3. 가까운 대안

- **μP를 가중치 감쇠로 대체:** Kosson 외 arXiv:2510.19093(진행 순서 207, `../wd_lr_transfer/`). 정렬 가정이 학습 초기에만 성립한다는 반대 방향의 실증이라 이 논문의 "정렬은 중간값"과 맞물립니다. 이 논문은 가중치 감쇠 없이 50k 스텝(부록 G만 1e-4).
- **스펙트럴 관점:** Yang 외 2310.17813. 노름을 스펙트럴로 바꿔 같은 규칙을 얻습니다.
- **Muon·Shampoo 계열:** 갱신이 행렬 직교화/전처리라 표 1의 세 레짐(SGD, Adam, Adafactor)에 들어가지 않습니다. `../muon_scalable/`, `../soap/`가 다른 갱신 규칙을 다룹니다.

## 4. 이 저장소 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../mup/` (구현 모드) | μP 표 3·8·9를 abc로 구현하고 임의 θ 족이 같은 함수를 준다고 검산(4.4e-16). **이 논문의 동치류가 같은 구조**라 표 1의 θ 이동 검산(`03` §1)과 직결됩니다. `mup/`는 공식 `MuAdam`이 ε 스케일링을 안 한다고 정적으로 확인했고, 이 논문의 ε 처방과 같은 쟁점입니다 |
| `../adam/` | Adam의 편향 보정·갱신 크기 상한. 이 논문 atan2의 대조 대상(첫 스텝 ±1 대 π/4) |
| `../small_scale_proxies/` | ε·logit 발산 연구. 이 논문 §4.3의 직접 선행 |
| `../fantastic_optimizers/`, `../muon_scalable/`, `../soap/`, `../schedule_free/`, `../wsd_scaling/` | 같은 조정 공정성 쟁점(학습률 일정, 격자 해상도, 시드). 이 논문은 시드를 전혀 반복하지 않음(`03` §3) |
| `../chinchilla/`, `../kaplan_scaling/` | 부록 I의 컴퓨트 최적 논의 근거. 본문 실험은 그 영역이 아닙니다(`03` §7) |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2407.05872 | CC BY 4.0 (abs 페이지, 2026-12-27 확인) | v2, 63쪽 |
| 공식 코드 | 없음 | | 논문에 저장소 없음, `gh search repos`에도 저자 저장소 없음 |
| Adam-atan2 (제3자) | github.com/lucidrains/adam-atan2-pytorch | MIT | 별 145, 마지막 push 2026-09-03(2026-12-27 확인), 커밋 `60ba571`. 정적으로만 읽음. 기본값 a = 1.27, b = 1(논문 실험 a = b = 1과 다름), β = (0.9, 0.99)(논문 (0.9, 0.98)과 다름) |
| Adam-atan2 (제3자) | github.com/imoneoi/adam-atan2 | Apache-2.0 | 융합 구현, 별 5, 읽지 않음 |
| 논문 PMLR 쪽 | proceedings.mlr.press/v235/everett24a.html | | 쪽 12666-12700 |
