# 01. 논문 분석: REPA, Representation Alignment for Generation (arXiv:2410.06940)

Yu, Kwak, Jang, Jeong, Huang, Shin, Xie (KAIST, 고려대, Scaled Foundations, NYU), ICLR 2025 구두. 분석 판은 arXiv v4(2025-06-18, 43쪽)이고 쪽·절·식·표 번호는 v4 기준입니다. v1–v3의 제목은 모두 같습니다(abs 페이지 제목 확인, 2026-12-26). 판 사이 수치 차이는 이전 판 본문을 내려받아 대조하지 않았습니다.

## 1. 문제

latent diffusion/flow 변환기(DiT, SiT)는 학습이 느립니다(SiT-XL/2가 7M 반복, 약 1400 에폭). 저자들은 병목이 "좋은 내부 표현 $\mathbf h$를 확산 목적만으로 배우는 것"이라고 가정합니다(§1, §3.1). 근거로 세 관찰을 듭니다(§3.2).

1. 사전학습 SiT-XL/2(7M)의 선형 탐침 정확도는 약 52%(층 20)로 DINOv2-g(약 83%)보다 한참 낮습니다(그림 2a).
2. CKNNA(Huh 외 2024) 정렬은 MAE보다 높지만 MoCov3·DINO보다 낮습니다(그림 2b).
3. 정렬은 모델이 크고 오래 학습할수록 늘지만 느립니다(그림 2c).

## 2. 방법

- 배경은 stochastic interpolant $x_t=\alpha_t x_*+\sigma_t\epsilon$(식 1), 속도 $v=\dot\alpha_t E[x_*|x_t]+\dot\sigma_t E[\epsilon|x_t]$(식 3), 속도 손실(식 4), 점수–속도 관계(식 7). 실험은 $\alpha_t=1-t,\ \sigma_t=t$(§2).
- **REPA 손실(식 8):** $\mathcal L_{\rm REPA}=-\mathbb E\big[\frac1N\sum_n \mathrm{sim}(y_*^{[n]},h_\phi(h_t)^{[n]})\big]$. $y_*=f(x_*)\in\mathbb R^{N\times D}$는 **깨끗한 이미지**를 사전학습 인코더 $f$에 넣은 패치 특징, $h_t=f_\theta(z_t)$는 **잡음 입력**에 대한 변환기의 앞쪽 층 출력, $h_\phi$는 3층 MLP.
- **전체 목적(식 9):** $\mathcal L=\mathcal L_{\rm velocity}+\lambda\mathcal L_{\rm REPA}$, $\lambda=0.5$(표 5, 표 7).
- 기본값: 정렬 층 8(SiT-B는 4), 유사도 cos(표 2 이후 "cos. sim."), 인코더 DINOv2-B, 배치 256, AdamW 1e-4(표 7), 샘플러 Euler-Maruyama 250 NFE(§4.1).
- 정렬은 학습 때만 쓰고 추론에는 인코더도 MLP도 없습니다(부록 B).

## 3. 실험

| 위치 | 내용 | 결과 |
|---|---|---|
| 표 2 | SiT-L/2 400K, cfg 없음, 표적 인코더·정렬 층·목적 절제 | 기준선 FID 18.8 → 9.7–12.5. 인코더가 강할수록 FID↓(MAE-L 12.5, DINOv2-B 9.7). 층 6–8이 최선 |
| 표 3 | DiT·SiT 대 +REPA, cfg 없음 | SiT-XL/2 400K 17.2 → 7.9. 7M 기준선 8.3은 REPA 400K 7.9가 이미 넘음(**17.5배**). DiT-XL/2 7M 9.6 = REPA 850K 9.6 |
| 표 4 | ImageNet 256 시스템 비교, cfg | SiT-XL/2 +REPA 800 에폭 w=1.35 FID 1.80, 가이던스 구간 추가 시 **1.42** |
| 표 5 | λ 절제 (SiT-XL/2 400K) | 0.25: 8.6, 0.5: 7.9, 0.75·1.0: 7.8 |
| 표 8–10 | 부록 상세 지표, w·구간 탐색 | 표 8 크기별 반복 곡선, 표 10 구간 탐색 7개 설정 |
| 표 11 | ImageNet 512 | SiT-XL/2 +REPA 80 에폭 cfg 1.35에서 FID 2.44가 기준선 600 에폭 2.62보다 낮음 |
| 표 12 | MS-COCO 텍스트→이미지(MMDiT 150K) | FID 5.30 → 4.14(SDE), 6.05 → 4.73(ODE) |
| 그림 3, 7, 8 | REPA 후 선형 탐침·CKNNA | 층 8에서 CKNNA 약 0.53(MoCov3-L 약 0.25 초과) |

## 4. 주장과 근거 위치

| # | 주장 | 위치 |
|---|---|---|
| A1 | REPA는 SiT-XL/2 학습을 17.5배 이상 빠르게 한다(7M 대 400K) | 초록, 그림 1, 표 3 |
| A2 | 최종 FID 1.80(cfg 1.35), 가이던스 구간 포함 1.42 | 표 4, 표 9, 표 10 |
| A3 | 더 강한 표적 인코더(선형 탐침 정확도↑)일수록 생성이 좋다 | 표 2, 그림 5a |
| A4 | 정렬은 앞쪽 8층만으로 충분하고 오히려 더 낫다 | 표 2 깊이 절제, §4.2 |
| A5 | 모델이 클수록 REPA 이득이 커진다 | 그림 5b, 표 8 |
| A6 | REPA는 선형 탐침 정확도와 CKNNA를 모두 올린다(의미 격차 축소) | 그림 3, 7 |
| A7 | 이득은 ImageNet 누수 때문이 아니다 | 부록 C.3 표 6(CLIP·SigLIP는 ImageNet 미포함) |
| A8 | λ에 둔감하다 | 표 5 |
| A9 | 512 해상도, 텍스트→이미지에서도 이득 | 부록 J, K |

## 5. 한계 (논문이 쓴 것과 이 분석이 본 것)

- 논문이 쓴 것(부록 M): 정렬 깊이 이유의 이론 부재, 비이미지 자료·픽셀 확산 미검증, 시간에 따라 변하는 가중치 미탐색.
- 이 분석이 본 것(상세는 03·04): 17.5배는 **기준선이 평탄해진 끝점(7M)** 대 REPA 400K의 비율이고, 같은 방식으로 다른 목표 FID를 잡으면 2.0–3.4배(03 §1). cfg를 쓰면 7배(표 4 에폭). 교사(DINOv2) 순전파 비용이 반복 수 비교에서 빠져 있음(03 §2). 기준선은 SiT 논문 표 1을 옮긴 값이며 REPA 파이프라인(증강 없음, fp16, 기울기 클리핑)으로 다시 돌린 통제 실험이 없음. 모든 표가 단일 실행이고 FID 표본 오차·시드가 없음. 표 3과 표 8의 SiT-L/2 400K 값(9.7 대 10.0), 표 4와 표 10의 재현율(0.65 대 0.64) 불일치. 표 10에서 1.42를 고른 7개 설정 탐색의 선택 편향.

## 6. 판본·학회·라이선스

- arXiv v1(2024-10-09) … v4(2025-06-18). 분석 판 v4는 쪽 머리말이 "Published as a conference paper at ICLR 2025"입니다.
- 학회: ICLR 2025 구두. iclr.cc 공식 목록 JSON(`iclr-2025-orals-posters.json`)에서 제목 일치, `Accept (Oral)`, 구두 주소 iclr.cc/virtual/2025/oral/31896(포스터 쪽 30467도 같은 논문), 저자 7명 일치(2026-12-26 확인).
- 라이선스: arXiv abs 페이지 CC BY 4.0. PDF 텍스트에 ©·Copyright·All rights 없음(소속에 Scaled Foundations 회사가 있으나 저작권 고지 없음).
