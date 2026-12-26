---
title: "잡음과 자료를 최적으로 짝지으면 flow matching이 얼마나 좋아질까: Semidiscrete Couplings를 식과 표로 다시 검증했습니다"
date: 2026-12-26
venue: "ICLR 2026 포스터"
venue_note: "ICLR 2026 공식 목록(iclr.cc, 2026-12-26 확인)에서 제목과 저자가 일치하고 Accept (Poster)입니다. 주소는 iclr.cc/virtual/2026/poster/10011571입니다."
tags: [flow matching, optimal transport, semidiscrete OT, 적은 스텝 생성, FID, 검증 모드]
paper: "Flow Matching with Semidiscrete Couplings (arXiv:2509.25519)"
code: "https://github.com/ott-jax/ott"
summary: "자료 집합이 유한하다는 점을 이용해 잡음–자료 쌍을 semidiscrete OT로 만드는 SD-FM을 식 검산과 표 재계산으로 검증했습니다. 명제 3의 인쇄식은 분모가 틀렸고(증명 식은 맞음), ε=0이면 어떤 포텐셜에서도 경로가 교차하지 않아 이상적 곡률은 포텐셜과 무관하게 0이며, 개선은 NFE가 늘면 줄어 ImageNet-64에서 NFE 절감 배수는 1.0–1.7배, 12시간짜리 포텐셜 학습까지 합치면 ImageNet-32 총 시간이 약 2배라는 추정이 나왔고 FID 표본 수·시드·구간이 없습니다."
---

# 잡음과 자료를 최적으로 짝지으면 flow matching이 얼마나 좋아질까

*Flow Matching with Semidiscrete Couplings*(Mousavi-Hosseini, Zhang, Klein, Cuturi, Apple)는 flow matching(FM)의 잡음–자료 쌍을 미니배치 OT 대신 **semidiscrete OT**로 만듭니다. 자료는 $N$개의 유한 집합이므로 크기 $N$의 포텐셜 벡터 $g$를 SGD로 한 번 구해 두고, 학습 중에는 새로 뽑은 잡음마다 $\arg\max_j g_j+x_0^\top y_j$로 짝을 짓습니다. 이 글은 식을 검산하고 표를 다시 계산해 주장이 어디까지 지지되는지 따져 본 기록입니다. 공식 구현(OTT-JAX)은 정적으로만 읽었고 **학습, 모델 추론, 코드 실행, 다운로드는 하지 않았습니다.**

![I-FM, OT-FM, SD-FM](images/paper_fig1.png)

## 명제 3의 분모가 틀렸습니다

명제 3은 $\nabla\log\rho_t=\frac{tv_t-x+(1-t)\delta_\varepsilon}{(1-t)^2}$라고 쓰지만 같은 논문의 식 4.1과 부록 증명은 $\frac{tv_t-x+\delta_\varepsilon}{1-t}$를 줍니다. 1차원 3점(464점)과 2차원 3점(49점)에서 닫힌 식 밀도로 점수를 수치 미분하면 증명 식과의 잔차는 9e-9 이하이고 인쇄된 식은 0.2–270 틀립니다. 실험에 쓴 $\varepsilon=0$ 가중은 증명 쪽 식과 맞아서 오탈자입니다. 보조정리 7($\nabla F=b-m$), 식 3.5의 불편성, 보조정리 8·10도 유한 상태 잡음에서 정확히 열거해 모두 맞았습니다.

$\delta_\varepsilon$는 지지 안쪽에서는 지수적으로 줄지만 1차원 토이에서 $\rho_t$ 가중 평균은 약 0.8에서 줄지 않습니다. 큰 $|\delta|$가 차지하는 질량은 $\varepsilon$에 비례해 줄지만 높이가 $3/\varepsilon$로 커지기 때문입니다(셀 경계의 얇은 층).

![δ의 거동](images/own_delta.png)

## 곡률 개선은 "더 곧은 경로" 때문일까

$\varepsilon=0$이면 짝짓기 $T_1(x)=\arg\max_j g_j+x^\top y_j$는 볼록 함수 $\max_j(g_j+x^\top y_j)$의 기울기입니다. 그러면 $T_t=(1-t)x+tT_1(x)$는 강볼록 함수의 기울기라 일대일이고, 정확한 속도장의 경로는 조건부 직선과 같아서 **이상적 곡률은 $g$와 무관하게 0**입니다. $g$의 품질이 바꾸는 것은 학습이 끝난 뒤의 생성 분포 $m(g)$입니다($\mathrm{TV}(m,b)\le\frac12\sqrt{\chi^2}$, $\chi^2=0.05$이면 0.11). 그림 3에서 $\hat\chi^2$가 낮을수록 FID와 곡률이 낮아지는 것은 사실이지만 "경로가 더 곧아져서"가 아니라 모드 커버리지와 학습 용이성이 섞인 효과로 읽어야 합니다.

![포텐셜 품질](images/paper_fig3.png)

## 개선은 NFE가 늘면 줄어듭니다

표 2를 다시 계산하면 ImageNet-64 무조건부에서 Euler 4는 79.95 → 45.62(−42.9%)이지만 Dopri5는 −7.5%이고, 조건부 Euler 16은 −0.9%입니다. 48칸(3개 ε × 16 설정) 중 SD-FM이 나쁜 칸이 2, 동률이 1입니다. 같은 FID를 내는 I-FM의 NFE를 로그-로그로 보간하면 SD-FM의 NFE 절감 배수는 ImageNet-64 무조건부 1.3–1.7, 조건부 1.0–1.2, PetFace 1.7–2.6입니다. SD-FM Euler 4(45.62)는 I-FM Euler 8(37.90)보다 나쁩니다.

![NFE별 개선과 등가 배수](images/own_nfe_gain.png)

![FID 대 쌍당 시간](images/paper_fig4.png)

## "무시할 만한 오버헤드"와 총 시간

그림 4에서 읽은 쌍당 시간은 손실 기울기 시간 Θ의 약 25%입니다(로그축이라 ±30%). 포텐셜 학습은 논문에 따르면 8×H100에서 12시간이고, 그림 2의 가로축(≈900 N 노이즈 표본)으로 환산하면 $3.6\times10^{19}$ FLOPs입니다. Θ를 노드 단위 상각 시간으로 가정하면 ImageNet-32 I-FM 학습이 13.7–17.4시간이라 SD-FM 총 시간은 29–34시간, I-FM의 약 2배입니다(추정, 포텐셜은 재사용할 수 있음). 정리 2가 보장하는 반복 수는 $2.4\times10^{16}L\Delta$로 실제 300,000회의 10¹⁰배를 넘어 정성적 보증에 가깝습니다.

![총 시간 구성](images/own_cost.png)

![SD-OT 수렴](images/paper_fig2.png)

## 통계 정보가 없습니다

FID 표본 수, 시드, 구간이 없고 모든 표는 학습 1회입니다. 실행당 FID 잡음을 $\sqrt{(1\%\cdot FID)^2+0.03^2}$로 가정하면 ε=0/0.01/0.1 사이 32개 차이가 모두 구별되지 않습니다. 논문의 "ε=0 권장"은 통계적 근거가 아니라 MIPS가 싸다는 설계상 권고로 읽어야 합니다. MeanFlow(무조건부, CFG 없음)에서의 이득은 그림에서 읽으면 XL/2(300 에폭) 7–10%, M/2(40 에폭) 1–3%이고 M/2는 오차막대 안입니다.

![MeanFlow](images/paper_fig6.png)

## 코드와 맞춰 보면

OTT-JAX의 SD 솔버는 쌍대 손실, 기울기 $m(g)-b$, 하드·소프트 짝짓기, 식 3.5의 $\hat\chi^2$가 논문과 같습니다. 차이는 출력 포텐셜이 지수이동평균(0.99)이라는 점(논문은 마지막 50,000 반복 평균), 기본 수렴 임계가 $10^{-3}$이라는 점, $\varepsilon>0$에서 상위 k 절단 표집 옵션이 있다는 점, 기본 비용이 `SqEuclidean`이라는 점입니다. 논문 실험(U-Net 학습, FID, 곡률)을 만든 코드는 저장소에서 찾지 못했습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Flow Matching with Semidiscrete Couplings (arXiv:2509.25519)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구](analysis/02_prior_work.md)
- [03. 분석: 식 검산, 표 재계산, 통계 점검](analysis/03_analysis.md)
- [04. 논문 ↔ 코드 대조와 주장 검증](analysis/04_code_verification.md)
