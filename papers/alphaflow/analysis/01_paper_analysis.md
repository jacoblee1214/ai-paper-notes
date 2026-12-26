# 01. 논문 분석: AlphaFlow (arXiv:2510.20771)

*AlphaFlow: Understanding and Improving MeanFlow Models* (Huijie Zhang, Aliaksandr Siarohin, Willi Menapace, Michael Vasilkovsky, Sergey Tulyakov, Qing Qu, Ivan Skorokhodov; Snap Inc., 미시간 대학). ICLR 2026 포스터. 분석 판은 arXiv v1(2025-10-23)이고 다른 판은 없습니다(arXiv API, 2026-12-26 확인). 쪽·절·표 번호는 이 판 기준입니다.

## 1. 문제

MeanFlow(`meanflow/`)는 평균 속도 $u_\theta(z_t,r,t)$를 학습해 1-NFE 생성을 하지만 "왜 잘 되는지"가 정리되지 않았고, 논문이 보기에 학습의 75%(경계 사례 $r=t$ 표본의 비율)가 본래 관심 대상이 아닌 flow matching에 쓰입니다(§1). 질문은 두 가지입니다. (i) MeanFlow 목적은 어떤 항으로 이루어져 서로 어떻게 상호작용하는가. (ii) 그 이해로 경계 사례 의존을 줄이고 수렴을 빠르게 할 수 있는가.

## 2. 방법

| 요소 | 내용 | 위치 |
|---|---|---|
| 분해 | $L_{MF}=\underbrace{\mathbb E\|u_\theta-v_t\|^2}_{L_{TFM}}+\underbrace{\mathbb E\,2(t-r)\,u_\theta^\top \tfrac{du_{\theta^-}}{dt}}_{L_{TCc}}+C$ | 식 6, 부록 D.1 식 9–11 |
| 두 항의 성질 | $L_{TCc}$는 경계 조건이 없는 $(t-r)$ 가중 연속 일관성 손실, $L_{TFM}$이 암묵적 경계 조건. $L_{FM'}$은 $L_{TFM}$을 $r=t$ 조각에 제한한 것 | 식 7, §3.1 |
| 경험 분석 | DiT-B/2(CFG 없음), 400K 스텝. $\cos(\nabla L_{TFM},\nabla L_{TCc})<-0.4$(95% 이상의 학습 구간), $\cos(\nabla L_{FM'},\nabla L_{TCc})$는 더 높음. 75% $L_{FM'}$는 $L_{TFM}$을 크게 낮추고 $L_{TCc}$는 오히려 낮아지기도 함 | 그림 2, §3.2, 그림 6 |
| α-Flow 손실 | $L_\alpha=\mathbb E\,\alpha^{-1}\|u_\theta(z_t,r,t)-(\alpha\tilde v_{s,t}+(1-\alpha)u_{\theta^-}(z_s,r,s))\|^2$, $s=\alpha r+(1-\alpha)t$ | 식 8, 정의 1 |
| 통합 정리 | $\alpha=1$: $L_{TFM}$. $\alpha=\tfrac12$, $\tilde v=u_{\theta^-}(z_t,s,t)$: $L_{SC}=\tfrac12L_\alpha$. $\alpha\to0$: $\nabla L_{MF}=\nabla L_\alpha$. $z_0$ 매개화·$r\equiv0$이면 이산·연속 CT | 정리 1, 부록 D.2 |
| 커리큘럼 | 시그모이드 $\alpha(k)$: α=1(궤적 FM 사전학습) → 전환 → α→0(MeanFlow 미세조정). $\gamma=25$, 클램프 $\eta=5\times10^{-3}$ | 알고리즘 1·2, §4.2 |
| 설계 선택 | $\tilde v=v_t$이고 $u_{\theta^-}$에 EMA 없음, 적응 가중 $\omega=\alpha/(\|\Delta\|^2+c)$, $c=10^{-3}$, CFG는 MeanFlow식 $\tilde v=w v+\kappa u(\cdot|c)+(1-w-\kappa)u(\cdot|\varnothing)$ | §4.2, 부록 G.2, 표 5 |
| 샘플링 | 2-NFE는 ODE 샘플링(B/2)과 일관성 샘플링(XL/2, $z\leftarrow z-t_n f(z,0,t_n)+t_m\epsilon$) | 알고리즘 3, 그림 4 |

설정: ImageNet-1K 256×256, SD-VAE 잠재, DiT-B/2(131M)와 DiT-XL/2(676M), 배치 256(미세조정 1024), 학습 400K·1.2M 스텝(= 80·240 에폭, 부록 표 3), FID와 FDD(DINOv2 특징의 Fréchet 거리), 50,000 샘플.

## 3. 실험 결과 (인쇄값)

| 표 | 내용 | 핵심 수치 |
|---|---|---|
| 표 1 | 처음부터 학습한 few-step 모델 비교(ImageNet 256) | 1-NFE FID: α-Flow-XL/2 2.95(MeanFlow-XL/2 재현 3.47), XL/2+ 2.58. 2-NFE FID: 2.34(2.46), XL/2+ 2.15. B/2: 5.40(6.04), 2-NFE 5.01(5.17). FACM 비교는 에폭 기준(표 아래 주석) |
| 표 2a | α 일정 절제(B/2 비CFG, $r=t$ 25% 고정) | 상수 α=0: 44.4. Sigmoid150K→250K 41.3. Sigmoid0K→400K 40.0. Sigmoid200K→200K(즉시 전환) 41.4 |
| 표 2b | 경계 비율 $\%r=t$ | MeanFlow 최적 75%(43.1), α-Flow 최적 25%(40.0, FDD는 50%에서 781.0) |
| 표 4 (부록 G.1) | MeanFlow-XL/2 미세조정 배치 크기 | 512에서 FID 3.05, 1024에서 3.06(→ MeanFlow-XL/2+) |
| 표 5 | α-Flow 설계 공간(200K FM + 200K 미세조정) | (a) $\tilde v=v_t$·비EMA만 수렴(59.2), (b) 가중 49.7, (c) α=5e-3에서 46.2, (d) 합쳐도 MeanFlow 43.3에 2.3 못 미침 |
| 표 6 (부록 I) | 균형 클래스 대 무작위 클래스 FID | 균형은 FID만 4–9% 낮추고 FDD·FCD는 거의 그대로 |

## 4. 주장과 근거 위치

| # | 주장 | 근거 |
|---|---|---|
| A1 | MeanFlow 손실은 $L_{TFM}+L_{TCc}$로 분해된다 | 식 6, D.1 (대수) |
| A2 | 두 항의 기울기는 학습 중 강한 음의 상관이다 | 그림 2a, 그림 6 (B/2 비CFG, 한 학습 곡선) |
| A3 | $L_{FM'}$는 $L_{TFM}$의 대리 손실이고 $L_{TCc}$와의 충돌이 더 작다 | 그림 2a–c |
| A4 | α-Flow가 TFM·Shortcut·MeanFlow·이산/연속 CT를 통합한다 | 정리 1, D.2 |
| A5 | 커리큘럼(α: 1→0)이 같은 에폭에서 MeanFlow보다 낫다 | 표 1, 표 2a, 그림 4 |
| A6 | α-Flow는 경계 사례 감독 비율을 줄여도 된다 | 표 2b |
| A7 | XL/2+가 vanilla DiT 백본 처음부터 학습 모델 중 새 최고(1-NFE 2.58, 2-NFE 2.15) | 초록, 표 1 |
| A8 | 도출한 가중 $\alpha/(\|\Delta\|^2+c)$가 MeanFlow 가중보다 낫다 | 부록 G.2, 표 5b |
| A9 | 일관성 샘플링이 큰 모델에서 ODE 샘플링보다 낫다 | 그림 4, 본문 §5.2 |

## 5. 한계 (논문이 쓴 것과 이 분석이 본 것)

- 논문 부록 B: 이산 α-Flow(JVP 불필요)만으로는 부족하고 연속 목적($\alpha\to0$)이 여전히 중요합니다(편향–분산 절충 추정). 그래서 "JVP를 피한다"는 부수 이점은 실현되지 않았고 표 1의 모든 모델은 마지막 구간에서 JVP를 씁니다(`03` §8, `04` D1).
- 부록 C 실패 목록: 항별 가중을 따로 튜닝한 분해 학습, LoRA 미세조정, 분리 예측 헤드, 표현 정렬(REPA) 결합, EMA 일정 변경은 이득이 없었습니다.
- 이 분석이 본 것: 학습 실행이 모두 한 번이고 시드·구간이 없음(표 1–6), 그림 2의 코사인은 한 모델·한 곡선, 표 간 불일치 몇 건(`03` §5), 본문 §5.2와 부록 C가 일관성 샘플링에 대해 서로 다른 말을 함(본문은 개선, 부록은 "기대한 개선이 없고 최적 중간 시각은 ≈0.5"), 학습 FLOPs·시간 실측 없음.

## 6. 판본·학회·라이선스

- arXiv v1(2025-10-23)만 있습니다. 제목은 같습니다.
- 학회: ICLR 2026 포스터. 공식 목록 JSON(iclr.cc/static/virtual/data/iclr-2026-orals-posters.json)에서 제목이 일치하고 `Accept (Poster)`, 주소 iclr.cc/virtual/2026/poster/10008684 (2026-12-26 확인).
- 라이선스: arXiv abs 페이지 CC BY 4.0. 공식 코드는 `snap-research/alphaflow`(Snap Inc. Non-Commercial License, GitHub 표시는 NOASSERTION).
