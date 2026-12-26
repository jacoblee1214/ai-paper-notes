# 04. 논문 ↔ 코드 대조와 주장 검증

공식 구현은 OTT-JAX(`github.com/ott-jax/ott`, Apache-2.0, 별 781, 릴리스 0.6.0). 초록의 `Code:` 링크가 이 라이브러리이고 **논문 실험 코드(U-Net FM 학습, FID·곡률 평가, MeanFlow 학습)는 저장소에서 찾지 못했습니다.** SD 관련 4개 파일(`semidiscrete.py` 591줄, `semidiscrete_pointcloud.py`, `semidiscrete_dataloader.py`, `semidiscrete_linear_problem.py`)을 `gh api`로 받아 정적으로만 읽었습니다(`repo/`, gitignore, `semidiscrete.py` 마지막 커밋 `7ecebc9` 2026-02-05). 실행·설치 없음. 따라서 대조 범위는 **SD-OT 솔버와 쌍 만들기**이고, FID·곡률 수치를 코드가 낸다는 확인은 없습니다.

## A. 논문과 코드가 같은 것 (K)

| # | 내용 | 논문 | 코드 |
|---|---|---|---|
| K1 | 쌍대 손실 $-(\bar f+\langle g,b\rangle)$, $f$는 소프트/하드 c-변환 | 식 $S_\varepsilon$, 2.4 | `_semidiscrete_loss` |
| K2 | 기울기 $=m(g)-b$ (소프트: softmax 합/n−b, 하드: argmax 개수/n−b) | 보조정리 7 | `_semidiscrete_loss_bwd` |
| K3 | $\varepsilon=0$이면 $\arg\max_j g_j-c$로 짝짓기 | 알고리즘 2, §4 | `SemidiscreteOutput.sample` (`HardAssignmentOutput`) |
| K4 | $\hat\chi^2$ 추정량이 식 3.5 그대로(주석에 "Eq. 3.5 ... 2509.25519v1"), 열마다 $b$로 나눔 | 식 3.5 | `_marginal_chi2_error.compute_chi2` |
| K5 | $\varepsilon>0$이면 쌍을 $k\sim s_{\varepsilon,g}$로 범주형 추출 | 알고리즘 2 | `_sample_from_coupling` (`jr.categorical`) |
| K6 | $\varepsilon$를 표본 비용 행렬의 표준편차에 상대화하는 옵션 | §4 "rescale ε with ... std" | `SemidiscretePointCloud(relative_epsilon="std")` |
| K7 | 발산·수렴 판정에 $\chi^2$ 임계 사용 | 알고리즘 1(`while χ² > τ`) | `cond_fn`, `threshold` |

## B. 논문과 다른 것 (D)

| # | 차이 | 영향 |
|---|---|---|
| D1 | 출력 포텐셜이 반복 **지수이동평균**(`potential_ema=0.99`)의 $g_{ema}$ (논문은 마지막 50,000 반복의 **평균**, 부록 C.1) | 같은 목적(잡음 제거)이나 수치는 다름. 논문 실험 설정 재현 시 달라짐 |
| D2 | 최적화기는 임의의 optax 변환. AdaGrad 상수 학습률 200k + 역제곱근 감쇠 100k는 논문 설정이고 기본값이 아님 | 사용자가 설정해야 함 |
| D3 | 수렴 임계 기본 `threshold=1e-3`, 반복 `error_eval_every=1000`, `error_num_repeats=16`. 논문 그림 3의 포화점은 0.05, 그림 2 종단 0.015–0.03 | 기본 임계가 논문 실험보다 50배 엄격(도달에 더 많은 반복 필요, 도달 여부는 확인 못함) |
| D4 | 데이터로더에 `subset_size_threshold`/`subset_size`로 **상위 k 절단 범주형 표집**($\varepsilon>0$, $N$이 클 때) | 논문에 없는 근사. 절단 크기에 따라 $s_{\varepsilon,g}$가 바뀜 |
| D5 | 동률은 `argmax` 첫 인덱스(논문은 균등 선택, 증명은 "smallest index") | 연속 잡음이면 확률 0. 증명과는 같음, 알고리즘 설명과는 다름 |
| D6 | 기본 비용이 `SqEuclidean`(내적 비용은 `cost_fn`을 바꿔야 함), $\varepsilon$ 참조 표본 기본 1,024 | 논문은 $-x^\top y$와 "reference batch" 크기를 적지 않음 |
| D7 | `_semidiscrete_loss`가 "`prob.a`는 균등"을 가정 | 잡음 표본이 균등인 한 문제 없음. 가중 잡음이면 틀림 |
| D8 | 논문 부록은 "포텐셜을 게재 시 공개"라 했으나 저장소에서 확인 못함 | 재현 시 12시간짜리 계산을 다시 해야 할 수 있음 |
| D9 | 논문은 Algorithm 1을 "JAX 구현, 다중 GPU 데이터 병렬"이라 썼고 코드에는 샤딩 인자 `out_shardings`가 데이터로더에만 보임. 솔버의 샤딩은 정적으로 확인 못함 | N=2.56M, d=3072 규모 실행 가능성은 미확인 |

## C. 주장 검증 (C1–C10)

| # | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 식 3.5 불편 추정, 보조정리 7·8·10, 식 A.7 | **지지** | 03 §4: 정확 열거·LP·차분으로 일치 |
| C2 | 정리 2(SGD 수렴, ε=0 포함) | **정성적 지지, 정량은 비현실적** | 03 §5: 보장 K가 실제의 10¹⁰배 이상 |
| C3 | 명제 3($\delta_\varepsilon$ 보정 Tweedie) | **인쇄식 오탈자, 증명 식은 맞음** | 03 §1: 분모 $(1-t)^2$ 대 $(1-t)$, 잔차 9e-9 대 0.2–270 |
| C4 | $\|\delta_\varepsilon\|\lesssim e^{-1/\varepsilon}/\varepsilon$ | **점별 지지 안쪽만 맞음** | 03 §2: 틈에서 $\propto1/\varepsilon$, ρ 가중 평균 약 0.8 불변 |
| C5 | 정밀한 $g$ ⇒ 더 낮은 곡률·FID(그림 3) | **관측은 지지, 기전 해석은 약함** | 03 §3: 이상적 극한에서 곡률은 $g$와 무관하게 0, 바뀌는 것은 생성 분포 $m(g)$. 단일 실행·6점 |
| C6 | SD-FM이 모든 NFE·데이터에서 I-FM보다 낫다 | **ε=0 기준 거의 지지, 큰 NFE에서 이득 미미** | 03 §6: 48칸 중 열세 2, 동률 1, ImageNet-64 조건부 Euler 16 0.9% |
| C7 | 오버헤드가 "negligible" | **약함** | 03 §7: 쌍당 Θ의 25–27%, 12시간 SD-OT 포함 시 ImageNet-32 총 시간 약 2배(가정) |
| C8 | ε=0 권장 | **통계적 근거 없음, 설계상 권고는 합리적** | 03 §6: ε 쌍 32칸이 cv=1% 가정에서 전부 |z|<2 |
| C9 | MeanFlow에도 이득 | **XL/2에서만** | 03 §8: XL/2 7–10%, M/2 1–3%(오차막대 안) |
| C10 | guidance 보정으로 정밀도 향상 | **보정 대 γ 증가 비교 없음** | 03 §9 |

## D. 코드로 확인하지 못한 것

- FID(표본 수, 참조 통계, 계산 코드), 곡률 계산(정의는 Lee 외 2023의 $C(Z)=\mathbb E_t\|z_1-z_0-\partial_tz_t\|^2$로, 논문 본문에는 정의가 없음), U-Net·MeanFlow 학습 코드, CelebA 평가 코드, 그림 5의 정밀도·재현율 설정.
- 이 분석은 위 구현을 실행하지 않았으므로 "코드가 논문 수치를 낸다"는 확인되지 않았습니다. OTT 문서 튜토리얼(`docs/tutorials/`)은 파일 목록만 확인했고 내용은 읽지 않았습니다.
