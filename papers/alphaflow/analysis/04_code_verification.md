# 04. 논문 ↔ 코드 대조와 주장 검증

공식 PyTorch 코드 `snap-research/alphaflow`(커밋 `b0fef77`, 2025-10-24)를 `repo/`에 얕게 clone해 **정적으로만** 읽었습니다(2.2 MB, 실행·설치·체크포인트 다운로드 없음). 읽은 파일: `src/training/loss.py`의 `RecFlowLoss`·`AlphaFlowLoss`, `src/inference.py`(샘플러), `src/training/networks.py`(전처리), `scripts/generate.py`, `scripts/evaluate.sh`, `configs/loss/alphaflow.yaml`, `infra/experiments/experiments-alphaflow.yaml`. 모델 코드(`dit.py`)와 평가 지표 코드(`src/metrics/`)는 대조하지 않았습니다. 이 코드는 MeanFlow의 공식 JAX 코드가 아니라 **저자들이 같은 코드 경로에 $\alpha=0$ 설정으로 구현한 MeanFlow**이므로 표 1의 기준선 비교는 같은 코드·같은 평가 파이프라인 안에서 이루어진 것입니다(통제에는 유리, 공식 MeanFlow 수치와의 동일성은 별개).

## A. 논문과 코드가 같은 것 (K)

| # | 논문 | 코드 | 판정 |
|---|---|---|---|
| K1 | 식 8 목표 $\alpha v+(1-\alpha)u_{\theta^-}(z_s,r,s)$, $s=t-\alpha(t-r)$ | `_compute_mean_velocity_d`: `x_t − dt·v`에서 $u$ 전방, `(dt·v + (t−dt−t_next)·u_next)/(t−t_next)` | 일치. 정리하면 정확히 $\alpha v+(1-\alpha)u_{next}$ |
| K2 | $z_s=z_t-(t-s)v$ (알고리즘 1, 정의 1의 부호는 오탈자) | `x_t_minus_dt = x_t − dt * velocity_cfg` | 일치 (`03` §2) |
| K3 | $\alpha=0$: 식 11 목표 $v-(t-r)\,\mathrm{JVP}$, 접선 $(v,0,1)$ | `_compute_mean_velocity_c`: `jvp(net, (x_t, t_next, t), (v_cfg, 0, 1))`, `u_tgt = v − (t−t_next)·dudt` | 일치. JVP는 $r<t$ 표본에만 계산, $r=t$는 목표가 $v$ |
| K4 | 목표는 stop-gradient, $u_{\theta^-}$에 EMA 없음 | 목표 함수 둘 다 `@torch.no_grad()`, 현재 `net` 사용 | 일치 (§4.2, 표 5a) |
| K5 | 알고리즘 2 스케줄, $\gamma=25$, $\eta=5\times10^{-3}$, 표 3의 $k_s,k_e$ | `get_ratio`의 `sigmoid`, config: B/2 비CFG 0→400K, B/2 CFG 0→1.2M, XL/2 600K→1M | 일치. 알고리즘 2와 `get_ratio`는 $2\times10^{-15}$ 안에서 같은 값(`03` §8.4) |
| K6 | 평가: 50,000 샘플, 무작위 클래스, 2-NFE 설정 | `generate.py`: 시드 0–49,999, 시드별 `RandomState(s).choice(1000)`. `evaluate.sh`: XL/2는 `custom_t_steps=[1,0.55,0]` + 일관성 샘플링, XL/2+는 일관성 샘플링 기본(0.5), B/2는 ODE | 일치(표 3의 중간 시각과 같음). 모든 모델이 같은 시드와 클래스 추첨 |
| K7 | 일관성 샘플링 $\hat x=z_t-t\,u(z_t,0,t)$ | `x_denoised = x_cur − t_cur·velocity` ($\sigma_{next}=0$) | 일치 |
| K8 | $(r,t)$ 표집: 로짓정규(−0.4, 1.0) 두 뽑기의 (max, min), 일부는 $r=t$ | `sample_timesteps_mf`(`minmax`), `time_sampling_fm` | 일치 |
| K9 | CFG 목표 $wv+\kappa u_c+(1-w-\kappa)u_\varnothing$, XL/2 $w=0.2$, $\kappa=0.92$, 구간 [0,0.75] | `_compute_velocity_cfg`, XL config | 일치 |
| K10 | 샘플링 CFG 없음(목표에 포함, 1-NFE 유지) | `cfg.scale: 1.0`이 기본, README 명령은 설정하지 않음 | 일치 |

## B. 논문과 다른 것 (D)

**D1. 모든 학습 설정이 $\alpha=0$ JVP 단계로 끝납니다.** `alphaflow-sigmoid-*` 세 설정 모두 `end_value: 0`이고 클램프 0.005 아래에서 $\alpha=0$입니다. 이산 전용(JVP 없음) 학습 설정은 config에 없습니다. 논문 부록 B의 한계 서술과 일치하며, "JVP 불필요" 이점이 실현되지 않는 증거입니다(`03` §8.4).

**D2. 적응 가중의 $\|\Delta\|^2$는 원소 평균 제곱 오차입니다.** `loss_unscaled = ((pred − target)**2).flatten(1).mean(1)`이고 SD-VAE 잠재는 4×32×32 = 4,096 원소라서 $c=10^{-3}$은 합 노름 기준으로 4,096배 작은 값에 해당합니다. 논문은 $\|\Delta\|_2^2$(합 노름)로 읽히는 표기를 씁니다. 같은 $c$ 값이 코드와 논문에서 다른 효과를 줍니다.

**D3. 이산 표본의 손실에는 $\alpha^{-1}$가 없고 가중이 $\alpha/(\ell+c)$입니다.** 코드: `weight_d = alpha / (loss_unscaled.detach() + 1e-3)`, 손실 = `weight × loss_unscaled`($\alpha^{-1}$ 인자 없음), 연속·$r=t$ 표본은 `1/(loss+1e-3)`. 정의 1의 $\alpha^{-1}$와 부록 G.2의 $\alpha/(\|\Delta\|^2+c)$를 합치면 $\alpha^{-1}\cdot\alpha=1$이 아니라 코드는 $\alpha$만 곱합니다. $\|\Delta\|^2\approx\alpha^2R^2$이면 $c$가 지배할 수 있습니다(`03` §4). 논문 서술이 이 결합을 명시하지 않습니다.

**D4. 이산 목표를 $[-4,4]$로 자릅니다.** `clamp_utgt: 4.0`이 `_compute_mean_velocity_d`의 목표에만 적용됩니다(연속 경로에는 없음). 논문에 없습니다. $v=\epsilon-x$의 원소가 4를 넘을 확률은 작지만 0이 아니고 CFG 목표($\omega=0.2$, $\kappa=0.92$는 ${}1-\omega-\kappa<0$ 계수를 갖는 외삽)에서는 더 커질 수 있습니다.

**D5. Algorithm 3의 일관성 샘플링 식이 코드와 다릅니다.** 논문 의사코드는 `z = z − t_n·fn(...)` 다음 `z = z + t_m·randn`인데, 코드는 `x_next = (1 − t_next)·x_denoised + t_next·randn`입니다. 코드가 직선 경로 $z_{t_m}=(1-t_m)\hat x+t_m\epsilon$에 맞는 쪽입니다. 의사코드는 $(1-t_m)$ 인자를 빠뜨렸고 논문 §4.2·본문 서술은 영향이 없습니다.

**D6. B/2 CFG 설정의 $\kappa$가 표 3과 다릅니다.** 표 3은 B/2의 $w=1.0$, $\kappa=1.0$, 구간 [0,1.0]이고 config `alphaflow-latentspace-B-2-cfg-training`은 `omega: 1.0, kappa: 0.5`입니다. XL/2(0.2, 0.92, [0,0.75])는 일치합니다. B/2 체크포인트가 어느 설정으로 학습됐는지는 코드만으로 모릅니다.

**D7. 경계 비율 설정이 기준선과 α-Flow에서 다릅니다.** config: MeanFlow B/2 CFG $r=t$ 50%, XL/2 50%, 비CFG B/2 75%. α-Flow: B/2 CFG 25%, XL/2 50%, 비CFG B/2 50%(README 체크포인트 40.2) 또는 25%(표 2a의 40.0). 표 2b가 비CFG에서 비율 스윕을 보이지만 **CFG B/2의 MeanFlow 기준선(6.04)이 25%에서도 시험되었는지는 없습니다.** 또한 이 비율은 확률적 마스크가 아니라 `int(batch_size × ratio)` 개수로 정해지고 앞쪽 인덱스가 $r=t$ 표본입니다(`torch.cat([t_fm, t_mf])`). 자료 배치와 독립이라 편향은 없고 배치마다 비율이 정확히 고정됩니다.

**D8. 레이블 드롭이 CFG 구간에 묶여 있습니다.** `drop_mask = cfg_mask_idx & label_drop_mask_idx`: 라벨 제거는 $t\in(t_{min},t_{max})$인 표본에서만 일어납니다. XL/2는 $t\ge0.75$의 표본에서 무조건 라벨이 학습되지 않습니다. 목표 계산이 $t<0.75$에서만 무조건 예측을 쓰므로 영향은 없어 보이지만 논문에 없습니다. 또한 라벨 제거가 $r=t$ 마스크와 독립이라 공식 MeanFlow 코드의 D3 문제(`meanflow/` 04 D3: 제거된 표본이 항상 $r=t$)는 이 구현에는 없습니다.

**D9. 코드 README의 B/2 표가 섞여 있습니다.** "MeanFlow-B/2" 43.1/819.2/38.5/787.6과 "α-Flow-B/2" 40.2/781.0/37.1/775.0은 비CFG 절제 모델(표 2b의 75%·50% 행)의 값이고, "MeanFlow-B/2-cfg" 행의 링크가 `alphaflow-B-2-cfg.pt`로 α-Flow의 체크포인트를 가리킵니다(올바른 파일은 `meanflow-B-2-cfg.pt`). 평가 스크립트 `evaluate.sh`의 파일 이름은 맞습니다.

**D10. 기본 설정의 `sigma_noise`가 2.0입니다.** `configs/sampling/recflow.yaml`의 기본값이 2.0이고 논문 설정(1.0)은 실험 yaml과 README 명령에서 덮어씁니다. 기본값으로 돌리면 다른 모델이 됩니다.

**D11. 이 저장소는 학습·평가 로그나 결과 파일을 공개하지 않았습니다.** 그림 2의 코사인 측정을 낸 코드는 없습니다(`compute_decomposed_loss` 인자가 `forward`에 있으나 본문에서 쓰이지 않음, `trajectory_FM`/`trajectory_consistency` 진단값은 계산하지만 그래디언트 코사인은 없음). 진단식 `loss_tcc = 2(v−target)·u_pred`는 $\alpha=0$ 목표($v-\tau D$)에서만 식 6의 $L_{TCc}$와 같은 뜻입니다. 그림 2는 따라서 코드로 재현할 수 없습니다.

## C. 주장 검증 (C1–C11)

| # | 주장 | 결과 | 근거 |
|---|---|---|---|
| C1 | MeanFlow 손실은 $L_{TFM}+L_{TCc}$로 분해된다 | **지지(대수)**. 단 제곱 전개이고 분해는 선택임 | `03` §1: sympy 잔차 0 |
| C2 | 두 기울기의 강한 음의 상관이 최적화 충돌·느린 수렴을 보인다 | **증거로는 약함** | 닫힌 식 장에서 정류점에서 정확히 −1, 중간 상태 대부분 ≤ −0.96. 구조적 성질 (`03` §3) |
| C3 | $L_{FM'}$이 $L_{TFM}$의 대리이고 $L_{TCc}$와 덜 충돌한다 | **약함**. $r=t$ 표본은 $\tau=0$이라 TCc에 기여 없음, 다른 표본의 기울기 비교 | `03` §3-3 |
| C4 | $L_\alpha$가 TFM, Shortcut, MeanFlow, 이산·연속 CT를 통합한다 | **지지**. 등식은 극한/가중 조건에서 정확, 서술이 가중·α 값을 생략, 정의 1 부호 오탈자 | `03` §2 |
| C5 | α-Flow가 같은 에폭에서 MeanFlow보다 1-NFE FID가 낫다 | **지지**(15%, 단일 실행이나 규모가 큼, $z$ ≥ 4). 2-NFE(4.9%, XL/2+는 0.01)는 **구별 안 됨** | `03` §5·§6 |
| C6 | 매끄러운 α 전환이 이득의 원천이다 | **분리되지 않음**. 즉시 전환(FM 사전학습 후 MeanFlow)이 이득의 66–85% | `03` §9 |
| C7 | 경계 사례 의존을 줄여 더 효율적이다 | **수치 없음**. 비용 모델로 XL/2 11–16% 저렴, B/2 0–3%(가정) | `03` §8.3 |
| C8 | XL/2+가 vanilla DiT 처음부터 학습 모델의 새 최고(1-NFE 2.58, 2-NFE 2.15) | **1-NFE는 지지, 2-NFE는 약함**. 2.15는 MeanFlow-XL/2+ 재현 2.16, 원 MeanFlow 2.20과 구별 안 됨. FACM은 같은 에폭 행(240×2)과 비교하면 이득이 55%(논문 70%) | `03` §5.1, §6 |
| C9 | 도출한 가중 $\alpha/(\|\Delta\|^2+c)$가 더 낫다 | **정의 모호, 단일 실행**. 정확한 유도는 $\alpha/(L+\alpha c)$ | `03` §4, 표 5b |
| C10 | 큰 모델에서 일관성 샘플링이 ODE 샘플링보다 낫다 | **내부 모순**. 본문 대 부록 C, 본문 숫자와 그림 4가 바뀐 것으로 보임, 기준선은 조율 안 됨 | `03` §5.2-4·5, §7 |
| C11 | 이산 목적으로 JVP 없이 학습할 수 있다 | **입증 안 됨**. 고정 α=0.005 FID 45.6 대 MeanFlow 43.3, 모든 학습 설정이 α=0 단계로 끝남 | `03` §8.4, D1 |

## D. 코드로 확인하지 못한 것

- 평가 지표 코드(FID·FDD 구현, 참조 통계)와 모델 구조 코드는 대조하지 않았습니다. 표 1의 FID가 이 코드로 재현되는지는 체크포인트(B/2 860 MB, XL/2 3.04 GB)와 8 GPU 실행이 필요해 확인하지 못했습니다.
- 그림 2의 코사인 진단은 공개 코드에 없습니다(D11).
