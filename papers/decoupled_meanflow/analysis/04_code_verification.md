# 04. 논문과 공식 코드 대조

대상: `kyungmnlee/dmf`, 커밋 `a6db0f6`(2025-10-29 커밋, 마지막 push 2025-10-28). `repo/`에 `--depth 1`로 받아 **정적으로만 읽었고 실행·설치·가중치 다운로드는 하지 않았습니다.** 저장소에 LICENSE 파일이 없어(`gh api` `license: null`) 게시본에는 코드를 넣지 않고 파일 이름과 줄 번호만 적습니다. 저장소 README에는 "공개용으로 정리하다 사람의 실수로 논문 결과를 정확히 재현하지 못할 수 있다"는 단서가 있습니다. 아래 D는 모두 **정적 읽기**의 결과이고, 코드를 돌려 확인한 것이 아닙니다.

## 1. 일치하는 것 (K)

| # | 논문 | 코드 | 판정 |
|---|---|---|---|
| K1 | 인코더 앞 $d$블록은 $E(t)+E_y$, 디코더 나머지와 마지막 층은 $E(r)+E_y$ (그림 7c) | `models/dmft.py` L132–142: `c_t`로 앞 `dmf_depth`블록, `c_r`로 나머지 블록과 `final_layer` | 일치 |
| K2 | $r$용 임베더 없이 $t$ 임베더 재사용 (§3.1) | L138 `self.t_embedder(r)` | 일치. 파라미터 산술도 일치(`03` §1: MF 676.4M 대 DMF 674.8M) |
| K3 | 모델 가이던스 $v_{tgt}=v+\omega(v_c-v_u)$, 구간 $[g_{min},g_{max}]$, 라벨 제거 표본은 가이던스 없음 (식 4, 알고리즘 1 5행) | `loss.py` L57–72: 모델 자신의 $u(x,t,t,y)$를 `no_grad`로 계산, `(t>=g_min)&(t<=g_max)&(~drop_ids)`일 때만 적용 | 일치 |
| K4 | FM 손실과 MF 손실이 서로 독립인 $(\epsilon,t)$를 씀 (§3.2, 알고리즘 1 3, 8행) | `loss.py` L148–152, MF 쪽은 `interpolant`를 따로 호출해 잡음을 새로 뽑음 | 일치 |
| K5 | 시간 제안: FM $\mu=0$, MF는 $t=\max(\mathrm{LN}(0.4,1),\mathrm{LN}(-1.2,1))$, $r=\min$ (부록 A.2, 표 6) | `loss.py` L136–139, `train_dmf.py` 기본값 `--P-mean-t 0.4 --P-mean-r -1.2`, 스크립트도 같음 | 일치 |
| K6 | JVP 접선 $(v_{tgt},1,0)$, 목표 $u_{tgt}=v_{tgt}+(r-t)\,du/dt$, stop-gradient (식 3, 알고리즘 1 12행) | `loss.py` L168–172 | 일치. 논문 본문 식 3 아래는 접선을 $(v,1,0)$으로 썼고 코드는 가이던스가 들어간 $v_{tgt}$를 접선으로 씀(알고리즘 1의 목표와 같은 쪽이라 논문 내 표기 차이) |
| K7 | restart 샘플러: $\hat x_0=x_t-t\,u(x_t,t,0)$, 마지막 스텝 외에 재잡음 (식 7, 부록 C) | `samplers.py` L104–142 | 일치 |
| K8 | 시간 이동 $s t/(1+(s-1)t)$ (식 14) | `get_tsteps` | 일치. 256은 $s=1$, 512는 README에서 $s=1.5$ |
| K9 | 학습 설정(표 6): AdamW 1e-4, $\beta=(0.9,0.95)$, 배치 256, EMA 0.9999, $d=20$, $\omega=0.6$, 구간 $[0,0.7]$(256) 또는 $[0,0.8]$(512), 512에 QK-norm | `scripts/train_dmf_xl_2_*.sh`, `train_dmf.py` 인자 | 일치(512 반복 수는 D5) |
| K10 | 평가: FID-50K, FP32 생성, EDM2 평가 코드, 참조 통계 | `generate.py` 기본 `--dtype fp32`, `preprocessing/calculate_metrics.py`, 평가 스크립트 `--global-seed 3` | 일치. 시드 하나뿐임도 확인(`03` §2) |
| K11 | 사전학습 SiT에서 DMF로 변환 (`strict=False` 로드) | `train_dmf.py` L166–170 | 구조상 가능. `strict=False`라서 키가 어긋나면 조용히 무시됨(로그 `msg`로만 확인) |

## 2. 차이 (D)

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| **D1** | 적응형 가중 Cauchy 손실 $\log(e^{-\phi}\|\cdot\|^2+1)+\phi/2$ (식 6), 합 노름 | `loss.py` L30–35 `log_lv_loss`: $\log(e^{-lv}\cdot\text{평균}+0.01)+lv$. 상수 **+1이 +0.01**, 항 **$\phi/2$가 $lv$**, 합 대신 **평균 제곱 오차** | `03` §8: 이 식은 $lv$에 대해 단조 증가($\log(m+0.01e^{lv})$)라 $\phi^*=\log L$ 최적점이 없고 $lv\to-\infty$ 쪽으로 밀립니다. 논문 식과 다른 손실입니다. 상수 0.5 곱(D6)도 있음 |
| **D2** | $\phi(t,r)$이 $(t,r)$별 불확실성을 학습 (부록 A.1) | `mean_loss`는 `(B,)`, `lv`는 `(B,1,1,1)`라 곱이 `(B,1,1,B)`가 되고 `loss.mean()`이 $B\times B$ 항을 평균 | 정적 읽기. $lv_i$가 표본 $i$ 자신의 오차가 아니라 배치 전체 오차와 짝지어짐(`03` §8). $\phi$ 머리는 사인 임베딩 위의 `Linear(256,1)` 하나(257 파라미터)라 $t$와 $r$에 대해 가법적(논문은 "MLP") |
| **D3** | CTM-$\gamma$: $s=(1-\gamma)r/(1-\gamma r)$, 새 잡음 계수 $\gamma r$, $\alpha_r/\alpha_s=1-\gamma r$ (부록 C) | `samplers.py` L173–175: $s=r\sqrt{1-\gamma^2}$, $\alpha_{shift}=(1-r)/(1-s)$, 새 잡음 $1-\alpha_{shift}$ | 두 식은 $\gamma=0,1$에서만 일치. 표 9가 어느 식인지 알 수 없음. 둘 다 중간 $\gamma$에서 잡음 크기가 $\sigma_r$보다 작아짐(`03` §6c) |
| **D4** | 부록 C의 CTM·SDE 샘플러, 부록 E의 SiT 기준선(표 7) | `generate.py` L146 `args.euler_steps`가 argparse에 없음(AttributeError), L149 `sit_sde_sampler`가 정의·import 안 됨(import는 `fm_sde_sampler`), `--gamma` 설명이 "SDE만"으로 되어 있어 ctm에도 쓰이는 것과 어긋남 | 공개 `generate.py`로 `--mode ctm`, `--mode sde`는 그대로는 실행되지 않음(정적 읽기). 표 9와 표 7의 SDE 행은 공개 코드로 만들 수 없음 |
| **D5** | 512 DMF 미세조정 700K 반복 (표 6, 표 8: 700K가 수렴) | `scripts/train_dmf_xl_2_512.sh` `--max-train-steps 800000` | 반복 수 불일치(800K 대 700K). 체크포인트 선택 규칙은 적혀 있지 않음 |
| **D6** | 총 손실 $L=L_{FM}+L_{MF}$ (알고리즘 1 14행) | `loss.py` L174 `0.5*(fm+mf)` | 상수 배. AdamW는 상수 배에 거의 불변이지만 `max_grad_norm=1.0` 클리핑에는 영향(코드가 클리핑하고 논문은 적지 않음) |
| **D7** | 흐름 모델 기준선 Heun·SDE 샘플러 (표 7, 표 3의 1.37) | `samplers.py` L193–228 `fm_euler_sampler`: 상태 갱신 `x_nxt = x_cur + (t_nxt - t_cur) * d_cur`(L222)이 **`if cfg_scale>1 and t in [g_min,g_max]` 블록 안**에 들어 있음. `heun`의 갱신(L227)도 같은 블록 | 정적 읽기. `cfg_scale<=1`이거나 가이던스 구간 밖의 스텝에서는 $x$가 갱신되지 않음. 같은 파일의 `euler_sampler`(L99)와 `fm_sde_sampler`(L277)는 갱신이 블록 밖에 있어 이 함수만 다르므로 들여쓰기 실수로 보임(원본 SiT·REPA 코드와의 대조는 하지 않음). 이 상태로는 표 7의 1.37을 재현하지 못합니다 |
| D8 | "구조 변경 없음" (초록) | 코드: `use_logvar=True`일 때만 `logvar_linear` 추가, 추론 모델에는 없음 | 추론 구조는 SiT와 같음(키 이름과 모양이 같아야 `strict=False` 변환이 성립) |
| D9 | MG가 학습에서만 비용을 더하고 추론 NFE는 1배 | `euler_sampler`는 `cfg_scale=1.0`이면 순전파 1회, 논문 NFE 표기와 일치 | 일치(차이 아님, 참고) |
| D10 | 인용 부호: 본문의 "Geng et al. 2025b"가 MeanFlow | 참고문헌에서 2025b는 ECT | 논문 내부 불일치(`02` §2), 코드와 무관 |

## 3. 평가 코드와 재현 가능성 정리

- **학습 재현:** 8×H100급 GPU로 ImageNet 256 잠재(미리 계산한 VAE 잠재)가 필요하고, 가중치·통계는 Hugging Face(`kyungmnlee/DMF`)에 있습니다. 학습 설정 파일은 있으나 평가·학습 모두 실행하지 않았습니다. 체크포인트는 각 2.7 GB입니다(`02` §5).
- **보고된 최종 수치(표 3, 4)를 공개 체크포인트로 확인하는 경로:** `eval_dmf_xl_2_256.sh`가 NFE 1, 2, 4를 FID-50K로 돌립니다(`--mode euler`, 시드 3). 위 D4와 무관한 경로(euler)입니다. 체크포인트 2.7 GB, 참조 통계 42 MB, VAE·Inception·DINOv2 가중치가 필요하고 GPU로 수 시간이 걸립니다(추정). 이 분석은 실행하지 않았습니다.
- **재배포:** 저장소에 라이선스가 없어서 코드를 옮기지 않았습니다. 이 코드를 쓰려면 저자에게 문의가 필요합니다.
