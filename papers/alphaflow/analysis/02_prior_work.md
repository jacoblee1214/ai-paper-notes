# 02. 계보와 관련 연구

## 1. 계보: 이 논문이 어디에 서는가

적은 스텝 생성은 **무엇을 학습 대상으로 삼는가**(순간 속도, 변위=flow map, 평균 속도)와 **일관성을 어디서 얻는가**(교사 증류, 학습 중 자기 일관성, 정답 장에서 유도한 항등식)로 나뉩니다. α-Flow는 평균 속도 계열(MeanFlow, `meanflow/`)의 목적 함수를 분해하고 **한 매개변수 α로 같은 가족 안에 Shortcut, MeanFlow, 이산·연속 일관성 훈련을 모두 넣은** 것이 기여입니다.

| 계열 | 대표 | 대상 | 일관성의 출처 | α-Flow와의 관계 |
|---|---|---|---|---|
| 순간 속도 | Flow Matching, rectified flow(`sd3_rectified_flow/`) | $v(z,t)$ | 없음(다스텝 적분) | $\alpha=1$이면 $L_{TFM}$(r 입력이 붙은 flow matching, 식 7) |
| 증류 | Progressive Distillation, DMD, ADD | 학생 | 교사 | 비교 대상 아님(처음부터 학습 계열과 다름) |
| 일관성 모델 | CM, iCT, ECT, sCT(식 2, 3) | $f(z_t,t)\to x$ | 학습 중 인접 시각 | 정리 1: $r\equiv0$, $z_0$ 매개화에서 이산 CT는 $L_{\alpha=\Delta t/t}$(가중 $1/(t\Delta t)$), 연속 CT는 $\alpha\to0$ |
| 두 시간 변수 | CTM, Shortcut(식 4), IMM | $u(z,r,t)$ | 학습 중 자기 일관성 | Shortcut은 $\alpha=\tfrac12$이고 $\tilde v=u_{\theta^-}(z_t,s,t)$ |
| 평균 속도 | **MeanFlow**(식 5) | $u(z,r,t)$ | 정답 장의 항등식 $u=v-(t-r)\frac{du}{dt}$ (JVP) | $\alpha\to0$ 극한(기울기 수준) |
| 혼합 | Consistency-FM, FACM, SplitMeanFlow, TiM | | 속도 일관성, 구간 분할 등 | 표 1에서 FACM과 직접 비교 |
| **α-Flow** | 이 논문 | $u(z,r,t)$ | $\alpha$ 커리큘럼으로 TFM → MeanFlow | 분해와 가족 정의 |

- **구성 요소별 출처:** 분해 식 6은 MeanFlow 식 5를 전개한 대수입니다(새 항등식이 아니라 관점의 전환). 이산 일관성 목표는 CT/Shortcut에서 왔습니다. 커리큘럼의 "FM 사전학습 후 일관성 학습"은 일관성 모델에서 확산 모델 초기화를 쓰는 관행(논문이 ECT, Geng 외 2025b를 인용, §4.2)과 같은 구조라고 논문이 인정합니다. 적응 가중은 MeanFlow 가중의 α 변형입니다. 새로운 것은 (i) $L_\alpha$로 한 가족으로 묶은 것, (ii) 커리큘럼을 MeanFlow에 적용해 경계 비율을 낮춘 것, (iii) 기울기 코사인 진단입니다.
- **같은 문제를 다룬 이후 연구(원문 미확인, 제목만):** reading_list가 가리키는 `Decoupled MeanFlow`(176)는 학습된 flow 모델을 구조 변경 없이 flow map으로 바꾸는 접근이라, α-Flow의 "FM 사전학습 → MeanFlow" 커리큘럼의 사후 변환 버전으로 볼 수 있습니다. 이 분석 시점에 `decoupled_meanflow/`는 아직 완성되지 않아 읽지 않았습니다. ICLR 2026 목록에는 MeanFlow 계열 논문이 여럿 있습니다(CMT, RMFlow, Mean Flow Policy ...; 제목만 확인).

## 2. 이 저장소·이웃 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `meanflow/` | 이 논문의 직접 선행. 식 6·8의 해석적 검산, 한 스텝 오일러가 평균 한 점이 되는 점, 목표 반복이 수축이 아닌 점, 시드 잡음 점검표. 이 분석의 `03` §1·§3이 같은 방법(닫힌 식 가우시안 장)으로 α-Flow의 분해와 기울기 코사인을 점검 |
| `sd3_rectified_flow/` | 로짓 정규 시간 표집(α-Flow의 $(r,t)$ 표집이 같은 로짓 정규(−0.4, 1.0)를 씀), flow matching의 기본 틀 |
| `csfm_flow_source/` | 같은 묶음의 flow 계열 검증. 표본 오차 점검 방식(시드 1개 가정 SD로 z 계산)을 공유 |
| `ddim/`, `ddpm/`, `classifier_free_guidance/` | CFG를 목표에 넣는 방식(식 $\tilde v=wv+\kappa u_c+(1-w-\kappa)u_\varnothing$)의 출처 맥락 |
| `dinov2/` | FDD(DINOv2 특징의 Fréchet 거리)의 특징 추출기 |

## 3. GitHub·자료 표

| 항목 | 값 (2026-12-26 `gh api` 확인) |
|---|---|
| 저장소 | `snap-research/alphaflow` (PyTorch) |
| 라이선스 | `LICENSE.txt`는 "Snap Inc. Non-Commercial License"(연구 목적 비상업, 재배포 시 라이선스 전문 유지). GitHub 표시는 NOASSERTION |
| 별 / 생성 / 마지막 push | 136 / 2025-10-22 / 2025-10-24 |
| 분석한 커밋 | `b0fef77d8bf16ac4257080c55542b3f6205a8d82` (2025-10-24), 클론 2.2 MB, 정적 읽기만 |
| 체크포인트 (HF `snap-research/alphaflow`, 라이선스 `other`) | B/2 계열 860.0 MB씩 4개(비CFG 2, CFG 2), XL/2 계열 3,041.9 MB씩 3개, SD-VAE `sd_vae_ft_ema.pt` 669.5 MB. 받지 않음 |
| 평가 | `scripts/generate.py`(시드 0–49,999, 시드별 `RandomState(s).choice(1000)` 클래스 → 무작위 클래스 방식), `scripts/evaluate.py`(FID, FDD, FCD) |
| 논문 README 표 | B/2 두 줄은 비CFG 절제 모델의 값(43.1/40.2)이고 "B/2-cfg" 줄과 링크가 뒤섞여 있음(`04` D8) |
