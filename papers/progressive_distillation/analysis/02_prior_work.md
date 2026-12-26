# 02. 계보와 관련 연구: Progressive Distillation (arXiv:2202.00512)

이후 연구는 arXiv 초록(API로 받음, 2026-12-26) 수준에서만 읽었습니다. 본문을 읽지 않았으므로 "무엇을 주장한다"까지만 쓰고 수치는 옮기지 않았습니다.

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 논문에서의 위치 |
|---|---|---|
| 확산 모델 학습(잡음 예측, 이산 시간) | Sohl-Dickstein 외 2015, Ho 외 2020(DDPM) | §2, 알고리즘 1 |
| 결정적 표집기 DDIM | Song, Meng & Ermon 2021a | §2 식 7–8, 증류 대상 |
| 확률 흐름 ODE, 점수 기반 틀 | Song 외 2021c(Score SDE) | §2 식 6, 부록 A |
| 로그 SNR λ 표기, VP 과정의 일반성 | Kingma 외 2021(VDM, arXiv:2107.00630) | §2, §4 |
| 코사인 일정 | Nichol & Dhariwal 2021 | §4, §5 |
| U-Net 구조 | Dhariwal & Nichol 2021(BigGAN식 업·다운샘플) | §5, 부록 E |
| 지식 증류의 일반 아이디어 | Hinton 외 2015 (`../kd_hinton/`) | 직접 인용 없음 |
| 확산 표집기 증류의 선행 | Luhman & Luhman 2021(arXiv:2101.02388): DDIM 교사를 1스텝 학생으로 증류. 논문 §6은 교사를 전체 스텝으로 돌려 만든 큰 데이터셋이 필요하다고 서술 | §6 |
| 스텝 수 줄이기·일정 조정 | Nichol & Dhariwal 2021(respacing), Kong & Ping 2021(FastDPM), Watson 외 2021, San-Roman 외 2021 | §6, 표 2 |
| **새로운 것** | (a) 반복 반감 증류와 목표 x̃(식 43), (b) v 매개화와 (x, ε) 합성, (c) 절단 SNR·SNR+1 가중 | §3, §4 |

계보는 **Sohl-Dickstein(2015) → DDPM(`../ddpm/`) → DDIM(`../ddim/`) → Score SDE(`../score_sde/`)** 위에서 "표집기를 모델로 흡수한다"는 방향의 첫 마디입니다. `../ddim/`의 닫힌 식 토이에서 DDIM 이산화 오차는 스텝 수 S에 대해 S^-0.86으로 줄었습니다(그 분석 `03` §2.2). 이 논문이 교사를 1024–8192스텝으로 잡는 것과 같은 맥락이지만, 논문이 이유를 적은 것은 아닙니다.

## 2. 이후 연구가 바꾼 것 (arXiv 초록 수준)

| 방향 | 논문 | 초록이 말하는 것 | PD와의 관계 |
|---|---|---|---|
| PD를 실제 시스템에 | Imagen Video (arXiv:2210.02303) | 영상 모델에 v 매개화를 고르고 "classifier-free guidance와 함께 progressive distillation을 적용"해 빠른 표집 | v 매개화와 PD의 실용 채택 |
| 가이던스 증류 | On Distillation of Guided Diffusion Models (arXiv:2210.03142) | CFG 모델의 조건·무조건 출력의 조합을 한 모델로 먼저 맞추고, 그 모델을 점진적으로 적은 스텝으로 증류 | 가이던스 모델에 PD를 쓰려면 앞 단계가 필요 |
| PD에 적대 손실 | SDXL-Lightning (arXiv:2402.13929) | 점진적 증류와 적대 증류를 결합해 "품질과 모드 커버리지의 균형" | 순수 PD의 1–2스텝 한계를 보강 |
| 일관성 증류·모델 | Consistency Models (arXiv:2303.01469), CTM (arXiv:2310.02279), LCM (arXiv:2310.04378) | 노이즈에서 데이터로 직접 가는 일관성 함수. CM은 "기존 증류 기법보다 1–2스텝에서 낫다"고 주장 | PD와 달리 반복 반감이 아닌 일관성 조건. CTM은 시각 임의 이동 |
| 분포 일치·적대 | DMD (arXiv:2311.18828, 이 저장소 다음 분석 대상), DMD2 (arXiv:2405.14867), ADD (arXiv:2311.17042) | 궤적이 아닌 분포를 맞추는 1스텝 증류 | PD의 "결정적 교사 궤적 보존"과 대비 |
| 다단계 모멘트 일치 | Multistep Distillation via Moment Matching (arXiv:2406.04103) | 1스텝 방법을 다단계로 확장, 최대 8스텝 증류 모델이 교사를 능가한다고 주장 | PD의 4–8스텝 영역과 직접 경쟁 |
| 경로 곧게 | Rectified Flow (arXiv:2209.03003), InstaFlow (arXiv:2309.06380) | reflow로 궤적을 곧게 한 뒤 증류. InstaFlow 초록은 이전 증류가 "기능하는 1스텝 모델을 못 냈다"고 서술 | 증류 이전에 교사 궤적의 곡률을 줄이는 접근 |
| 매개화·일정의 정정 | Common Diffusion Noise Schedules Are Flawed (arXiv:2305.08891) | 마지막 스텝의 SNR이 0이 아니고 샘플러가 마지막 스텝에서 시작하지 않는 것이 문제. 영 SNR 일정과 v 예측을 제안 | 논문 §3의 "α_1 = 0 격자"와 §4의 v 예측을 같은 방향으로 재확인 |
| 로봇 정책 | Consistency Policy (arXiv:2405.07503) | Diffusion Policy에서 일관성 증류로 빠른 추론 | 로봇 쪽 계승은 PD가 아니라 일관성 계열이 대표 |

(`../ddim/`, `../ddpm/`, `../classifier_free_guidance/`, `../meanflow/`, `../alphaflow/`, `../decoupled_meanflow/`, `../sd3_rectified_flow/`는 같은 저장소의 분석입니다. 아래 3절.)

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../ddim/` | PD의 교사 표집기. DDIM의 결정성과 PF-ODE 오일러 대비 정확성(분석 §2.4)이 "증류 가능성"의 전제 |
| `../ddpm/` | 학습 목표와 가중(SNR 가중이 ε-MSE)의 출처. PD §4가 이 가중을 저 SNR에서 고칩니다 |
| `../score_sde/` | 확률 흐름 ODE와 점수의 관계(부록 A의 출발점) |
| `../classifier_free_guidance/` | PD가 다루지 않은 가이던스. 후속 가이던스 증류(2절)와 연결 |
| `../kd_hinton/` | 증류의 일반 틀. PD는 교사 출력이 아니라 교사 **표집 궤적의 두 스텝**을 목표로 삼는다는 점이 다름 |
| `../meanflow/`, `../alphaflow/`, `../decoupled_meanflow/` | 한 스텝·적은 스텝 생성을 증류 없이 또는 학습된 flow에서 얻는 쪽. 비교용으로 PD의 "교사 N스텝을 학생이 흡수" 방식과 대비 |
| `../sd3_rectified_flow/` | 곧은 경로. reflow 이후 증류(2절)와 같은 계열 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 기록 |
|---|---|---|---|
| 논문 | https://arxiv.org/abs/2202.00512 (v2) | arXiv 비독점 배포 라이선스(CC BY 아님) | PDF 3.5 MB |
| 학회 | ICLR 2022 스포트라이트, OpenReview `TIdIXIpzhoI` | - | iclr.cc 공식 목록 2026-12-26 |
| 공식 코드 | https://github.com/google-research/google-research/tree/master/diffusion_distillation | 저장소 Apache-2.0 | 큰 저장소(별 39,921, 마지막 push 2026-12-21). 이 폴더의 마지막 커밋 `adb2c53`(2026-07-22). 파일 `dpm.py`, `model.py`, `schedules.py`, `utils.py`, `checkpoints.py`와 config 4쌍을 `gh api`로 받아 `repo/`에서 정적으로 읽음(실행 안 함) |
| 체크포인트 | config 주석이 가리키는 `gs://gresearch/diffusion-distillation/...` | 미확인 | config에 "checkpoints to be released later"라고 적혀 있고, 실제 존재 여부와 크기는 확인하지 않음(받지 않음) |
| 데이터 | CIFAR-10, ImageNet 64×64, LSUN | 각 데이터셋 약관 | 받지 않음 |

학습 스크립트(`train.py` 같은 메인 루프)는 `diffusion_distillation/` 폴더 목록에 없고 Colab 노트북(`diffusion_distillation.ipynb`, 336 KB)이 있습니다. 목록에서 확인한 파일만 대조했습니다(`04` 코드 대조).
