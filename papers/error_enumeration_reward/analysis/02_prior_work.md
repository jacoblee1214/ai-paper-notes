# 02. 계보와 관련 연구

## 1. 계보

| 단계 | 연구 | 이 논문과의 관계 |
|---|---|---|
| 검증 가능 보상 | GRPO(Shao et al. 2024), RLVR | 정답 검증기가 있는 영역. 이 논문의 "대조 영역" |
| 루브릭 보상 | RaR(Gunjal et al. 2025), Rubicon(Huang et al. 2025, 보상 앵커 루브릭), DR Tulu(Shao et al. 2026, 루브릭 진화), QA-LIGN(Dineen et al. 2025) | 참조 답에서 항목형 기준을 합성해 판정. 이 논문이 비교하는 기준선(RaR만 직접 비교) |
| 분해된 평가 | GenEval(조합 오류 개수), TIFA(질의응답 실패 개수) | "구조화된 위반을 세면 사람과 맞는다"의 선행. 이 논문은 이를 평가에서 학습 보상으로 옮김 |
| 흐름 모델 RL | Flow-GRPO(Liu et al. 2025), MixGRPO, DiffusionNFT, GRPO-Guard, SuperFlow, TreeGRPO | 최적화 쪽. 이 논문은 "보상 설계에 집중"하고 Flow-GRPO 계열 GRPO를 그대로 사용 |
| VLM 보상 | ImageReward, HPSv2(선호 학습 보상), UniWorld-V2/Edit-R1(로짓 기반 암묵 점수), CoCoEdit | IEC의 "암묵 점수 방출"과 구조가 비슷한 것은 UniWorld-V2(저자 언급) |
| 가상 착장 | VITON-HD, DressCode, CatVTON, IDM-VTON, OOTDiffusion, DiT-VTON(같은 저자), VTON-VLLM(가장 가까운 선행: 사람 검증 피드백으로 VLLM을 미세조정해 정렬) | 베이스라인 SFT 구조(DiT-VTON 토큰 연결)와 비교 기준선 |

## 2. 가까운 대안과 이 논문이 하지 않은 대조

- **학습된 보상 모델**(VTON-VLLM류): 한계 절에서 "우리는 학습 불필요"라며 비교하지 않음(§7).
- **그룹 보정만 한 Direct 또는 RaR**: 표에서 보정이 IEC에만 명시적으로 껐다 켜졌습니다(표 2 "IEC w/o GC"). Direct·RaR·EEC에 GC를 적용했는지는 부록 D.3이 "EEC에는 같은 보정"이라고만 쓰고, Direct·RaR는 서술이 없습니다(그림 13은 세 설계의 "calibrated reward"를 그림). 구성 요소 교란은 `03` §10.
- **축별 5점수 Direct**: Direct 프롬프트도 5축 점수를 출력하지만 학습에는 최상위 `reward`만 사용(부록 D.1). "축 분해 + 오류 지시 프롬프트" 대 "축 분해 + 평균"을 분리하는 절제는 없음.
- **RaR 루브릭 공유**: 루브릭은 (원천, 참조) 쌍에 대해 한 번 생성(부록 D.2)하므로 그룹 12개 후보가 공유할 수 있음. 논문의 "RaR 24회 대 IEC 12회"는 후보마다 루브릭을 새로 만드는 경우의 셈(`03` §8).

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 백본 | FLUX.1 Kontext-dev(12B 정류 흐름) + DiT-VTON 토큰 연결(Li et al. 2025b, 같은 저자 그룹) |
| RL | GRPO(Shao 2024), Flow-GRPO의 ODE→SDE 변환(부록 C.3) |
| 보상 기준선 | Direct(RaR 논문의 Direct-Likert 유사), RaR(Gunjal 2025) |
| 판정자 | GPT-5-mini(학습), GPT-5(평가), Qwen3.6-35B-A3B(교차 계열, 온도 0) |
| 그룹 보정 | 로버스트 z(median, MAD) + 로지스틱. 새롭다고 주장하지 않음(이름만 "group calibration") |
| 평가 | CEC: 공유 오류 풀(본문 §2.5). 풀 방식은 새 제안 |
| 데이터 | VITON-HD, DeepFashion(Kaggle 노트북 주소 인용), DressCode 학습 분할에서 MDressBench 구성 |

## 4. 이 저장소의 다른 분석과의 관계

각 폴더의 README 인용 카드를 읽고 정리했습니다.

| 폴더 | 관계 |
|---|---|
| [`rubric_artifacts/`](../../rubric_artifacts/) | 루브릭 문구가 판정을 끄는 문제(응답 없이 루브릭만으로 판정 예측). 이 논문의 RaR 루브릭은 문구 인공물이 두 곳에서 닿음: (1) 고정 일반 함정 8–12개가 모든 후보를 통과해 신호를 희석(부록 B.6), (2) 루브릭 판정은 항목별 이진 판정이라 항목 통과율 이질성의 영향을 받음 |
| [`rubric_judge_agentic/`](../../rubric_judge_agentic/) | 루브릭 항목 단위 LLM 판정자의 정확도(사람 조정 라벨 κ 0.808)를 잰 연구. 이 논문은 판정자 정확도를 사람 라벨로 재지 않음(훈련 보상 판정자 GPT-5-mini의 사람 검증 없음) |
| [`agentic_rubrics/`](../../agentic_rubrics/) | 같은 RaR 계열을 코드(SWE-Bench) 검증기로 쓴 연구. 거기서는 참조(GT 테스트) 없이 에이전트가 만든 루브릭이 검증기. 참조 없는 루브릭이 쓸모 있을 수 있다는 근거라, "참조 없으면 루브릭은 실패한다"는 이 논문의 일반 주장과 영역에 따라 다름 |
| [`reasoning_judges_posttrain/`](../../reasoning_judges_posttrain/) | 판정자 보상으로 학습한 정책이 판정자를 겨냥해 gold 점수가 무너지는 현상. 이 논문은 최대 60 스텝만 학습하고 gold(사람 평가)로 학습 중 보상 해킹을 재지 않음(RaR의 iter-40 이후 후퇴는 판정자 점수 기준) |
| [`postmesh/`](../../postmesh/) | 정답 없이 자기 샘플에서 규칙 보상을 만드는 같은 계열. 거기서는 보상 항과 평가 지표가 같은 정의여서 해킹 점검이 핵심, 여기서는 보상(GPT-5-mini 판정)과 평가(GPT-5 CEC·RaR·Direct 점수)가 같은 계열 판정이라는 점이 대응 |
| [`judge_reporting/`](../../judge_reporting/) | 판정자 통과율의 편향 보정(민감도·특이도). 이 논문은 판정자 오류율을 재지 않고 보고함 |
| [`reward_hacking_definition/`](../../reward_hacking_definition/) | 보상 해킹의 형식 정의. 이 논문의 B.5가 정성적으로 서술한 네 설계의 해킹 방식(RaR 질감 평활, Direct 채도 증가, IEC 배경 변경, EEC 불안정)이 그 정의의 사례가 되는지는 보상·진짜 목표를 정의해야 함 |
| [`hack_verifiable_envs/`](../../hack_verifiable_envs/), [`trace_reward_hacking/`](../../trace_reward_hacking/) | 검증 가능 환경의 해킹 자동 계수. 여기는 VTO에서 사람 사진 보상이라 해킹 계수는 질적 |
| [`llm_as_judge/`](../../llm_as_judge/) | 판정자 일치도(사람 대비)와 위치·이름 편향. 이 논문의 판정자는 비결정적 API로 비교 순서 편향 통제가 서술되지 않음 |
| [`fission_grpo/`](../../fission_grpo/), [`deepseek_r1/`](../../deepseek_r1/) | GRPO 기본 구조. 이 논문의 GRPO는 이미지 흐름 모델 위에서 K = 12 그룹 |


## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2603.05659 | CC BY 4.0 | v3 분석 |
| ECCV 페이지 | eccv.ecva.net/virtual/2026/poster/5549 | - | 스포트라이트 표기 확인(2026-12-24) |
| 공식 코드, MDressBench | 공개 없음 | - | abs 페이지, ECCV 페이지, 본문에서 주소 없음. 별·마지막 push 해당 없음 |
| FLUX.1 Kontext-dev (백본) | huggingface.co/black-forest-labs/FLUX.1-Kontext-dev | flux-1-dev-non-commercial-license(HF API, 마지막 수정 2026-11-19) | 가중치. 이 폴더는 받지 않음 |
| VITON-HD, DressCode, DeepFashion | 논문 인용 | 미확인(받지 않음) | 데이터 사용 약관은 재현 시 확인 |
