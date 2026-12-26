# 02. 선행 연구와 계보

## 1. 계보

1. **지식 증류와 온정책 증류.** Hinton 외(2015)의 소프트 라벨 증류 → 시퀀스 수준 증류(Kim & Rush 2016) → 학생 자신의 표본 위에서 교사 분포를 맞추는 GKD(Agarwal 외 2024, ICLR; 일반화 JSD, 온정책 비율 λ), 교사-학생 번갈아 표집 SKD(Xu 외 2024a), MiniLLM(Gu 외 2024, 역방향 KL), 그리고 Thinking Machines의 "On-policy distillation" 블로그(Lu & Lab 2025, 표집 토큰 역방향 KL을 보상으로 쓰는 정책경사). 이 논문의 식 6은 GKD의 목적과 같고 구현은 TRL의 GOLD 트레이너 위에 있습니다(공식 README). OPSD의 새 부분은 **교사를 별도 모델이 아니라 같은 모델에 정답 풀이를 문맥으로 준 것**입니다.
2. **자기 증류, 문맥 증류.** Snell 외(2022) "Learning by distilling context"는 같은 모델에 특권 문맥을 준 교사로 문맥 없는 학생을 SFT(오프폴리시, 이산 토큰). Qi 외(2025) "In-context editing"은 온폴리시 소프트 증류를 지식 편집에서 함. STaR(Zelikman 외 2022), ReST(Gulcehre 외 2023)는 정답으로 필터한 자기 생성 풀이에 SFT(하드 증류). 논문 §5가 이 계열과의 차이를 "온정책, 소프트, 추론 과제"로 적습니다.
3. **동시기 연구.** SDPO(Hübotter 외 2026, arXiv:2601.20802: 환경 피드백을 특권 정보로), SDFT(Shenfeld 외 2026, arXiv:2601.19897: 연속 학습). 논문이 인용만 했고 이 분석은 두 논문 본문을 읽지 않았습니다.
4. **후속 비판·변형.** (a) `../self_distilled_rlvr/`(arXiv:2604.03128, **이름만 비슷한 다른 논문**): OPSD의 목적이 교사만 특권 정보를 보기 때문에 θ와 무관한 상호정보량 항을 가져 ill-posed라고 주장하고, 교사 신호를 이점의 크기에만 쓰는 RLSD를 제안. 이 분석의 04 C6이 연결됩니다. (b) OP²SD(MBZUAI-reasoninglab/OP2SD 저장소): 교사의 특권 정보를 **같은 문항의 정답 풀이가 아니라 다른 문항의 풀이**로 바꿔도 OPSD와 같은 정확도 이득이 난다고 보고(저장소 README, 04 C3).
5. **RLVR 기준선 계보.** GRPO(Shao 외 2024) → DeepSeek-R1(`../deepseek_r1/`) → DAPO(`../dapo/`) → Dr. GRPO(`../dr_grpo/`), 엔트로피 붕괴(`../entropy_preserving_rl/`). 이 논문의 GRPO 기준선은 TRL의 `loss_type grpo`, `scale_rewards group`, KL 0(공식 스크립트)이며 DAPO식 클립 상향, 동적 표집, 토큰 단위 손실을 쓰지 않았습니다(04 D6).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| 온정책 표집 + 교사 분포 매칭 | GKD(Agarwal 외 2024), Lu & Lab(2025) | 교사를 같은 모델로 대체 |
| 일반화 JSD(β) | GKD | 순방향 KL을 최종 선택, β 규약은 04 D1 |
| 특권 정보를 문맥으로 주는 같은 모델 교사 | 문맥 증류(Snell 외 2022), SDPO·SDFT(동시기) | 추론 과제 + 온정책 |
| 정답 풀이를 이용한 감독 | SFT, STaR | 토큰 수준 소프트 신호 |
| 교사 고정(초기 정책) | 일반적 자기 훈련의 안정화 관행 | LoRA 어댑터 비활성화로 구현(04 D4) |
| 점별 KL 클리핑 | 이 논문 | τ 값 비공개(코드에만), 기울기 소거 효과(04 D2) |
| 평가 지표 Avg@k, 벤치마크 | Qwen3 보고서 설정 | 12표본, 사고 모드 |

## 3. 가까운 대안과의 관계

- **GRPO/RLVR:** 이 논문의 대조군. 신호가 이진 정답 보상인 반면 OPSD는 정답을 문맥으로 쓰고 **정답 검증을 하지 않습니다**(부록 A). 즉 OPSD의 학습 신호에는 "학생의 최종 답이 맞았는가"가 들어가지 않고, 교사가 정답 풀이를 본 분포로 학생을 끌어당길 뿐입니다.
- **SFT:** 같은 정답 풀이를 직접 모방. 이 논문의 SFT는 프롬프트까지 손실에 넣었고 풀이가 간결해 사고 모드 평가에서 길이가 짧아짐(저자 설명).
- **외부 교사 온정책 증류(GKD, MiniLLM, Qwen3 보고서의 강-약 증류):** 교사가 더 큰 모델이라 지식이 늘어남. OPSD는 **모델에 없던 지식이 들어오지 않으므로** 이득은 "이미 가진 능력의 끌어냄·형식 정렬"에 가깝다는 해석이 가능합니다(이 분석의 가설이며 OP²SD 결과가 이를 거들지만 직접 검증은 아님, 04 C3).
- **DAgger류 모방(Ross 외 2011):** 논문이 비유로 인용. 교사가 항상 같은 정책이 아니라 특권 정보가 있다는 점에서 로봇의 teacher-student(특권 정보 교사)와 구조가 같습니다.

## 4. 이 저장소·이웃 저장소 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../self_distilled_rlvr/` | 이름만 비슷한 다른 논문. OPSD를 비판 대상으로 삼고 RLSD를 제안. 이 분석의 단일 실행·체크포인트 선택 점검과 같은 틀 |
| `../dapo/`, `../dr_grpo/` | GRPO 기준선의 변종. 이 논문은 DAPO·Dr. GRPO의 보정이 없는 GRPO와 비교함 |
| `../entropy_preserving_rl/` | GRPO의 엔트로피 붕괴. 이 논문은 "보상 다양성 붕괴"를 그림 3 우측으로 보임(단위 불명, 03 §5) |
| `../negative_only_po/` | 음성 표본 중심 RLVR. 정답 검증 신호의 쓰임 비교 |
| `../deepseek_r1/` | R1 계열 증류 서술(강한 교사로 작은 모델 증류)과 구분됨 |
| `../kd_hinton/` | 소프트 라벨 증류의 원형. 식 6의 D가 이 계열 |
| `../dmd/`, `../progressive_distillation/` | 확산 모델 증류. 역방향 KL 구조(DMD) 대 순방향 KL(이 논문의 선택)의 대비를 볼 수 있음 |

## 5. GitHub·자료 표

| 항목 | 내용 |
|---|---|
| 공식 코드 | github.com/siyan-zhao/OPSD. 스타 749, 마지막 push 2026-12-15(2026-12-26 `gh api`), HEAD 79613d8(clone 372 KB, 실행 안 함) |
| 라이선스 | README에 Apache-2.0이라고 적혀 있으나 저장소 트리에 LICENSE 파일이 없고 GitHub가 라이선스를 인식하지 못함(이슈 #36 "License Unclear", 종료됨) |
| 구성 | `opsd_trainer.py`(TRL GOLD 기반), `data_collator.py`, `opsd_train.py`, `sft_train.py`, `grpo_train.py`, `eval/evaluate_math.py`, 모델별 `scripts/` |
| 학습 데이터 | HF `siyanzhao/Openthoughts_math_30k_opsd`(29,434행, parquet 2개 약 280 MB, 받지 않음). 열에 problem, solution, generated_token_count, correct 등 |
| 모델 | Qwen3-1.7B/4B/8B(저자 답변, 이슈 #28). 가중치는 받지 않음 |
| 학회 | ICML 2026 포스터(채택 "Accept (regular)"), PMLR v306 zhao26be, 쪽 162433, OpenReview Jpxfof0EaS |
| 블로그 | siyan-zhao.github.io/blog/2026/opsd/ (저장소 README가 가리킴, 읽지 않음) |
| 제3자 재평가 | MBZUAI-reasoninglab/OP2SD(README의 4 디코딩 시드 결과 표를 읽음, 04 C3) |
| 이슈 | 최근 30개를 읽음. #17: 4B 스크립트로 학습한 step 100 결과 73.06%를 논문의 76.4(peak)와 비교해 재현 문의(논문의 같은 칸 step 100 값은 73.6, 04 D10). 그 밖에 학습 세부(#25, #33), 사고 모드(#10, #16, #18, #19, #34), 패딩(#30, #37), GRPO peak 선택(#26), SFT 손실(#32), 포인트별 클리핑(#24) |
