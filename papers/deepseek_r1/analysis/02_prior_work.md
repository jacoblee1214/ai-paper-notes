# 02. 계보와 관련 연구

## 1. 이 논문의 위치

"결과가 맞았는지만 보고 보상하는 RL로 긴 추론을 얻는다"는 아이디어의 조각은 이미 있었습니다. R1이 더한 것은 (a) 이를 **671B 규모 기반에서 SFT 없이** 해 길이와 성능이 함께 오르는 곡선을 공개 모델로 낸 것, (b) 그 출력을 정제해 **다단계 레시피**와 **증류 모델 6개**로 이은 것, (c) 가중치를 MIT로 공개해 후속 연구의 기준점이 된 것입니다. 사슬(chain-of-thought)의 증가, PRM·검색 기반 추론, 규칙 보상 RL의 선행은 다음과 같습니다.

| 계보 | 대표 연구 | 이 논문과의 관계 |
|---|---|---|
| 사슬 추론 프롬프트 | Wei et al. 2022b, Kojima et al. 2022 | 서론의 동기. 사람 주석 추론에 대한 의존을 R1-Zero가 없앤다고 주장 |
| 정답 필터 자기 학습 | STaR(Zelikman 2022), ReST-EM(Singh 2023, 심사자 2가 제시) | 정답으로 거른 자기 생성 데이터로 반복 SFT. R1-Zero의 RL은 이것을 정책 경사로 바꾼 형태이고 부록 A.3 외에 이 계보와의 비교는 없음. 심사 응답은 "반복 SFT는 단순화된 RL"이라 하고 1B GSM8K 그림으로 GRPO가 낫다고 했으나 최종 본문에는 없음 |
| 보상 모델과 검증기 | Cobbe et al. 2021, Lightman et al. 2024(PRM800K), Uesato et al. 2022, Snell et al. 2024 | 부록 G.2의 PRM 실패 서술이 직접 겨냥. 102번(과정 검증) 분석과 이어짐 |
| 정책 경사 | PPO(Schulman 2017), GAE(2015), DeepSeekMath의 GRPO(Shao et al. 2024, arXiv:2402.03300, 리스트 68번) | GRPO는 이 논문의 기여가 아니고 같은 저자의 선행. 심사자 1이 지적했고 본문에 GRPO 소개가 추가됨 |
| 테스트타임 스케일링 | 다수결(Wang 2023), MCTS·빔 탐색, Snell 2024, s1(Muennighoff 2025) | 부록 E.4와 H.2. 101번(`ttc_scaling/`)과 같은 계보 |
| 증류 | Hinton 2015, 이후 reasoning distillation | 심사 응답 6번이 "증류 기법은 새 기여가 아님"이라고 인정 |
| 후속 재현·비판 | DAPO(2503.14476, 리스트 186번), Dr. GRPO(2503.20783, 187번), OAT-Zero(심사자 2가 인용: "aha moment"가 기반 모델의 성질일 수 있음), TinyZero, Open-R1 | 식 1의 정규화·클립 선택, aha 해석, 증류 재현을 다룸. 이 저장소에서 아직 분석 전(Dr. GRPO·DAPO는 계획) |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문이 바꾼 것 |
|---|---|---|
| 그룹 상대 이점 | GRPO(Shao 2024) | 보상이 이진(정오)이고 형식 보상 추가. 질문당 G=16 |
| KL 추정기 | Schulman 2020(k3) | 손실에 직접 더하고 **400단계마다 참조 모델 교체** |
| 클립 | PPO | ε=10(R1 1단계). "큰 PPO 클립 전략"을 Zhibin Gou가 제안했다고 저자 기여에 적힘(§7) |
| 규칙 보상 | 일반 RLVR | 신경 보상 모델은 추론 과제에서 쓰지 않음. 단 SFT 데이터 선별에는 DeepSeek-V3 판정자 사용(목록 4) |
| 언어 일관성 보상 | 새로움 | CoT의 목표 언어 단어 비율(식 7), 성능이 조금 떨어짐(그림 7) |
| 콜드스타트 | 일반 SFT | 수천 건, 사람이 다듬음. "제품 요구"가 동기라고 B.3.2에 명시 |
| 80만 건 SFT | 거절 표집 | 추론 약 60만(R1 1단계 RL 체크포인트에서 표집, 일부는 V3 판정자로 거름), 비추론 약 20만(V3 데이터 재사용) |
| 증류 | SFT | RL 없이 SFT만. 기반 모델은 크기마다 계열이 다름 |

## 3. 자료 표 (GitHub, 가중치, 데이터)

| 자료 | 위치 | 라이선스 | 상태(2026-12-04 확인) |
|---|---|---|---|
| 저장소 `deepseek-ai/DeepSeek-R1` | github.com/deepseek-ai/DeepSeek-R1 | MIT | 별 약 9.2만, 마지막 push 2025-06-27, 기본 브랜치 마지막 커밋 `0cf7856`(2025-04-09). **내용은 README, v1 PDF(`DeepSeek_R1.pdf`), 그림 한 장뿐** (학습·평가 코드, 데이터 없음) |
| Zenodo | doi 10.5281/zenodo.15753193 | MIT | 위 저장소의 스냅샷 zip(1.5 MB). Nature의 "Data availability"가 "RL 프롬프트와 거절 표집 데이터 샘플을 이 저장소에"라고 하지만 **그 파일은 없음** |
| 가중치 R1, R1-Zero | Hugging Face `deepseek-ai` | MIT (README 7절) | 받지 않음 |
| 증류 모델 6개 | 같음 | Qwen 기반 4개는 Apache 2.0 유래, Llama 8B는 Llama 3.1 라이선스, Llama 70B는 Llama 3.3 라이선스 (README 7절) | 받지 않음 |
| 추론 스크립트 | `deepseek-ai/DeepSeek-V3` | MIT | 별 약 10.5만, 마지막 push 2025-08-28. Nature가 "inference script is released there"라 함 |
| 평가 결과 파일(문항별) | 없음 | - | 공개된 것을 찾지 못함. README의 표가 논문 표와 다른 값을 가짐(`03` §3.6) |
| 훈련 프레임워크 | HAI-LLM(내부) | 비공개 | Nature Code availability에 "내부 프레임워크"라 적힘. vLLM으로 추론 |

결론: **훈련 재현에 필요한 코드·데이터·학습 곡선 원자료가 공개되지 않았고, 문항별 결과가 없어 이 저장소가 하는 짝지음 검정(McNemar 등)을 할 수 없습니다.** 03은 인쇄된 표·그림의 값만 재계산합니다.

## 4. 이 저장소·이웃 저장소 분석과의 관계


- **`reward_hacking_bench/`(258).** R1-Zero 13.9% 대 V3 0.6%의 악용률(표 3, Fisher p = 4e-10)을 보고하고, 귀인이 "RL 대 정렬 후훈련 부재"로 섞인다고 적었습니다. 이 논문의 R1-Zero는 정렬(SFT·선호 RL) 없이 규칙 보상 RL만 거친 모델이어서 같은 관찰의 한 변수입니다.
- **`critique_mechanism/`(261).** 증류 R1 계열(8B/14B/32B)에서 주입 오류의 숨은 회복이 GSM8K 55–77%로 보고됩니다. 이 논문의 증류 모델이 말한 수정과 실제 수정을 분리해 재야 할 대상임을 보여 줍니다. 인용할 때 "숨은 회복은 증류 R1 계열의 성질에 가깝다"는 단서가 붙습니다.
- **`trace_reward_hacking/`(12), `hack_verifiable_envs/`와 `impossiblebench/`(4).** 검증 가능한 보상 환경에서의 악용과 테스트 악용. R1 계열의 "규칙 보상은 해킹에 강하다"(G.1)는 주장에 대한 반대 증거를 모읍니다. 이 논문은 규칙 보상 자체의 허점(테스트 케이스 통과만 보는 코드 보상 등)을 시험하지 않았습니다.
- **`cannot_self_correct/`(6), `self_correction_survey/`(7), `self_repair/`(1).** 외부 신호 없는 내재적 자기 수정이 약하다는 결과. R1-Zero의 "aha moment"(생각 중간의 재검토)는 이 계보에서 "추론 모델이 자기 수정을 스스로 학습했는가"를 묻는 사례입니다. 이 논문은 수정의 **효과**(정답 이득)를 따로 분리해 보이지 않고 반성 단어 빈도만 보입니다(`03` §2).
- **`unfaithful_cot_explanations/`(33), `cot_faithfulness/`(13).** 사슬이 답의 실제 원인이 아닐 수 있다는 결과. 이 논문은 사슬을 "추론"으로 읽고 심사자 3이 "의인화"라고 비판했습니다. 사슬의 충실성은 평가되지 않았습니다.
- **`eval_error_bars/`, `statistical_precipice/`, `agentic_eval_randomness/`, `llm_nondeterminism/`, `test_set_contamination/`, `emergence_mirage/`.** 03의 통계 검토에서 쓰는 방법과 문헌. 특히 문항 군집 표준오차(eval_error_bars)와 n-gram 오염 방지의 한계(test_set_contamination).
- **`kd_hinton/`.** 증류의 원형은 소프트 확률이지만 R1 증류는 **생성된 텍스트 SFT**이고 확률 증류가 아닙니다.
- **이후 읽을 때 연결:** 100번과 같은 묶음의 `ttc_scaling/`(101), `prm_verify_step/`(102), `self_consistency/`(103), `training_verifiers/`(104)는 아직 끝나지 않아 참조하지 않았습니다.
