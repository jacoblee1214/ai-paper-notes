# 02. 계보와 관련 분석: Nemotron-Cascade

## 1. 계보

| 줄기 | 선행 | 이 논문이 가져온 것 / 바꾼 것 |
|---|---|---|
| 규칙 보상 RL로 긴 추론 | DeepSeek-R1(Guo 외 2025, arXiv:2501.12948) | GRPO + 검증 가능한 보상. R1은 도메인 프롬프트를 섞어 한 번에 학습하고 Cascade는 도메인별로 순서대로 학습한다(§1) |
| 수학 → 코드 이어 붙이기 | AceReason-Nemotron(Chen 외 2025) | 직접 선행. "수학 RL 뒤 코드 RL이 수학을 깎지 않는다"를 두 도메인에서 확인한 같은 그룹의 이전 연구(§1). 엄격한 on-policy, KL 제거, 길이 확장, 코드 보상의 가이드를 그대로 쓴다(§4.1.2, §4.5.2, §4.6) |
| GRPO 변형 | DAPO(Yu 외 2025), Dr. GRPO | 토큰 단위 손실과 동적 필터링(에폭 단위 변형)(§4.1.2, §4.5.2). KL 항 제거로 REINFORCE + 그룹 정규화 이점이 된다 |
| 통합 사고·비사고 모델 | Qwen3(Yang 외 2025), DeepSeek-V3.1, Llama-Nemotron | `/think`, `/no_think` 사용자 턴 플래그로 대화 중에도 전환(§3.1.2). 다른 점은 같은 프롬프트에 두 모드의 병렬 응답을 SFT에 쓰고 RLHF를 모드 반반으로 하는 것(§1, §6.1) |
| RLHF를 추론 모델에 | Ouyang 외 2022(InstructGPT), HelpSteer2·3, Bradley–Terry RM | 72B 스칼라 RM을 쓰고 수학·코드 프롬프트를 뺀 RLHF를 **첫 단계**로 둔다는 순서가 새로움(§4.3) |
| SWE-bench의 비에이전트 방법 | Agentless(Xia 외 2024) | 위치 찾기, 수리, 패치 검증의 3단계 틀과 재현 테스트 선택을 쓴다(§3.3, §7). 새로운 점은 RL 보상을 실행 없이 정답 패치 유사도로 주는 것 |
| 시험 시점 선택 | Tail-10(Fu 외 2025), 다수결 | IOI 후보 선택(§5.1), SWE best@k(§7.4) |
| 경쟁 코딩 평가 | LiveCodeBench, LiveCodeBench Pro | Elo는 LCB Pro의 대회 순위로 구한 값(부록 E) |

구성 요소별 출처를 정리하면 새 방법은 하나(도메인 순서를 일반 → 특수로 고정한 Cascade), 나머지는 AceReason-Nemotron과 공개 레시피의 결합입니다. 논문도 "scale up the cascaded paradigm"이라고 자기 위치를 적습니다(§1).

## 2. 가까운 대안과 이 논문이 비교하지 않은 것

- **혼합 도메인 RL**(DeepSeek-R1, Qwen3): 이 논문은 이들과 점수를 나란히 놓지만(표 1) 같은 기반, 같은 SFT, 같은 RL 예산에서 Cascade와 혼합을 비교하지 않습니다. 따라서 "Cascade가 낫다"는 지지되지 않고 "Cascade로도 이 수준이 나온다"만 지지됩니다.
- **모델 병합이나 전문가 증류로 도메인을 합치기**: 비교 없음.
- **단계 순서**: RLHF와 IF-RL을 뒤집은 실험은 "much worse"라는 문장만 있고(§4.4.2), 수학 RL을 RLHF 직후에 한 것은 "very similar"라는 문장만 있습니다(§4.5). 수치가 없습니다.

## 3. 공개 자료 표 (2026-12-24, 크기는 Hugging Face API의 파일 크기 합)

| 자료 | 라이선스 | 크기 | 비고 |
|---|---|---|---|
| 모델 `nvidia/Nemotron-Cascade-8B`, `-8B-Thinking`, `-14B-Thinking` | NVIDIA Open Model License | 가중치(받지 않음) | 마지막 수정 2026-01-01. 좋아요 74, 41, 115 |
| `nvidia/Nemotron-Cascade-8B-Intermediate-ckpts` | 같음 | 8B 통합 모델의 단계별 체크포인트 여러 개(받지 않음) | 단계별 평가를 재현할 수 있는 재료 |
| `nvidia/Qwen2.5-CascadeRL-RM-72B` | 같음 | 72B(받지 않음) | RLHF 보상 모델 |
| 데이터 `Nemotron-Cascade-RL-Math` | CC BY 4.0 | 6.5 MB | 수학 RL 프롬프트 |
| `-RL-RLHF` | CC BY 4.0 | 17.7 MB | RLHF 프롬프트 |
| `-RL-Instruction-Following` | ODC-BY | 24.1 MB | IF-RL |
| `-RL-SWE` | CC BY 4.0 | 31.3 GB | 받지 않음 |
| `-RM-Training` | CC BY 4.0 | 0.76 GB | 받지 않음 |
| `-SFT-Stage-1`, `-Stage-2`, `-SFT-SWE` | CC BY 4.0 | 111 GB, 185 GB, 6.8 GB | 받지 않음 |
| 코드 | 학습 코드 저장소 없음 | | NVIDIA-NeMo/Nemotron(Apache-2.0, 별 2,760, 마지막 push 2026-12-22, 커밋 `3342218`)은 레시피·쿡북 허브이고 저장소 경로에서 Cascade 학습 코드를 찾지 못했습니다(경로 이름 검색 기준, 파일 내용은 검색하지 않음) |

이 맥에서는 학습 데이터를 받지 않았습니다(작은 RL 데이터 세 개는 후속 점검 후보로 남겼습니다). 문항별 평가 결과는 공개돼 있지 않습니다.

## 4. 이 저장소의 관련 분석과의 관계

- `deepseek_r1/`(검증 모드): R1이 RL 학습 곡선과 벤치마크를 단일 실행으로 보고하고 AIME 2024를 개발 세트로 쓴 점(그 카드의 단서)이 Cascade와 같은 구조입니다. 차이는 R1이 규칙 보상만 쓰는 반면 Cascade는 RM과 규칙 보상을 순서로 이어 붙이는 것입니다.
- `fission_grpo/`(검증 모드): 같은 GRPO 계열이지만 도구 호출 회복이라는 다른 과제입니다. 문항별 결과가 없을 때 짝 비교를 "가능한 범위"로 내는 방식을 그 분석에서 썼고, 이 논문에서도 짝 상관 가정(`03` §2)으로 같은 처리를 했습니다.
- `ttc_scaling/`: 시험 시점 계산의 효과가 난이도에 달려 있다는 관점. Nemotron-Cascade의 IOI 라운드 생성, SWE best@k는 검증기 기반 후보 선택이라 같은 계열입니다.
- `agentless/`, `swebench_test_overfitting/`, `paichecker/`, `utboost/`, `swebench_illusion/`: 이 논문의 SWE 부분이 기대는 틀(Agentless)과 그 평가 오라클의 한계. 특히 생성 재현 테스트로 거른 패치의 상당수(`swebench_test_overfitting`의 21.8%)가 숨은 테스트에서 실패한다는 결과는 §7.4의 best@k 선택 단계에 그대로 적용되는 단서입니다.
- `reward_hacking_definition/`, `hack_verifiable_envs/`, `countdown_code/`, `reasoning_judges_posttrain/`, `rubric_artifacts/`: 대리 보상 최적화와 해킹. Cascade의 7B RM 길이 해킹(§6.2)과 SWE 보상(정답 패치 유사도, §4.7.2)이 이 틀의 사례입니다. 논문은 두 경우 모두 해킹을 직접 측정하지 않았습니다.
- `statistical_precipice/`, `eval_error_bars/`, `quantifying_variance/`, `little_power/`: 소수 실행과 작은 벤치마크에서 점추정만 보고하는 관행에 대한 처방. 이 논문의 표 2–8이 정확히 그 경우입니다(`03` §2).
- `kaplan_scaling/`: §4.2.2가 RM 규모에서 Kaplan 법칙이 성립한다고 주장합니다. 점 네 개(`03` §6).
