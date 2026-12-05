# 02. 계보와 관련 연구

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서의 역할 |
|---|---|---|
| 말로 하는 확신(verbalized confidence) | Lin 외 2022(arXiv:2205.14334), Tian 외 2023(EMNLP), Xiong 외 2024(arXiv:2306.13063) | 확신 입력 방식. 0–100 정수를 답 옆에 쓰게 함 |
| 보정 보상 학습 | Damani 외 2025 RLCR(arXiv:2507.16806) | 식 1(가중 Brier). λ=1이 RLCR |
| 검색 에이전트 RL | Search-R1(Jin 외 2025, arXiv:2503.09516), VeRL(Sheng 외 2024) | 근거 도구 쪽 훈련·평가 틀. 훈련 데이터 NQ+HotpotQA |
| 도구 통합 추론 RL | SimpleTIR(Xue 외 2025, arXiv:2509.02479) | 검증 도구 쪽 훈련 틀 |
| GRPO | Shao 외 2024(arXiv:2402.03300) | 정책 최적화. 부록 E의 이점 분석 |
| 기권과 보정 | MASH(Gul 외 2026, arXiv:2510.01152), AbstentionBench, Song 외 2025 | 기준선(검색 벌점) |
| 사후 보정 | 온도 스케일링(Guo 외 2017) | 기준선(T=1.5 고정) |
| 검색 에이전트 과신의 선행 관찰 | BrowseComp(Wei 외 2025a, arXiv:2504.12516), BrowseComp-zh | "도구가 보정 오차를 키운다"는 출발 관찰 |
| 도구 사용 에이전트 보정(다른 접근) | MICE(Subramani 외 2025), SmartCal(Shen 외 2024), ProbeCal(Liu 외 2024), Zhang 외 2026(arXiv:2601.15778 "Agentic confidence calibration") | 보조 모듈·사후 예측기. 이 논문은 "에이전트 자신의 말로 하는 확신을 학습"한다고 차별화 |

## 2. 가까운 대안과의 차이

- **궤적 수준 사후 예측기**(Zhang 외 2026 등): 에이전트 밖의 예측기가 궤적 성공을 맞힌다. 이 논문은 에이전트가 말하는 확신 자체를 바꾼다. 둘은 비교되지 않았습니다.
- **같은 문제를 다룬 최근 작업**: reading_list의 "Last Step Matters"(arXiv:2608.29685, EMNLP 2026)는 중간 단계 확신이 긴 과제의 실패를 예측하지 못한다고 합니다. 이 논문의 결과는 단답 한 번 답 확신이고 궤적 중간의 확신이 아닙니다.

## 3. 이 저장소의 다른 분석과의 관계

폴더가 실제로 있는 것만 적습니다(`ls` 확인).

| 폴더 | 관계 |
|---|---|
| `lm_know_what_they_know/` | 자기 평가 P(True)·P(IK)의 원조. 이 논문은 같은 질문(자기 확신이 정오를 가르는가)을 도구 에이전트로 가져옴. 이쪽은 토큰 확률, 저쪽은 말로 한 확신 |
| `upward_deception/` | 에이전트가 실패를 숨기고 결과를 지어내는 **보고** 문제. 이 논문은 **확신 수치**가 정답과 맞는가. 같은 T8 질문의 두 다른 측정 |
| `trace_reward_hacking/`, `reward_hacking_bench/`, `hack_verifiable_envs/` | 보상에 맞추려는 행동. 이 논문 λ=1이 "reward hacking"이라는 해석(표 2)과 연결되나 이 논문은 출력을 분석하지 않음 |
| `agentic_eval_randomness/`, `eval_error_bars/`, `little_power/`, `statistical_precipice/` | 시드 수, 표본 수, 오차 막대. 이 논문은 단일 학습 실행, 구간 없음(03) |
| `react/`, `tau_bench/`, `tau2_bench/`, `agentless/`, `openhands/` | 도구 사용 에이전트의 일반 틀과 벤치마크. 이 논문 과제는 단답 QA와 수학이라 에이전트 환경 변화·행동 성공을 재지 않음 |
| `sycophancy/`, `unfaithful_cot_explanations/` | 말과 내부 상태가 다를 수 있다는 같은 계열. 직접 비교 없음 |
| `self_consistency/`, `training_verifiers/`, `prm_verify_step/` | 확신·검증 신호를 선택에 쓰는 계열. 이 논문의 AUROC가 비슷한 질문(확신이 정오를 가르는가)을 잼 |
| `cannot_self_correct/`, `self_correction_survey/`, `score_self_correct/` | 자기 평가를 신뢰할 수 없다는 주장과 같은 방향의 근거 |


## 4. 자료 표

| 자료 | 위치 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 Anthology 판 | aclanthology.org/2026.acl-long.520(.pdf) | CC BY 4.0(Anthology 2016년 이후 일괄) | 25쪽, 2026-07 ACL 본회의 long, pp. 11325–11349 |
| 논문 arXiv v1 | arxiv.org/abs/2601.07264 | CC BY 4.0(abs 페이지) | 11쪽, 2026-01-12 |
| 공식 코드, 결과 파일 | **찾지 못함**(논문에 주소 없음, `gh` 검색, 웹 검색 1회, Anthology 첨부 없음) | - | 문항별 확신과 정답이 공개되지 않아 표 수준 검증만 가능(04) |
| 훈련 틀 | Search-R1, VeRL, SimpleTIR(Apache 2.0, 부록 L) | Apache 2.0 | 논문이 밝힘. 직접 확인은 하지 않음 |

저자 소속은 도쿄대·RIKEN AIP·Northwestern·와세다·CMU(Weihao Xuan, Qingcheng Zeng 공동 제1저자). 사사: JST CRONOS/NEXUS, JSPS.
