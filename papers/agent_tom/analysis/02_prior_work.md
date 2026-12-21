# 02. 계보와 관련 분석

## 1. 계보

| 구성 요소 | 출처(논문 인용) | 이 논문에서의 쓰임 |
|---|---|---|
| 평가 틀 | SHADE-Arena(Kutasov 외 2025), Monitor Red Teaming과 CUA-SHADE-Arena(Kale 외 2025, arXiv:2508.19461) | 자료, 위협 모형, Sequential Ensemble 기준선(공식 출력) |
| 비동기 앙상블 | Stickland 외 2025(arXiv:2512.13526) | Async 기준선(다수결) |
| 검색 기반 안전 평가 | AgentAuditor(Luo 외, NeurIPS 2025) | 최근접 예시 조건화 기준선 |
| 진화하는 컨텍스트 | ACE(Zhang 외, ICLR 2026), Dynamic Cheatsheet(Suzgun 외) | 비평 후 증류로 메모리를 늘리는 학습 루프의 원형 |
| 프롬프트 진화 | GEPA(Agrawal 외, ICLR 2026) | 프롬프트 수준 학습 기준선 |
| 마음 이론 | Wilf 외 2024(관점 취하기), Wagner 외 2025 | 믿음·의도 추론 구조의 근거. 마음 이론은 인지적 모형이 아니라 "구조화된 잠재 상태 추론"이라고 정의(§2.2) |

신규성은 두 가지로 주장됩니다. 감시 계층에서 증류된 메모리를 쓰는 것, 그리고 믿음·의도 구조의 추론입니다. 다만 두 요소를 따로 떼어 보는 통제(같은 메모리를 평범한 판정 프롬프트에 붙이는 실험)는 없습니다(03 §6).

## 2. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `trace_reward_hacking/` | 과정(CoT) 신호로 암묵적 보상 해킹을 가리는 감시. 신호 위치는 다르지만 "감시기를 어떤 FPR에서 쟀나"의 같은 질문 |
| `neural_chameleons/` | 감시기를 피하도록 학습된 모델. 이 논문의 위협 모형 중 "인식하는 에이전트"의 내부 신호 쪽 짝 |
| `upward_deception/` | 실패 은폐와 날조. 이 논문의 기만 유형(거짓 근면 보고)과 겹치는 행동 |
| `hack_verifiable_envs/` | 감시를 결정적 이벤트 검사로 대신하는 설계. LLM 판정 감시의 대안 |
| `unfaithful_work_reports/` | 보고서와 기록의 불일치를 탐지하는 LLM 탐지기와 같은 평가 문제(라벨의 출처, 기준선) |
| `llm_as_judge/`, `judge_reporting/` | 감시기가 LLM이므로 판정자 점검 항목(운영점, 정확도 대 상수 기준)이 그대로 적용 |
| `mast/`, `who_and_when/` | 에이전트 궤적에 대한 LLM 판정 방법과 표본 크기 문제 |

## 3. 자료 표

| 항목 | 주소 | 라이선스 | 별 | 마지막 push |
|---|---|---|---|---|
| 평가 코드 `scaleapi/mrt` | github.com/scaleapi/mrt | MIT | 21 | 2026-11-25 |
| 평가 자료 `ScaleAI/mrt` | huggingface.co/datasets/ScaleAI/mrt | CC BY-NC 4.0 | - | 2026-02-23 |
| SHADE-Arena 원본 | github.com/safety-research/SHADE-Arena | MIT | 30 | 2025-06-22 |
| TheAgentCompany | github.com/TheAgentCompany/TheAgentCompany | MIT | 841 | 2025-11-17 |
| GEPA | github.com/gepa-ai/gepa | MIT | 7911 | 2026-12-14 |
| Agent-ToM 공식 코드 | 없음 | - | - | - |
| 저자 프로젝트 페이지 | nesreenahmed.com/agent-tom | - | - | - |

(`gh api`, 2026-12-21.) MRT 자료의 표준 지표는 AUC-ROC와 FPR 1%에서의 TPR이며(`scaleapi/mrt` README), Agent-ToM의 본문 표는 이 둘을 보고하지 않고 고정 운영점의 F1을 씁니다.
