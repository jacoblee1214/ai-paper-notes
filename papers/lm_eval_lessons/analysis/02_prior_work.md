# 02. 계보와 관련 분석

## 1. 계보

| 시기 | 선행 | 이 논문과의 관계 |
|---|---|---|
| 2020 | Brown et al. (GPT-3): 퓨샷 로그우도 객관식 평가의 부록 | 논문은 "오늘의 관행이 이 부록에서 갈라졌다"고 봄(§3.1) |
| 2020 | Gao et al. The Pile: BPB, 비중첩 창 | 부록 B.3의 식 3, 비중첩 창을 이어받음 |
| 2020 | Card et al. With little power comes great responsibility | 검정력·표본 크기. 이 저장소 `little_power/` |
| 2021 | Dehghani et al. Benchmark Lottery | §4.1의 틀 |
| 2021 | Marie et al.(MT 메타 평가) | "유의성 검정이 드물다"의 근거(MT 분야, LM 아님) |
| 2022 | Webson & Pavlick, Lu et al., Min et al. | 프롬프트·예시 민감도의 선행 |
| 2023 | Sclar et al., Weber et al., Alzahrani et al.(리더보드 민감도), Mizrahi et al.(다중 프롬프트) | 표 1의 방향을 이미 보인 연구들. 논문은 이를 인용해 일반화 |
| 2023 | Fourrier et al. (HF 블로그): MMLU 구현 3종 점수 차 | §3.1의 핵심 2차 근거. 이 저장소는 열어 보지 않음 |
| 2024 | Gu et al. OLMES | 같은 방향의 표준화 제안. 논문이 "일관된 결과"라 인용(§3.1) |
| 2024 | Lukošiūtė 블로그: GPQA 단일 실행 대 10회 실행 | 그림 2의 원천 |
| 2024-11 | Miller, Adding Error Bars to Evals | 평가 통계의 정식 처리. 이 저장소 `eval_error_bars/` |
| 2024-06 | Quantifying Variance in Evaluation Benchmarks | 시드 분산 실측. 이 저장소 `quantifying_variance/` |

이 논문은 새 결과보다 **"흩어진 민속 지식의 문서화"**가 기여이고, 후속 연구들(`eval_error_bars`, `quantifying_variance`, `signal_and_noise`)이 권고 중 "분산 보고"를 정량화합니다.

## 2. 이 저장소의 관련 분석과의 관계 (README 인용 카드로 확인)

| 폴더 | 관계 |
|---|---|
| `eval_error_bars/` | 이 논문 §4.2·4.3의 "통계 분석을 하자"를 정식 방법(CLT 표준오차, 군집, 짝지은 차이, 검정력)으로 구체화. 이 논문의 "기본 부트스트랩 SE"는 코드상 정확히는 닫힌 식 SE(`04` D1) |
| `quantifying_variance/` | 시드 분산을 실측. 이 논문의 그림 2(실행 간 변동)에 대응하는 실측 참고표 |
| `signal_and_noise/` | 벤치마크의 신호 대 잡음. 이 논문의 "작은 규모 결정" 문제를 정량화 |
| `little_power/` | §4.1의 "작은 개선은 재표집에 씻긴다"의 검정력 틀 |
| `construct_validity/` | §4.1 "벤치마크가 무엇을 재는가"의 체계적 검토판. 이 논문은 타당도를 부록 F에서 "길게 논하지 않음"으로 미룸 |
| `evaluation_cards/` | §3.2 "보고 표준을 만들자"의 구체적 시도(보고 틀) |
| `llm_nondeterminism/` | 이 논문이 다루지 않는 "결정적 설정에서도 출력이 달라짐". 그림 2의 "실행 간 변동" 해석에 필요 |
| `agentic_benchmark_checklist/` | 에이전트 벤치마크의 점검표. 이 논문의 점검표(부록 D)는 LM 정적 평가용 |
| `leaderboard_illusion/` | §4.1 Benchmark Lottery의 리더보드 쪽 정량 증거 |
| `llm_as_judge/`, `llm_not_fair_evaluators/` | §2.1 "모델 기반 채점도 결함"의 근거 논문들 |

## 3. 자료 표

| 자료 | 값 | 확인 |
|---|---|---|
| lm-evaluation-harness | MIT, 별 14,693, 포크 3,950, 2020-08 생성, 마지막 push 2026-12-16, 크기 36 MB(clone 79 MB), 열린 이슈 1,538 | `gh api` 2026-12-18 |
| 분석 커밋 | `3f99f338284b4797f9d46768fc399065da887815`(HEAD, 2026-12-16), 논문 실험 판 v0.4.2 `4600d6bf…` | `repo/`, 정적으로만 읽음 |
| 인용 BibTeX(하니스) | CITATION.bib: Gao et al. 2023, Zenodo v0.4.0 | 저장소 |
| 논문 PDF | 988 KB(v1), 1.1 MB(v3) | 25 MB 미만이라 커밋 |
