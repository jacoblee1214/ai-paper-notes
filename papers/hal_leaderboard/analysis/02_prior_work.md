# 02. 선행 연구와 관계

## 1. 계보

| 갈래 | 대표 | HAL이 얹은 것 | 근거 |
|---|---|---|---|
| 언어 모델 평가 프레임워크 | HELM(Liang 외), lm-evaluation-harness(Biderman 외) | 에이전트는 환경을 오가며 도구를 쓰고 롤아웃당 수십만 토큰을 쓰므로, 텍스트 프롬프트 모델 하네스로는 부족하다는 주장 | §1, A1 |
| 에이전트 벤치마크 모음·리더보드 | AgentBench, AgentBoard, AgentGym, BrowserGym, Galileo, AISI Inspect | "교차 영역, 3차원(모델×스캐폴드×벤치마크), 로그 분석, 비용 비교, 병렬 오케스트레이션" 다섯 항목을 모두 가진다는 표(표 A1) | A1 |
| 평가 방법론 | Henderson 외(2018), Agarwal 외(2022, statistical precipice), Patterson 외(2024) | 같은 문제의식(다중 시드·구간)을 인용하지만 정작 HAL은 단일 실행(A3 1번) | A1, A3 |
| 에이전트 평가 비판 | Kapoor 외 *AI Agents That Matter*(2024, 같은 그룹) | 비용 병기·파레토를 9개 벤치마크로 확장 | §3 |
| 로그 분석 | Docent(Meng 외 2025), Cemri 외(MAST), Deshpande 외 | 루브릭 여섯 개와 대규모 적용 | §4.2 |

핵심 신규 기여는 **인프라와 대규모 단일 실행 결과의 공개**이며, 통계 방법이나 판정자 검증 방법은 새로 제안하지 않습니다.

## 2. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `agents_that_matter/` | 같은 그룹의 선행 논문. 비용·정확도 파레토, 단순 기준선, 홀드아웃을 요구한 것이 HAL §3의 설계 근거. 그쪽 분석에서 "과제 단위 짝 비교로 ±2%p 안에서만 같다"는 구간 폭을 보였는데, HAL은 같은 문제(구간 없음)를 더 큰 규모로 반복한다 |
| `agentic_eval_randomness/` | 동일 에이전트·동일 설정의 반복 실행에서 pass@1이 2.2–6.0%p 흔들림. HAL의 단일 실행 점추정이 이 폭 안의 차이를 순위로 쓰는 문제를 직접 겨냥 |
| `computer_use_precipice/` | 계층 부트스트랩과 Wilson으로 CUA 점수를 보고. HAL의 min-max 막대(실행 1회면 점)와 대비 |
| `hack_verifiable_envs/` | 보상 해킹을 결정적 사건 표시(파일 접근 등)로 측정. HAL의 지름길 탐지는 LLM 판정자(GPT-5)이고 해킹률을 보고하지 않음. 방법 대비 |
| `agentic_benchmark_checklist/` | 벤치마크 타당성 점검표. HAL이 발견한 TAU few-shot 누수, AssistantBench 지시 얽힘, CORE-Bench 환경 장벽이 이 점검표의 과제 타당성·결과 타당성 항목에 대응 |
| `tau_bench/`, `tau2_bench/` | HAL이 쓴 TAU-bench Airline 50과제와 τ² (HAL은 τ² 미사용을 한계로 적음) |
| `swe_bench/`, `swebench_illusion/` | HAL의 SWE-bench Verified Mini 50과제는 Verified의 하위 표본. 기억·테스트 약점 논의가 이 표본에도 적용 |
| `construct_validity/` | HAL이 벤치마크를 "높은 구성 타당도"로 골랐다고 쓴 근거(Zhu 외, 같은 계열). 근거는 §3 한 문장뿐 |
| `eval_error_bars/`, `little_power/` | HAL 리더보드 점수에 붙이면 되는 오차 막대·검정력 도구 |
| `leaderboard_hacking/` | 리더보드 순위 조작(선호 기반). HAL은 정답 기반이지만 순위 점추정의 불확실성 문제는 같다 |
| `benchmark_health_index/`, `evaluation_cards/` | 평가 보고 틀. HAL이 공개한 전사·비용은 이런 보고의 재료 |
| `trace_reward_hacking/` | 보상 해킹 탐지(추론 노력 곡선). HAL의 루브릭 탐지와 방법 대비 |


## 3. 이후 문헌 (논문 이후)

- **CORE-Bench 사례 연구.** HAL이 운영하는 CORE-Bench Hard에서 2025-12에 Claude Opus 4.5 + Claude Code가 자동 채점 77.78%, 수동 검증 후 95.5%로 보고됐고, 자동 채점기가 정답과 다르게 푼 정답을 오답 처리한 사례가 원인으로 서술됩니다(HAL 리더보드 페이지, 웹 검색 결과 요약). 같은 그룹이 후속 논문 *Life After Benchmark Saturation: A Case Study of CORE-Bench*(Nadgir, Kapoor 외, arXiv:2606.26158, 2026-06)에서 개선판 CORE-Bench v1.1과 분포 밖 세트(OOD)를 냈습니다. 이 논문은 읽지 않았고 제목·저자만 arXiv API로 확인했습니다. HAL 원 논문의 CORE-Bench Hard 수치(최고 51.1%)가 채점 방식에 민감함을 시사하는 후속 증거이지만, 후속 논문의 구체적 결론은 확인하지 못했습니다.
- **HAL 저장소 보관.** `hal-harness`는 보관 처리되었고 README가 "HAL 결과는 더 이상 이 하네스로 갱신되지 않는다. 현재 작업은 에이전트 **신뢰성**에 집중한다"고 적습니다(최신 커밋 2026-07-01). `reliability_eval/` 폴더는 일관성·견고성·예측 가능성·안전 네 차원의 지표를 구현합니다(정적으로만 읽음, 실행 안 함).
- 위 두 항목은 확인 정도가 다릅니다(리더보드 페이지 요약 1회, 저장소 README 직접 읽음).

## 4. 자료 표

| 자원 | 주소 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2510.11977 | arXiv 비독점 배포 라이선스 | PDF 12.4 MB (66쪽), v1 유일 |
| 하네스 | github.com/princeton-pli/hal-harness | 라이선스 파일 없음(GitHub API license null) | HEAD `16bb03e`, 저장소 4.4 MB(API), 얕은 clone 14 MB, 별 307, 마지막 push 2026-07-01, 보관됨 |
| 전사 | huggingface.co/datasets/agent-evals/hal_traces | 명시 없음(card license 비어 있음) | 381개 파일, 합계 113.1 GB, 가장 작은 비(非)슬림 zip 0.9 MB, 77개가 50 MB 이하. 암호화. **받지 않음** |
| 리더보드 | hal.cs.princeton.edu | - | 웹 |
| CORE-Bench v1.1 | HF `agent-evals/core-bench-v1.1-mainline`, `...-ood` | 확인 안 함 | 받지 않음 |

전사 zip은 파일명에 벤치마크·스캐폴드·모델·타임스탬프가 들어 있습니다. 벤치마크별 합계(GB): corebench 9.4, gaia 16.1, scicode 10.9, scienceagentbench 1.2, swebench 17.8, assistantbench 14.0, taubench 3.4, seeact 13.8, browser-use 2.5, usaco 15.3(colbench 8.7은 논문 밖). 가장 작은 zip(0.9 MB, CORE-Bench Generalist 한 실행)은 이 논문의 수치로 거슬러 갈 수 있는 유일한 소형 자료지만, 암호 해독(`hal-decrypt`)이 필요해 받지 않았습니다.
