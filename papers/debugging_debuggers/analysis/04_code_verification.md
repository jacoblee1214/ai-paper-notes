# 04. 논문 대 공개 코드 대조 (D1–D10)

대상은 논문 §8의 익명 저장소 `https://anonymous.4open.science/r/6114a1c7`입니다. 익명 미러라 커밋 해시가 없어 2026-12-06에 받은 ZIP의 SHA-256 앞 16자리(`20fe06548a3c73e2`, 32,489,197바이트, 풀면 195 MB, 1,540개 파일)로 판본을 기록합니다. ZIP은 `repo/`(gitignore)에 풀어 **정적으로만 읽었고** 실행, 설치, 모델 호출은 하지 않았습니다. 익명 사이트는 개별 파일 요청에 속도 제한을 걸어(HTTP 429) 안내대로 ZIP 일괄 내려받기를 썼습니다.

## 1. 저장소 구성

| 경로 | 내용 | 규모 |
|---|---|---|
| `probe/probe/` | PROBE 핵심 패키지(`detectors/`, `reporting/`, `ops/`, `live/`, `otel/`, `rca/`, `utils/rca_prompts.txt`) | 46개 .py, 7,943줄 |
| `mini-swe-agent/` | mini-SWE-agent 사본(MIT) + `run/benchmarks/probe_iter2.py`(1,789줄) | SWE-bench 통합 |
| `AIOpsLab/` | Microsoft AIOpsLab 사본(MIT) + `clients/client_iter_feedback.py`(645줄) | AIOps 통합 |
| `EnterpriseOps-Gym/` | 벤치마크 사본 + `benchmark/executor.py`의 피드백 반복 | 기업 워크플로 통합 |
| 사례 | 벤치마크당 성공 회복 1건(`examples/iter2_true_case.json` 셋, django__django-13321, k8s_target_port-misconfig-mitigation-1, `task_20260106_...`) | 케이스별 결과 파일은 이것뿐 |

## 2. 일치하는 부분

- **텔레메트리 탐지기.** 지표의 MAD 기반 로버스트 z(`metric_detector.py`의 `_mad`, `_robust_z`), Isolation Forest(`_try_isolation_forest_scores`, 윈도 12개 미만이면 사용 안 함), 순서 모형의 놀람 점수(`sequence_detector.py`)가 있습니다. 논문 §3.3.1의 서술과 맞습니다.
- **구조화 진단의 필드.** LLM 프롬프트(`utils/rca_prompts.txt`)의 JSON 출력이 `primary_cause`, `failure_anchor{summary, tool, file, line_hint, evidence}`, `behavioral_mistake`, `evidence_summary`, `uncertainty`, `agent_hints`, `confidence`를 요구합니다. 논문 §3.3.3, 그림 3과 같은 틀입니다. "앵커 우선" 지시(결과 증거에서 앵커를 먼저 찾을 것)와 "증거 없는 원인 금지"도 프롬프트에 있습니다.
- **인프라 지배 진단의 분기.** `guidance.py`가 `primary_cause`에 timeout, connection, oom, runtime, infra, docker, container 등이 있으면 모드를 "infra"로 두고 교정 지침을 만들지 않습니다(논문 §3.4 실행 가능성 필터의 범위 검사).
- **측면 채널.** 에이전트 도구와 평가기를 바꾸지 않고 계측을 감싸는 구조(`ops/session.py`, 벤치마크별 래퍼)는 서술과 같습니다.

## 3. 차이 D1–D10

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | §3.4 "결정적 검증·주입 층": 근거 검사가 진단의 주 원인·앵커가 구조화 증거로 거슬러 올라가는지, 지지되지 않은 경로·개체를 대상에서 뺌 | `reporting/guidance.py`의 `assess_guidance_actionability`는 (a) RCA 결과가 비었는지, (b) `primary_cause`에 인프라 단어가 있는지, (c) 힌트가 있는지만 봅니다. 증거로 거슬러 올라가는 검사는 코드에 없고, "근거 검사"는 LLM 프롬프트의 "Grounding check: 힌트의 도구·자원 용어가 제공된 증거에 있는지 확인"이라는 지시문에만 있습니다(`rca_prompts.txt` 90행). 후처리 `_sanitize_rca_output_tools`(`reporting/rca.py`)는 내부 도구 이름(`litellm.completion`, `subprocess.run` 등)을 일반 문구로 바꾸고 증거에 없는 도구 이름을 지울 뿐입니다 | 관문의 "근거 있는 지침만 통과"는 코드로 강제되지 않고 LLM의 자기 점검에 맡겨진 것으로 보입니다. 지침의 대부분이 LLM 출력 그대로 주입됩니다 |
| D2 | §3.4 지침이 **대상, 연산, 검증 신호, 경계 조건** 네 요소를 갖추지 못하면 비주입 | `agent_hints` 스키마는 `priority`, `hint`, `success_check`, `rationale`입니다. 네 요소를 검사하는 코드는 없고, 힌트가 하나라도 있으면 주입 가능(`injectable = mode == "behavior" and hints`), 힌트가 없으면 `_build_fallback_hints`가 일반 문장을 합성합니다. "경계 조건"에 해당하는 것은 모든 피드백에 붙는 고정 문장(D4)입니다 | 논문의 네 요소는 설계 서술이고 필터는 존재 검사 수준입니다. 그림 4의 사례(네 요소 표)는 사례 서술이지 코드가 강제한 구조가 아닙니다 |
| D3 | §4.1.2 기준선도 "평가기 피드백"을 받음. §4.1.1 평가기는 첫 시도의 결과 | SWE-bench 복구 시도의 피드백 앞부분은 평가 하네스의 테스트 출력입니다: `FAIL_TO_PASS.failure=[...]`(실패한 숨은 테스트 이름) + 실패 단언과 트레이스백(`probe_iter2.py`의 `extract_eval_failure_from_report_json`, `extract_eval_failure_from_test_output`, 피드백 머리말 "The previous patch failed evaluation. Test output:"). 예시(django__django-13321 반복 2의 `feedback.md`)가 실제 테스트 이름과 단언 메시지(`no logs of level WARNING or higher triggered on django.security.SuspiciousSession`)를 담고, PROBE의 진단은 이 단언 메시지를 거의 그대로 "실패 앵커"와 "주 원인"으로 옮깁니다 | 진단이 평가기의 실패 출력을 재서술한 정도가 큽니다. 기준선도 같은 출력을 받았는지 코드로 확인 불가(D5, D9). SWE-bench에서 복구 시도가 숨은 테스트 정보를 보는 설계라는 점도 해석에 필요합니다 |
| D4 | §3.4 지침은 진단 유래 힌트와 보수적 텔레메트리 힌트로 구성 | 모든 PROBE 피드백에 진단과 무관한 **고정 지시문**이 붙습니다. (a) `render_execution_constraints`: "첫 필수 행동은 가장 우선인 P0 힌트를 실행", "이름 붙은 실패 테스트가 있으면 광범위 검색 전에 실행", "편집 뒤 같은 테스트를 다시 실행", "같은 실패 확인 전에는 제출 금지", 정지 조건(두 번 연속 통과하면 즉시 제출), "먼저 하지 말 것: 광범위 파일 검색, 무관한 grep, 재현 전 대안 수정"; (b) `_generic_guardrails`: "테스트·벤치마크 픽스처·평가 하네스 파일을 추가·수정하지 말 것", "`test_settings.py` 같은 임시 설정 파일을 만들지 말 것"(SWE-bench에서 관찰된 실패에 맞춘 문장); (c) 에이전트 프롬프트에 "Previous Iteration Guidance" 블록과 "Plan Check" 문단 | 진단과 독립인 절차 지시(재현, 검증 뒤 제출, 광범위 탐색 금지, 테스트 수정 금지)가 이점의 일부를 설명할 수 있습니다. 진단 없이 이 문장만 준 대조 팔이 없어 분리되지 않습니다(`03` §7) |
| D5 | §4.1.2 요약 기준선은 관측 도구의 트레이스를 **Claude Sonnet 4.5로 요약**하고 평가기 피드백과 합침. §4.1.1 "같은 피드백 모델을 써서 구조화 파이프라인과 일반 요약을 대비" | 공개 `EnterpriseOps-Gym/benchmark/executor.py`의 피드백(`_generate_feedback`, `_get_langsmith_summary`, `_get_agentops_summary`)은 실패한 검증 메시지 최대 5개 + `_generate_rca_from_telemetry`의 결과입니다. 이 함수의 프롬프트는 "RCA assistant", "failure anchor를 검증 실패에서 찾을 것", "가장 그럴듯한 에이전트의 잘못된 행동", "다음 시도 지시 1~3개"를 요구하고 `primary_cause`, `failure_anchor`, `behavioral_mistake`, `agent_hints`를 가진 JSON을 출력시킵니다. 호출하는 LLM은 `self.llm_client.llm`(실행기의 LLM)이고 `configs/llm_config.json`은 `qwen3.5-plus`, 온도 0.0입니다 | 논문의 "일반 요약"이 코드에서는 PROBE와 같은 이름의 JSON 필드를 내는 RCA 프롬프트입니다. 다만 이 경로는 공개 코드의 기본 설정이고 논문 실험이 Sonnet 4.5로 돌렸는지(다른 설정 파일이나 개조)는 공개 자료로 확인할 수 없습니다. 맞다면 기준선의 정체가 논문 서술과 다르고 "구조화 대 일반 요약"의 대비가 약해집니다. **확인 불가 항목입니다** |
| D6 | 표 2는 한 번 실행, 복구 시도 1회, 온도 등 샘플링 설정 서술 없음 | SWE-bench 복구 시도의 에이전트 온도는 0.0, `step_limit` 250, `cost_limit` 0.0으로 반복 1과 2가 같습니다(`write_mini_override_config`). RCA 진단 LLM은 온도 0.2(`reporting/rca.py`, `probe_iter2.py`). AIOpsLab 클라이언트의 `--temperature`(기본 1.0)는 `vllm` 에이전트에만 전달되고 Qwen 에이전트에는 전달되지 않아 AIOpsLab의 샘플링 온도는 확인하지 못했습니다. EnterpriseOps-Gym 설정 파일은 온도 0.0입니다 | SWE-bench와 EnterpriseOps-Gym의 복구 시도는 온도 0이라 시드 분산이 작을 수 있지만(API 비결정성은 남음) 논문에 반복 실행이 없어 분산을 모릅니다 |
| D7 | 표 2에 절제 없음. 코드에는 `feedback_mode`가 있음 | `mini-swe-agent`의 `ExperimentConfig.feedback_mode`("none \| rca \| outcome \| both")는 선언만 있고 피드백 구성에 쓰이지 않습니다(`feedback_mode`는 설정 저장과 결과 파일 이름 `batch_results.{mode}.json`에만 사용). `AIOpsLab/clients/client_iter_feedback.py`는 `include_rca`, `include_outcome`으로 실제로 분기합니다 | AIOpsLab에서는 "RCA만", "결과만" 절제를 쉽게 돌릴 수 있지만 논문은 보고하지 않았습니다. SWE-bench 쪽 스위치는 작동하지 않습니다 |
| D8 | §2.3, 표 1의 6범주(Insufficient validation, Tool/subprocess, State/workflow, Patch/submission, Retry/no-progress, Runtime/environment)와 Top-1 | `rca/taxonomy.py`의 `TAXONOMY`는 5개(`Reasoning`, `Context`, `Tooling`, `Patch`, `Environment`)이고 `rca/scorer.py`의 `RCAScorer`는 "skeleton"이라고 주석된 구식 규칙 점수기입니다. 현재 프롬프트는 "No predefined anomaly taxonomy"를 지시하고, 진단을 6범주로 대응시켜 Top-1을 계산하는 코드는 없습니다 | 6범주 일치 판정 절차가 코드로 공개되지 않아 Top-1을 재현할 수 없고(`03` §5), 판정자가 누구인지 확인할 수 없습니다 |
| D9 | §8 "소스 코드와 데이터셋 공개" | 케이스별 결과(257건), 기준선(Outcome Only, 두 요약) 실행, 검토된 실패 원인 라벨, 표 2·3을 만든 집계 코드가 저장소에 없습니다. 벤치마크당 성공한 회복 사례 1건(`iter2_true_case.json`이 가리키는 텔레메트리와 보고서)만 있고 이름이 "true_case"입니다. README의 결과 표는 논문 표 2의 복사이고 LangSmith 총계 9.34%도 같이 옮겨졌습니다 | 표 2·3은 이 저장소로 재현할 수 없고 `03`의 모든 검토는 인쇄된 표에서 했습니다 |
| D10 | §3.3.2 교차 신호 융합: 발견을 앵커·출처·시간·심각도로 정규화해 융합 기록으로 묶고 일치·불일치를 보존, "에이전트의 성공 주장이 평가기와 어긋나면 충돌로 보존" | `detectors/pipeline.py`의 `run_detectors`는 탐지기의 발견 목록을 이어 붙일 뿐이고 `fuse`, `conflict`, `agreement`를 구현한 코드가 없습니다(해당 단어는 프롬프트의 일관성 점검 문장에만 있음). `rca.py`의 `_top_findings`가 점수·증거 수로 상위 8개를 골라 LLM 입력에 넣고 융합은 LLM이 합니다. 에이전트 주장은 `logs_detector.py`가 `recent_claims`로 LLM 맥락에 넣을 뿐이고 `outcome_consistency_detector.py`는 이름과 달리 "원시 실행 결과 사실"(`run_ok`, 도구 오류 수)만 모읍니다 | 논문의 "융합 층"과 "주장 대 평가기 충돌 보존"은 규칙 구현이 아니라 LLM의 몫입니다. 성공 선언을 변수로 계산하는 코드는 없습니다 |

## 4. 코드에서 확인되어 해석에 쓰이는 사실

- **진단 LLM과 과제 에이전트는 다른 모델입니다.** 과제 에이전트는 `openai/qwen3.5-plus`(`agent_model_name`), 진단은 `OPS_OPENAI_MODEL` 환경변수로 정합니다. 논문 §4.1.1은 진단 모델이 Claude Sonnet 4.5라고 적었고 코드는 이를 설정 가능하게 둡니다. 진단이 더 강한 모델이라는 점은 한계로 인정되었습니다(§6).
- **복구 시도의 입력.** 에이전트 프롬프트의 `feedback_block`에 평가 결과 구간("The previous patch failed evaluation. Test output"), 계획 구간("Required Plan For This Iteration": 앵커, 주 원인, 지침 3개, 가드레일), 고정 지시문(D4)이 들어갑니다.
- **SWE-bench 회귀·성공 선언 계측 없음.** `summarize_eval_result`는 resolved 여부와 로그만 모읍니다. 새 실패나 에이전트의 성공 선언을 따로 기록하는 코드는 없습니다.

## 5. 결과 파일 규모

공개된 결과 파일은 벤치마크당 한 케이스입니다. 가장 큰 JSON은 `EnterpriseOps-Gym/results/probe_iter2_case_feedback/run_2/results_task_20260106_085129_923_e5bf1251_dd76af07.json`(52,726바이트)입니다. 파일당 50 MB, `data/` 합계 200 MB 한도 안이지만 재계산에 쓸 케이스 표가 아니어서 `data/`는 만들지 않았습니다. ZIP(32.5 MB)과 풀어 둔 사본은 `repo/`(gitignore)에 있습니다.

## 6. 요약

- 코드와 논문의 가장 큰 차이는 "결정적 지침 관문"입니다(D1, D2). 코드의 관문은 존재 검사와 인프라 키워드 분기이고 근거·실행 가능성은 LLM 프롬프트에 맡겨져 있습니다.
- 가장 큰 교란 후보는 진단과 무관한 고정 지시문(D4)과 요약 기준선의 정체(D5)입니다.
- 표 2·3의 원자료, 라벨, Top-1 판정 코드는 공개되지 않았습니다(D8, D9).
