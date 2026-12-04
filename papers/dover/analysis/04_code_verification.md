# 04. 논문 ↔ 코드 대조: DoVer (arXiv:2512.06749 v3)

대상: `microsoft/ACV` 저장소의 `misc/DoVer/` (커밋 `994ac15`, 2026-04-20, MIT). 이 경로만 sparse clone했고(29 MB) 정적으로만 읽었습니다. 실행하지 않았습니다. 코드 위치는 `repo/misc/DoVer/` 아래 상대 경로입니다.

## 구성

| 경로 | 내용 | 크기 |
|---|---|---|
| `scripts/` | M1용 파이프라인: `simulation_runner.py`(처음 실행), `log_decomposer.py`(시도 분할), `trial_summarizer.py`(시도 요약과 가설), `intervention_recommender_trial.py`(개입 생성), `intervener_trial.py`(개입 적용과 재개), `state_loader.py`, `batch_milestone_evaluation.py`(마일스톤 평가) | 약 2,700줄 |
| `AG2/` | MathChat용 체크포인트 시스템과 같은 파이프라인의 AG2판(`AG2/DoVer/`), 번들된 `ag2-0.10.0` | 18 MB(번들 라이브러리) |
| `src/` | AGDebugger, autogen-agentchat, autogen-ext의 벤더링 사본 | 6.9 MB |
| `Agents_Failure_Attribution/Who&When/Hand-Crafted/` | Who&When 손수 만든 58건 JSON 사본 | 4.2 MB |
| 없음 | 실행 로그, 평가 결과, 표 2–4를 만드는 집계 스크립트, 판정자 스크립트 일부 | `D4`, `D5` |

## 차이 목록

### D1. 정답 답안이 모든 단계의 입력입니다 (논문 §4.1은 이를 밝히지 않음)
- 논문 §4.1은 가설 생성을 "기존 로그 기반 귀인(우리 개선판 AAO)에 기대되 정밀도는 필요 없다"고 설명합니다. 부록 B 프롬프트에는 `ground_truth_answer` 입력이 보입니다(그림 5, 6–7, 8, 9, 11).
- 코드: `log_decomposer.py`(39, 43, 150행), `trial_summarizer.py`(56, 72, 86, 223행), `intervention_recommender_trial.py`(`_build_intervention_prompt`의 `Reference ground truth (for your guidance only)`, 28·146–176행)가 모두 정답을 입력으로 넣습니다. 정답은 Who&When JSON의 `ground_truth` 필드에서 읽습니다(`load_problem_gt`, 24–29행).
- 영향: 가설과 개입이 정답을 아는 모델의 산출물입니다. 사용자의 thumbs-down 피드백처럼 정답이 없는 배포 상황(§1이 드는 동기)에서의 성능과 다릅니다. §5.3의 자기 개선 기준선이 같은 정보를 받는지는 기술이 없습니다(`03` §7).

### D2. 개입 메시지에 정답이 새는지 검사하는 코드가 없습니다
- 프롬프트가 "개입 메시지에 정답을 넣지 말라"고만 지시합니다(`intervention_recommender_trial.py` 199행, 논문 그림 8). 코드에는 생성된 개입 텍스트에 정답 문자열이 있는지 확인하는 단계가 없습니다(`recommender`와 `intervener` 모두).
- 영향: 약한 누출(정답 방향 힌트)이 있어도 걸러지지 않습니다. 개입 텍스트 자체는 공개되지 않아 확인 불가.

### D3. 개입 프롬프트가 논문 그림 8보다 많은 정보를 줍니다
- 논문 그림 8: 과제, 정답, 가설(실패 단계·에이전트·이유), 앞의 두 단계와 실패 단계(`Two steps context`).
- 코드(`_build_intervention_prompt`, 146–200행): 위에 더해 이전 시도 요약, 현재 시도의 계획·실행·진행도(fully/partially/unfulfilled 단계)·반성·전체 요약을 넣습니다. "failure proposer" 대신 "failure analyzer"라 부릅니다.
- 영향: 논문 부록의 프롬프트가 실험에 쓴 것과 같다고 볼 수 없습니다. 개입 생성의 입력이 더 풍부합니다.

### D4. 공개 코드가 끝까지 이어지지 않습니다
- `scripts/log_decomposer.py`와 `trial_summarizer.py`는 `scripts.failure_proposer`에서 `build_history_path`, `load_problem_gt`, `extract_steps_from_history`를 가져오는데 `failure_proposer.py`가 저장소에 없습니다(`intervention_recommender_trial.py`는 이 함수들을 인라인으로 가져다 둠, 18행 주석). 두 스크립트는 그대로는 import 오류가 납니다.
- `README.md`의 실행 예가 `scripts/evaluator_trial.py`를 부르는데 이 파일이 없습니다. 과제 성공 판정(`correct: true/false`)의 구현이 공개되지 않았습니다.
- 논문의 "3회 독립 실행"과 Validated/Partially/Refuted/Inconclusive 판정, 그림 11의 "이행 판정"(`execution_issue_intervention_not_applied` 등)을 계산하는 코드가 없습니다(레이블 문자열 검색 결과 0건). `batch_milestone_evaluation.py`의 기본 `--rounds`가 `[5, 6, 7]`이고 내부 디렉터리명(`logs_dki09`)이 보여, 3회 실행은 라운드 번호로 구분한 것으로 짐작됩니다.
- `batch_milestone_evaluation.py` 36행의 `if "gpt-5" or "gpt-o3" or "gpt-o4-mini" in model:`은 항상 참입니다(파이썬 문법상 앞의 문자열이 참). 기본 `--model`이 `gpt-4o`라 논문의 GPT-5 판정은 인자를 따로 줬을 때만 맞습니다.

### D5. 결과 데이터가 없습니다
- 표 1–4를 재계산할 시도별·실행별 결과 파일이 없습니다. `README.md`가 설명하는 `logs/`도 저장소에 없습니다. `AG2/EXPERIMENT_DOCUMENTATION.md`가 언급하는 `datasets/`, `experiments/`, `mathchat_for_exps.py`도 없습니다. Who&When 사본만 있습니다.
- 영향: 이 폴더의 표 재계산은 논문 표에서 옮겨 적은 값에만 의존합니다(`03`).

### D6. 개입 종류가 논문 서술보다 넓습니다
- 논문 §4.1: 하위 에이전트 지시 수정, 계획 갱신 두 가지.
- 코드: `category`가 `orchestrator_ledger`, `orchestrator_instruction`, `subagent_instruction` 세 가지이고, ledger는 `[FACTS_REPLACEMENT]`(사실 목록)와 `[PLAN_REPLACEMENT]`를 대체합니다(`build_new_content`, `intervention_recommender_trial.py`의 정책 문구). **사실 목록(Facts)을 고칠 수 있는 개입**이 서술에 없습니다. 오케스트레이터가 이후 계획에 쓰는 사실을 직접 써 넣을 수 있어 정답 방향의 정보가 들어갈 통로가 됩니다(D2와 연결).

### D7. 개입 지점이 가설의 단계가 아닐 수 있습니다
- `intervener_trial.py`(354–367행): `subagent_instruction` 범주이면 가설의 단계가 아니라 **그 앞에서 가장 가까운 Orchestrator 메시지**를 편집합니다. `orchestrator_*` 범주도 해당 단계 이전의 가장 가까운 Orchestrator 메시지로 이동합니다.
- 영향: "가설 단계를 시험했다"가 아니라 "그 단계 앞의 오케스트레이터 지시를 고쳤다"입니다. 하위 에이전트 오류 가설의 경우 특히 그렇고, 논문 §3의 "역할별 개입" 구분과도 연결됩니다. 가설 단계와 편집 단계의 불일치 비율은 보고되지 않았습니다.

### D8. 상태 복원 방식과 재실행의 결정성
- 개입은 AGDebugger 체크포인트(`state_cache`, 에이전트별 저장 상태)를 읽어 메시지를 편집하고 `/start_loop`로 재개합니다(`intervener_trial.py` 304–340, 416–421행). 캐시는 **에이전트 상태**이지 LLM 응답 캐시가 아닙니다(`agdebugger/backend.py` 46–56행). 따라서 접두는 상태 복원으로 재현되고 **개입 이후의 모든 LLM 호출은 새로 샘플링**됩니다. 개입 이후 시도 간 분산을 줄이는 장치(시드, 온도 0)는 코드에 없습니다(M1 클라이언트는 `AzureOpenAIChatCompletionClient(model=...)`만 지정, `m1_agdebugger_test.py` 20–25행. `temperature`·`seed` 설정 없음. 논문 각주 3도 기본 매개변수).
- M1 오케스트레이터는 `n_rounds`, `n_stalls`를 상태로 저장·복원합니다(`_magentic_one_orchestrator.py` 225–245행). 따라서 재개한 실행이 새 라운드 예산을 받지는 않는 것으로 읽힙니다(정적 판단, 실행으로 확인하지 않음).
- 웹 브라우징 같은 외부 환경 상태는 복원 대상이 아닙니다. 논문 §4.1은 `σ_t`에 "브라우징 이력"이 포함된다고 하지만 같은 웹 사이트가 시간이 지나 달라지는 문제는 다루지 않습니다.

### D9. AG2 이식
- 논문 부록 C의 "AG2 체크포인트·재생"은 `AG2/ag2_checkpoint_system/`과 `AG2/DoVer/`에 있습니다(서술과 일치). `ag2-0.10.0` 전체 라이브러리 사본(18 MB)이 번들되어 있습니다. `load_problem_gt`가 GSMPlus/Olympiad로 제한된다고 `AG2/DoVer/dover_readme.md`에 적혀 있습니다.
- MathChat 프롬프트 조정은 `AG2/DoVer/trial_summarizer.py`에 있으며 GSM 제약 조건 점검 같은 문제별 지침이 추가돼 있습니다(94행). 이 조정이 49% 성공률에 얼마나 기여하는지는 알 수 없습니다.

## 요약

- 논문의 파이프라인 구조(시도 분할 → 가설 → 개입 → 재개)는 코드에서 확인됩니다.
- 논문에 명시되지 않은 정답 접근(D1), 누출 검사 부재(D2), 확장된 개입 범주(D6), 편집 지점의 이동(D7), 더 풍부한 개입 프롬프트(D3)가 있습니다.
- 표 2–4를 재현할 수 있는 데이터와 성공 판정·집계 코드가 없습니다(D4, D5). 이 논문의 수치는 코드로도 검증할 수 없습니다.
