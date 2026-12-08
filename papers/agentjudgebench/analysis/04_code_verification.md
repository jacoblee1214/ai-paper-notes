# 04. 공식 코드 대조 (정적 읽기, 실행 없음)

대상: `github.com/ServiceNow/SyGra`의 `scratch/agent_judge_bench` 브랜치, `tasks/agentic_bfcl_judge_eval/`(커밋 `97cca4f`, 2026-05-06, Apache-2.0). 필요한 8개 파일(약 70 KB)만 `gh api`로 받아 `repo/`(gitignore)에 두었습니다. 코드·설치·모델 호출은 하지 않았습니다. 논문 ↔ 코드 차이는 D1–D10, 공개 자료 차이는 D11–D13입니다.

## 코드와 논문이 일치하는 것

| 논문 | 코드 | 판정 |
|---|---|---|
| 식 1a p_tool = max(0, 1 − (\|G∖E\| + \|E∖G\|)/max(\|E\|,1)) | `task_executor.py` `ProgrammaticJudge`: 집합 차의 크기 합을 `max(len(exp_set),1)`로 나눔 | 일치 |
| 식 1b p_seq = 위치 일치 수/max(\|E\|,1) | `matched_positions / max(len(exp_tools),1)` | 일치 |
| 식 2 p_param(키 집합 같음 1, 여분만 0.5, 누락 0, 정답에 없는 도구 0) | `param_scores` 루프 | 일치 |
| 식 3 p_cov = \|G∩E\|/\|E\|, 교집합 없으면 0 | 일치 | 일치 |
| 식 4a match = 1 − \|p − l\| | `ComputeLLMVsProgrammaticAccuracy`: `1.0 − abs(llm − prog)` | 일치 |
| 식 4b·5a 네 지표 평균 × 100, 셀 평균 | 같은 곳, `analyze_results.py`가 셀 평균 | 일치(가중은 D8) |

## 차이와 논문 문구와의 어긋남

| 번호 | 내용 | 논문·코드 위치 | 영향 |
|---|---|---|---|
| D1 | **프로그램 판정자는 값을 보지 않습니다.** docstring이 "No value correctness checks, no semantic reasoning"이라고 적고, p_param은 인자 키 집합만 비교합니다. 논문 초록·서론은 이를 "tool-calling correctness"로 부릅니다. 틀린 값을 넣어도 점수가 같습니다 | 코드 `ProgrammaticJudge` docstring, 논문 식 2 | 높음. "프로그램 기준 = 정답"이 아니라 "구조 일치 = 기준" |
| D2 | **p_cov와 p_tool은 대수적으로 묶여 있습니다.** p_tool = max(0, p_cov − \|G∖E\|/\|E\|) (교집합이 있을 때). 논문은 네 지표를 "orthogonal"이라 부르나(§1) 세 지표(tool, cov, seq)가 같은 이름 목록 비교에서 나옵니다. 표 24에서 tool과 cov의 정렬도가 따로 움직이는 것처럼 보이는 것은 판정자 쪽 차이입니다 | 식 1a, 3 | 중간. "4축"의 독립성은 채점기 쪽에서는 성립하지 않음 |
| D3 | **순서 점수가 위치별 비교라 형제 순서 교환을 벌합니다.** 정답 호출 3개에서 독립 가지 둘이 바뀌면 p_seq = 0.33(부록 I의 예). `main` 3,808건 중 fan-out·fan-in·diamond에서 교환 가능한 구조는 **상한 49.7%**(`analysis/dataset_audit_results.json`). 올바른 대안 계획이 감점되는 구조이고 논문도 한계에서 인정(부록 B "tool redundancy"는 도구 이름, 순서 교환은 부록 I에서 "ambiguity")하나 크기를 재지 않았습니다 | 식 1b, 코드 `sequence_accuracy` | 높음. 생성기 점수가 낮아지고 상수 바닥도 같이 낮아짐 |
| D4 | **중복 호출은 p_tool, p_cov에서 보이지 않습니다.** 집합 비교라 같은 도구를 두 번 불러도 감점이 없고 p_seq만 위치로 영향을 받습니다. 부록 H 사례 2에서 판정자가 지적한 "중복 호출"은 규칙 채점기에서는 도구 점수에 영향이 없습니다 | `gen_set`, `exp_set` | 낮음 |
| D5 | **loop-like는 반복이 없습니다.** 224건 가운데 정답 호출에 같은 도구가 두 번 나오는 레코드는 1건이고(전체 3,808건 중 2건), 나머지 223건은 서로 다른 도구 4–5개의 나열입니다. "loop-like"는 이름일 뿐 반복 구조가 아니라서 이 토폴로지의 결과(표 28)는 "반복 처리"가 아니라 "호출 수 4개 선형 나열"에 대한 결과입니다. 코드의 `exp_arg_map`은 도구 이름을 키로 해 같은 도구가 둘이면 뒤의 인자 집합으로 덮어씁니다 | `main` 감사, `exp_arg_map` | 중간 |
| D6 | **"1.0 기본" 문구는 GT 있음 프롬프트에도 있습니다.** `graph_config.yaml`의 `judge_tool_calls`(GT 있음)에 "Scores should default to **1.0** unless a clear structural violation exists"(46행)와 "Prefer 1.0 unless …"(146행), `judge_tool_calls_answer_only`(GT 없음)에 같은 문장(198, 295행). 논문 §4.2와 RQ1은 압축을 GT 없음의 "default-to-1.0 rubric" 탓으로 읽습니다. 두 조건의 프롬프트가 같은 편향 지시를 가지므로 GT 효과와 구분되는 것은 참조 블록뿐입니다. 0.5 기본값 변형(C2)은 GT 없음만 바꿈(`graph_config_nogt_05.yaml`) | `graph_config*.yaml` | 중간. 천장 해석에 영향(`03` §4) |
| D7 | **LLM 판정 null은 코드에서 0점입니다.** `llm_acc is None`이면 match 0, 오차 1.0. 논문은 재시도 두 번 뒤 null 레코드를 **제외**했다고 적습니다(부록 D). 코드 경로와 논문의 집계 방식이 다르고, 제외 건수 계산이 맞지 않습니다(`03` §11 I6) | `ComputeLLMVsProgrammaticAccuracy` | 낮음-중간 |
| D8 | **셀 평균의 가중.** `analyze_results.py`는 레코드 평균(건수 가중)이고 논문 부록 B는 "헤드라인 수치는 토폴로지 비가중 평균"이라 쓰며(표 11의 캡션도 토폴로지 평균) 표 2의 식 5a는 레코드 평균입니다. 어느 쪽이 표 2·11인지 파일에서 확인되지 않습니다(바닥 비교의 ±1.5 pp 근거, `03` §2.1) | `analyze_results.py`, 부록 B, S | 중간 |
| D9 | **재현 스크립트가 표를 재현하지 못합니다.** 보충 자료의 "reproducibility script for the main results"는 `analyze_results.py`(SyGra 실행 폴더에서 셀 평균 CSV 생성)뿐이고, 부트스트랩 구간(부록 E), 판정자 간 κ(표 3), Spearman·순위(표 14, 29), 사람 검증 집계(표 12, 13), 재작성 검증(표 19, 20) 코드는 브랜치에 없습니다. 파일 주석은 "Fig 3 / Table 1 / Table 3 / Fig 7"로 번호가 논문(C2는 표 4, 자유 서술은 그림 5)과 다릅니다. 이전 판 번호가 남은 것으로 보입니다 | `analyze_results.py`, `README.md` | 중간 |
| D10 | **판정자 온도·모델 설정이 이 폴더에 없습니다.** 논문은 오픈 판정자 온도 0.15, 프런티어는 제공자 기본값(부록 P)이라 쓰지만 `graph_config*.yaml`에 온도 설정이 없고(`run_judge.py`는 `--judge_model` 키만 받음) 모델 설정은 SyGra 본체의 다른 곳에 있습니다. 이 폴더만으로는 판정 조건을 확인할 수 없습니다 | `run_judge.py`, `graph_config.yaml` | 낮음 |
| D11 | **코드가 `scratch/` 브랜치에 있습니다.** 기본 브랜치 `main`이 아니라 `scratch/agent_judge_bench`이고 마지막 커밋이 2026-05-06으로 논문 제출(arXiv 2026-08-27) 이전입니다. 브랜치가 지워지거나 갱신될 수 있습니다. 인용 시 커밋 해시를 쓰세요 | GitHub | 중간 |
| D12 | **HF README와 논문의 도구 수가 다릅니다.** README는 "5–14개 도구", 논문 표 8은 8–19개. `main` 재계산은 8–19(평균 12.9)로 논문과 일치하므로 README 문구가 틀립니다 | HF README, `dataset_audit_results.json` | 낮음 |
| D13 | **공개되지 않은 것:** 사람 검증 120건의 주석(표 12·13의 입력), 재작성 검증 198건의 메타판정자 응답, 0.5 기본값·자유 서술·온도·CoT 변형의 레코드 결과(HF 판정 파일이 어느 조건을 담는지 README에 기재 없음), 부트스트랩 행렬 "나머지 행렬은 보충 코드에 있음"(코드에 없음). 판정 파일 7개와 생성기 출력 5개는 공개되어 있으나 규칙상 받지 않았습니다 | HF 파일 목록 | 중간 |

## 코드 읽기에서 확인된 것 (긍정)

- 규칙 채점기가 LLM 없이 결정적이라는 논문 주장은 코드와 맞습니다.
- 데이터와 판정 결과를 공개했고 라이선스(Apache-2.0)가 명확합니다. 판정 파일에 `with_gt`·`without_gt`별 네 지표의 `llm_score`와 근거 문장이 있습니다(README).
- 코드가 작아(`task_executor.py` 약 11 KB) 식과 대조하기 쉽습니다.

## 재현 판단

실행하지 않았습니다. 데이터 전체 재계산은 판정 파일 7개(합계 약 850 MB)와 생성기 출력 5개(약 600 MB)를 받아야 하므로 1 GB 이상 다운로드이며 워크스테이션 몫입니다. 판정자 모델 호출을 다시 하는 재현(321,648 평가)은 API 비용과 외부 전송이 있어 승인이 필요합니다.
