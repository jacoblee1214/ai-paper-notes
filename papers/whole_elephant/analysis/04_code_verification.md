# 04. 논문 ↔ 코드 대조: TraceElephant

대상은 공식 저장소 `github.com/TraceElephant/TraceElephant`(커밋 `0ce8abb`, 2026-04-27, 얕은 clone, `repo/`는 gitignore)의 `code/trace_locate/`(`inference.py`, `evaluate.py`, `lib/utils.py`, `lib/utils_parallel.py`, 실행 스크립트)와 `code/llm_api_middleware/`, `code/agent_system/AGENT_SYSTEM.md`입니다. **정적으로 읽었고 실행·설치·모델 호출은 하지 않았습니다.** 데이터(`data.zip` 597 MB)는 받지 않아 라벨 형식과 단계 인덱스(0 또는 1 기준)는 확인하지 못했습니다.

| # | 항목 | 논문 | 코드 | 영향 |
|---|---|---|---|---|
| D1 | 채점 방식 | 단계: `I[t̂ = t*]` 정확 일치(부록 A.6.1) | `evaluate.py`: `step_correct = actual_step in pred['predicted_step']`, `agent_correct = actual_agent in pred['predicted_agent']`. **문자열 포함** 검사입니다. 예: 정답 `"1"`이면 예측 `"10"`–`"19"`, `"21"` 등이 모두 정답 | 균등 무작위 단계 적중이 Captain 4.7→8.9%, Magentic 3.1→9.9%로 부풀음(`03` §4). 에이전트 이름도 부분 포함이라 짧은 이름이 긴 이름에 포함되면 오답이 정답 처리 |
| D2 | 허용 오차 δ | "δ를 고정한 단계 정확도도 보고"(A.6.1) | `evaluate.py`에 δ 인자·계산이 없음. 논문에도 δ 값·결과 없음 | 단계 수준 완화 지표 미공개. 인용 불가 |
| D3 | 방법 범위 | Static Agentic, Dynamic Agentic, 3개 프롬프트 방법(§4) | `inference.py --method` 선택지는 `all_at_once`, `step_by_step`, `binary_search` **3개뿐**. mini-SWE-agent 확장, 재실행 개입, 기대 오라클 생성 코드 없음(`trace_locate`) | **표 2에서 가장 높은 두 열(Static·Dynamic Agentic)과 "동적이 단계 +10%" 주장은 공개 코드로 재현할 수 없음.** `code/agent_system/`의 사본으로 재실행은 가능하나 개입 코드는 없음 |
| D4 | w/o GT, 관측 절제, 3회 평균 | 표 2(w/ vs w/o GT), 표 3(메타·입력 절제), 3회 평균(A.6.1) | 스위치 없음. GT·테스트 상태는 데이터에 있으면 프롬프트에 항상 넣음(`_build_all_at_once_prompt`: `tests_status` 우선, 없으면 `ground_truth`). 절제는 `content_mode`(`full`, `truncate_middle`, `request_last`, `response_only`) 함수만 있고 CLI로 고를 수 없음. 같은 `task_id`를 키로 덮어써서 3회 결과를 한 파일에 합칠 수 없음(`read_predictions`) | 표 3과 w/o GT 열은 공개 코드만으로 재현되지 않음 |
| D5 | **"전체 관찰"의 조용한 저하** | 전체 입력을 제공(§4.1) | `_try_api_call_with_fallback`: 컨텍스트 초과 시 `full` → `truncate_middle` → `response_only` 순으로 **자동 폴백**. `truncate_middle`은 각 단계의 요청을 `MAX_REQUEST_LENGTH = 3000`자(주석은 "30k")로 앞뒤만 남기고 자르며, `response_only`는 **출력만** 보냄. 결과 레코드에는 어느 모드로 답했는지 기록이 없음 | 길이가 긴 궤적(요청마다 전체 메시지 이력이 반복되므로 길이가 크게 부풀음)에서 "전체 관찰" 조건이 부분적으로 출력 전용으로 바뀌었을 수 있음. 실제 비율은 데이터와 실행 로그가 있어야 확인 가능(05 R4). 논문은 이 폴백을 언급하지 않음. 폴백이 작동했다면 전체 관찰의 이득은 과소 추정이고 조건 간 비교는 길이에 얽힘 |
| D6 | 표 2 열 이름 | 머리글: AAO, Binary Search, Step-by-Step, Static, Dynamic | 코드로는 판정 불가. 그림 3 레이더와 Who&When 방향, 본문 설명이 두 열이 바뀐 것을 시사(`03` §1) | 저자 확인 필요. 이 폴더에서는 열을 `Hdr_Binary`, `Hdr_StepByStep`로 적음 |
| D7 | 샘플링 설정 | 궤적 수집 온도 0.3(A.2), 귀인 설정 미기재 | 귀인 호출 `chat.completions.create(model, messages, max_tokens, timeout=60)`: **temperature·seed를 지정하지 않음**(공급자 기본값). 60초 타임아웃에 걸리거나 API 오류가 나면 `None` 반환 후 재시도 없이 빈 예측으로 기록되어 오답 처리 | 긴 궤적이 시간 초과로 체계적으로 오답이 될 수 있음. 3회 평균의 의미(같은 설정 반복인지) 불명 |
| D8 | 그림 5의 의미 | "agent-level accuracy by agent type" | 코드 없음. 본문 값(Captain 데이터 처리 53%, 웹 22%)과 그림 4 점유율(웹 49%, 데이터 15%)로 유형별 재현율이라면 Captain 에이전트 정확도의 상한이 0.49·0.22+0.15·0.53+0.19+0.17 = **54.7%**인데 표 2 Captain은 67.1%(`recount_tables_results.json`의 `fig5_consistency`) | 그림 5는 에이전트 수준 정확도 유형 분해로는 표 2와 모순. 단계 수준 분해였을 가능성(Magentic 단계 30.8%와 가중 합이 비슷)이 있으나 확인 불가. 인용하지 말 것 |
| D9 | 프롬프트 | 비교 대상(Who&When)과 같은 방법 | `all_at_once` 프롬프트가 "오류가 명확한 에이전트가 없으면 하나를 골라라"(`decide one single agent in your mind`)라고 강제 응답을 유도, 단계는 1부터 센다고 안내. `mistake_step`을 문자열로 그대로 비교하므로 라벨이 0 기준이면 전부 한 칸 어긋남 | 데이터 라벨의 기준(0/1) 확인 필요(R1). Who&When 코드는 0 기준을 썼음 |
| D10 | 궤적 생성 시스템 | "공식 구현, 원래 프롬프트·도구 유지"(A.2) | `AGENT_SYSTEM.md`: Captain-Agent는 폐기된 Bing 검색 도구를 대체 검색 API로, Magentic-One은 Chromium을 Patchright로, 검색엔진을 DuckDuckGo로 교체 | 도구 변경이 도구 중개 실패 비율(그림 4의 웹 정보 수집 49–62%)을 바꿨을 수 있음. 자연 실패 분포라는 서술과는 약하게 충돌 |
| D11 | 라이선스 | 데이터·주석 CC BY 4.0, 코드는 "permissive open-source license"(A.10) | 저장소 LICENSE는 CC BY 4.0(소프트웨어에 비표준). 사본 안의 SWE-agent(MIT), Captain-Agent(`LICENSE`, `LICENSE-CODE`)는 각자 라이선스를 유지 | 코드 재사용 시 하위 라이선스 확인 필요. 데이터 카드는 cc-by-4.0 |

## 확인된 것

- 프롬프트 형식, 파서(`_parse_prediction_from_text`: JSON 블록 우선, 없으면 `Agent Name:`·`Step Number:` 정규식), 이진 탐색·단계별 루프가 논문 서술과 맞습니다.
- SWE 궤적의 GT는 `tests_status`(FAIL_TO_PASS 등)로 들어가며 성공·실패 목록의 앞 3개 이름만 보여 줍니다(`_format_tests_status`).
- 미들웨어(`llm_api_middleware`)는 OpenAI 호환 프록시로 요청·응답을 파일에 기록하는 구조입니다. 에이전트 코드를 건드리지 않는다는 서술과 맞습니다.

## 재현 가능성 요약

- **재현 가능(공개 코드로):** 프롬프트 3종 방법의 w/ GT 정적 평가(데이터 597 MB, API 필요).
- **재현 불가(코드 없음):** Static·Dynamic Agentic, w/o GT, 관측 절제, 3회 평균, 허용 오차 δ.
- **이 맥에서는 실행하지 않음:** 데이터 다운로드(한도 초과), 모델 호출, 설치.
