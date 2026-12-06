# 04. 논문 대 코드 대조 (정적)

대상: `IntelligentDDS/AgentChaos` 커밋 `8182b531`(2026-03-29, 커밋 2개). **실행하지 않았습니다**(공식 코드 실행은 승인 필요). `repo/scripts/`의 `fault_injection.py`(주입기), `util.py`(배정), `fault_detect.py`·`all_RQ3.py`(진단), `all_RQ1.py`(Δ), `all_extract.py`(트리거 열) 등을 읽어 논문 §3–§5와 대조했습니다. 모듈을 import하지 않고 문자열 연산 한 줄(`mojibake`의 ASCII 항등)만 따로 확인했습니다(`recompute.py`).

## 일치하는 것

- 구성 65개: `_build_experiments`가 6유형 x 2필드 x 4전략 = 48(`fault_injection.py` 721–740), 복합 8(`COMPOUND_BASES`), 위치 3유형 x 3 = 9(753–773)를 만듭니다(합 65).
- 전략 파라미터: Single `max_count=1`, Persistent 무제한, Intermittent `probability=0.3`, Burst `max_count=3`(432–437).
- 변형: Truncate 30% 유지와 내용 잘림 시 `finish_reason="length"`(`apply`의 truncate 분기), Schema의 JSON 오류 문자열과 예상 밖 키(`{"wrong_param": ...}`), Error의 `{}` 인자.
- 설치: `httpx.AsyncClient.send`를 덮어쓰고 `contextvars`로 과제별 엔진을 묶음(328–426). 응답은 상태 코드를 유지한 채 본문만 바꿔 돌려줌.
- 배정: 과제 ID를 문자열 정렬해 구성에 `i mod 65`로 라운드 로빈(`util.py` 191–205). 과제마다 구성 하나.
- Δ의 짝지음: `all_RQ1.py`가 트리거된 주입 행을 같은 `model, dataset, system, task_id`의 주입 없는 행에 병합해 계산(82–94, `pairs`). 즉 코드는 짝지은 설계입니다.
- 채점은 LLM 판정자 없이 결정적: 코드는 하위 프로세스 실행과 테스트, 객관식은 답 문자 비교, 수학은 sympy 동등성(`run_all_eval.py`).

## 차이 D1–D11

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | Error·Timeout은 "crash 결함: 응답을 쓸 수 없게 함"이고 현실 시나리오는 HTTP 5xx, 네트워크 지연(표 1). §4.3은 "내용을 `HTTP 500 Internal Server Error` 같은 오류로 바꾼다"고 서술 | `llm_error`, `llm_timeout`은 둘 다 `action="set"`으로 `choices[0].message.content`를 문자열(`[API ERROR] HTTP 500…`, `[TIMEOUT] The request timed out…`)로 바꿈(442, 453). 도구 쪽 `tool_timeout`은 `drop` 동작인데 내용을 `[TIMEOUT] Connection dropped…`로 바꾸고 `tool_calls`를 비움(294–304). `action="error"`는 구현돼 있으나(278) 65개 구성 어디에도 안 쓰임. **HTTP 상태는 그대로 200이고 지연도 없음.** 또 래퍼는 요청을 스트리밍에서 비스트리밍으로 강제 변경(요청 쪽 `stream=False`) | "crash"는 응답 본문 안의 텍스트라 프레임워크의 5xx 재시도·예외 처리를 지나지 않음. §6.1의 "crash 결함은 오류와 자동 재시도를 일으킨다"는 프레임워크가 아니라 에이전트 논리가 텍스트에 반응한 결과. 스트리밍 도중 연결이 끊기는 Truncate(표 1의 TCP 중단)는 모사하지 않음 |
| D2 | "Slow response는 지연만 더한다"(표 2). 지연은 LLM API 응답 시간 1–30초(§5.2)와 비교한다고 서술 | 지연은 `asyncio.sleep`으로 3초(API degradation)와 5초(slow response)이고 클라이언트 타임아웃 설정은 없음 | "지연만으로는 정확도가 변하지 않는다"(§5.3)는 5초 지연에서만 지지됨. 타임아웃을 넘기는 지연은 시험되지 않음(Timeout 유형은 텍스트라 지연 없음) |
| D3 | Corrupt(내용)는 "UTF-8을 Latin-1로 잘못 읽어 시각적으로 깨졌지만 구조는 온전한 텍스트"(§4.3). 표 7의 Corrupt 내용 <7%는 "에이전트가 깨진 문자를 알아보고 무시하기 때문"(§5.3) | `orig.encode("utf-8").decode("latin-1")`(240). **ASCII 문자는 이 변환에서 그대로**여서 영문 텍스트·코드 출력에서는 아무것도 안 바뀜. 변하는 것은 UTF-8 다바이트 문자(한글, 화살표, 수식 기호, 따옴표 등)뿐. 시도 확인: ASCII 샘플은 항등이고 비ASCII 샘플은 바뀜 | 표 7 Corrupt 내용 칸(−2.38, −1.92, 2.88, 0)의 설명은 "인식하고 무시함"이 필요 없는, 대부분 **무효 주입**의 하락일 수 있음. 트리거 검증은 이 경우도 "발동"으로 셈(D4) |
| D4 | 트리거 검증은 "실행 기록에 주입 사건이 하나라도 있는지"(§4.4) | `_try_fire`가 게이트(횟수·확률)를 통과하면 **변형 전에** `self.log`에 기록(104–126), `_fault_fired = len(engine.log)`(`run_*.py`, 예 `run_autogen.py` 548). 이어서 변형이 건너뛰어져도(Corrupt가 빈 문자열이거나 문자열이 아닐 때, Truncate가 문자열·리스트가 아닐 때, ASCII 항등) 기록은 남음 | "트리거됨"은 "응답이 실제로 바뀜"이 아니라 "게이트가 열림". 무효 주입이 분모에 포함돼 Δ를 낮춤 |
| D5 | 대상 필드 가드: 내용 오류는 내용 응답에만, 도구 오류는 도구 호출 응답에만 적용(§4.3) | 위치 실험 9개는 `spec.skip_guard = True`(770). 내용 경로(`llm_error`, `llm_timeout`, `llm_schema`)가 도구 호출 응답에서도 발동해 `content`만 바꾸고 `tool_calls`는 그대로 둠 | 도구를 쓰는 시스템(AutoGen·Mini-SE·EvoMAC 일부)에서 "n번째 호출 주입"은 일부가 사실상 무효일 수 있음. 표 7의 위치 칸 해석에 필요한 단서 |
| D6 | Stale data는 "도구 호출 인자를 틀린 값으로 바꿈", Wrong entity는 "모호한 값으로 바꿈"(표 2) | 인자를 `{"city": "Pyongyang"}`, `{"city": "Springfield"}`로 고정(679, 693). 이 시스템들의 도구(코드 실행, 파일 편집, grep)에는 `city` 인자가 없음 | 두 시나리오는 의미 오류(틀린 값)가 아니라 **알 수 없는 키가 든 Schema 결함**과 같은 종류. 표 7의 Stale data/Wrong entity를 "오래된 데이터"·"틀린 개체"로 해석하면 안 됨 |
| D7 | 규칙 기반 진단기는 "공개 API 오류 문서에서 패턴을 썼고 주입 내용에 맞춘 것이 아니다"(§5.4) | `RULE_PATTERNS`(`fault_detect.py` 175–190)가 주입기의 고정 문자열을 그대로 찾음: `[API ERROR]`, `[TIMEOUT]`, `[SERVICE UNAVAILABLE]`, `[CONTENT FILTERED]`, `content_policy_violation`, `This response has been filtered`, `502 Bad Gateway`+`nginx`, 유니코드 `U+2600–26FF` 3자 이상(주입기 `_corrupt_unicode`의 구간과 같음, 131–137). LLM 진단 프롬프트(312–336)도 유형 정의에 `[API ERROR]`, `[TIMEOUT]`를 적어 줌 | 표 9의 "규칙 기반 52.45%"는 주입 문자열이 에이전트 출력에 남는 경우에 한한 **자기 서명 탐지**이고 독립 기준선이 아님. 그럼에도 Truncate 4.3%·Corrupt 13.6%라는 낮은 값은 주입 문자열이 남지 않는 유형의 한계를 그대로 보여 줌 |
| D8 | LLM 진단은 "전체 실행 기록, 과제 질의, 시스템 구조"를 한 프롬프트로 줌(§5.4). 정답 단계 = "첫 주입의 단계 번호" | 각 단계의 출력 텍스트를 단계당 **2,000자로 잘라** 넣음(317). 입력은 에이전트 출력만이고 원 응답·변형 응답 스팬은 안 줌. 정답 단계는 첫 주입 시각이 속한 단계인데 매핑이 실패하면 1단계로 처리(`find_fault_step` 145). `all_RQ3.py`의 정확도는 빈 예측을 분모에서 제외(92, 100) | 단계 정확도 55.5/53.52%의 정답 정의와 분모가 논문 서술보다 느슨함. 긴 Mini-SE 궤적에서 잘림이 LLM 진단을 불리하게 함 |
| D9 | 표 6 중단·보고·침묵 분류(§5.2) | **분류 코드가 없음**(`silent`, `reported`, `aborted`, `failure mode`로 저장소 전체 검색). `all_extract.py`는 `has_final_answer`, `has_error` 열만 만듦(140–145) | 표 6은 재계산·재판정 불가. 판정자가 사람·규칙·LLM 중 무엇인지 모름 |
| D10 | 데이터와 구현은 Zenodo와 GitHub에 공개(§9) | 저장소에는 주입기, 실행기, 분석 스크립트와 데이터셋 JSON만 있고 **결과 CSV 없음**(스크립트가 읽는 `results_paper/eval_detail.csv`, `paper_outputs/raw_results.csv`는 트리 목록에 없음). Zenodo(10.5281/zenodo.21823973)는 2026-12-06에 504·무응답. README 배지는 MIT이나 LICENSE 파일 없음. 클론 안내에 `YOUR_USERNAME` 자리표시자 | 표 3·5–9를 과제 단위로 재계산할 수 없음(`03`은 인쇄된 표만 사용). 사용·재배포 조건이 모호함 |
| D11 | "주입 정책은 호출마다 독립이고 재현성을 위해 결정적"(§4.3, README의 "Reproducible") | 엔진 난수기는 `Random(42)`지만 확률 판정(`_try_fire`)과 Corrupt의 무작위 기호 뽑기(`_corrupt_unicode`)가 같은 난수기를 공유(76–78, 109, 131–137). `build_fault_assignment`의 `seed` 인자는 쓰이지 않음(정렬 순서만으로 정해짐). 호출 순서는 LLM 응답(온도 0.7, API 시드 없음)에 따라 달라짐 | 변형 함수와 배정은 결정적이나 **같은 호출에 같은 주입**이 일어나는지는 보장되지 않음. 반복 실행에서 주입 위치가 달라질 수 있음 |

추가로 표 4(호출 수, Claude)는 `all_RQ1.py` 128–144에서 기준선은 **전체 과제**, 주입은 **트리거된 과제만**의 평균을 비교합니다(짝지음 없음). 트리거는 호출이 충분히 긴 과제 쪽으로 선택되므로(AutoGen 트리거율 48%) 호출 수 배율(예 4.24배)에는 선택 효과가 들어갑니다(`03` §9).

## 판정

- **주입 변형의 구현은 논문 서술과 거의 같고 핵심 위험은 "무엇이 실제로 바뀌었나"에 있습니다**(D1·D3·D4·D5·D6). 65개 구성의 이름(분류)과 실제 효과가 일대일이 아닙니다. Error·Timeout은 응답 본문 텍스트, Corrupt(내용)는 ASCII에서 무효, Stale data·Wrong entity는 Schema의 변종, 위치 실험은 가드 없음, 트리거는 "무효 포함 발동".
- **분석 쪽의 위험은 판정 절차의 부재**입니다(D9, D10). 표 6은 재현 불가, 표 3 이하는 결과 CSV가 열려야 과제 단위 검정이 가능합니다.
- 코드가 틀렸다고 단정하는 것은 아닙니다. 위 차이는 모두 정적 읽기이고 실행으로는 확인하지 않았습니다.
