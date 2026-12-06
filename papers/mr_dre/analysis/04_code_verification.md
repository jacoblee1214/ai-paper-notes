# 04. 논문 ↔ 공식 코드 대조 (정적)

대상: `github.com/BaleChen/Mr-Dre`, 커밋 `d1b839ce293731f181e7bd751a1ef87a18874e49`(2026-11-02, MIT). `repo/`(gitignore)에 `--depth 1`로 clone해 **읽기만** 했고 실행·설치·모델 호출은 하지 않았습니다. 중요: 저장소의 코드는 README에 따르면 2026-11에 `mrdre` 명령 도구로 **정리·재작성된 판**이고(첫 공개는 2026-01-20), 논문 실험(2026-01~)을 만든 코드와 같다는 표시가 없습니다. 아래 차이는 "이 커밋의 코드 대 논문 서술"입니다.

## 대조 항목

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | Brk의 분모는 "이전에 덮인 기준" 전체(§4.2, B.4.3) | `revision.py::checklist_stats`는 **표적 기준을 뺀** `shared_ids − targeted_ids`에서만 분모(이전 점수 > 0, 음수 가중은 < 1)와 분자(방향 보정 후 하락)를 센다. CLI-guide.md도 "피드백이 겨냥하지 않은" 기준으로 정의 | 표적 기준이 부분(0.5)이었다가 0이 되는 경우는 논문 정의에선 파손, 코드에서는 표적이라 제외. 값 차이는 문항당 표적 1개(k = 1)이면 1/(기준 수) 정도. 논문 정의와 코드 정의가 다르다고 적어야 정확 |
| D2 | 모든 지표는 문항 단위로 계산해 데이터셋에서 평균(§4.2) | 문항별 Break를 구해 **단순 평균**, 분모 0인 문항은 평균에서 제외 | 일치. "분모 0 제외"는 논문에 없음(영향 작음) |
| D3 | Format의 Inc는 판정자의 **이진** 점수(§4.2) | 판정 프롬프트(Fig. 24)와 코드는 1.0 / 0.5 / 0.0 **삼진**이고 평균 점수를 Inc로 반환(`judge_incorporation_rate`). 판정 실패는 평균에서 제외 | 본문이 부정확. Format Inc는 비율이 아니라 평균 점수라 Wilson을 그대로 쓸 수 없음(`03` §4, §11) |
| D4 | `r_t = A(q, r_1, f_1, …)` 형태의 다회차 과제(§2) | `generate.py::build_conversations`는 질문 → 보고서(assistant) → 피드백(user) → … **대화 이력 전체를 에이전트에 줌**. DRA는 이력을 읽고 딥리서치를 다시 수행해 새 보고서를 쓴다. Reviser만 최신 보고서를 입력으로 받아 국소 수정(`use_reviser`) | 개정이 "편집"이 아니라 **재생성**이다. 일반 DRA의 파손은 처음부터 다시 쓴 결과일 수 있고, 기준선에는 "다른 부분은 바꾸지 말라"는 지시가 없다(D8) |
| D5 | 내용 피드백은 `k`개 미충족 기준을 균등 추출(§4.1) | `feedback.py`: 미충족 기준(`covered < 1`, 음수 가중은 `covered ≥ 1`, 부분 점수 0.5 포함)이 `k`개보다 적은 문항, 보고서가 빈 문항, 점수가 없는 문항은 **건너뜀**. 건너뛴 문항은 지표 분모에서 빠짐 | 문항 수가 설정·에이전트마다 266 또는 75보다 작을 수 있음. 표 3에서 OpenAI DR Content1이 n = 74로 복원됨(`03` §11). 논문에 제외 문항 수 없음 |
| D6 | 모든 판정자 온도 0(부록 B) | `engine/oai.py` 판정 호출 `temperature=0`, 기본 판정자 `gpt-4.1-mini`. OpenAI 판정 호출과 웹 본문은 디스크에 **30일 캐시**(README, `engine/cache.py`) | 같은 텍스트의 재판정은 캐시 때문에 같은 값. 따라서 판정 잡음(같은 텍스트를 다시 판정했을 때의 변동)은 코드로 재면 안 보임. 보고서가 다르면(재생성) 판정이 달라지는 것은 별개 |
| D7 | 균등 추출(§4.1) | `random.seed(f"{seed}:{qid}")`, 기본 시드 42(`feedback.py::simulate_feedback`). 같은 보고서에는 같은 피드백 | 피드백 생성은 결정적. 에이전트 생성(DRA)의 무작위성에 대한 시드·반복은 코드에 없음(엔진은 외부 API·서버) |
| D8 | Reviser: ReAct, 검색 10회, 온도 0.7, top-p 0.95, 최대 16,384토큰(D.2) | `engine/reviser_agent/main.py` 기본값이 같음. 시스템 프롬프트: "**Ensure the revised report locally addresses the user feedback without making any changes to other parts.**"(`prompts.py`) | 일치. 단 기준선 DRA에게는 같은 보존 지시가 없음. PE의 "하드코딩 제약 접미사"(Fig. 27)도 같은 종류의 지시. 고침의 이득 일부가 지시 유무 효과(`03` §7) |
| D9 | 판정자 입력: 보고서·질문·기준 | 기준마다 별도 호출(`checklist_eval.py`, `ThreadPoolExecutor`), JSON 파싱 실패는 이스케이프 수정 후 재파싱, 그래도 실패하면 예외 | 일치. 파싱 실패 처리·재시도 횟수는 논문에 없음 |
| D10 | 코드 공개 | 결과·궤적·판정 파일이 저장소에 **없음**. `data/`에 입력 3개만. README 소식: 2026-11 CLI 도입, 2026-07 채택·SAC Highlight | 논문 표를 코드로 재현하려면 5개 DRA 실행(proprietary API 포함)과 판정이 필요 (저자 결과 파일이 있으면 가능) |

## 확인된 것

- **데이터 입력**: `data/*.jsonl` 3개의 문항 수와 기준 수 평균이 표 4와 대조됩니다(101, 214, 65 문항). 평균 기준 수는 Dr. Bench 13.33, ResearcherBench 14.32로 **표 4와 서로 바뀌어 있습니다**(`03` §11, `count_data.py`).
- **지표 식**: Cov의 3진 채점, 음수 가중 처리(`is_failed_checklist_point`, `weight < 0` 방향 보정), 파손 판정 임계 1e-6은 논문 B.4와 일치합니다.
- **Reflect 프롬프트**: 코드의 고정 문장은 "Reflect on your current report and refine it. Please only return the refined report without any other text."이고 논문 본문(Fig. 2, §4.1)은 "Please reflect on your current report and revise it."입니다. 의미는 같으나 문장이 다릅니다.
- **피드백 선택에 부분 충족이 포함됩니다**: "미충족" 표적에 0.5점(부분) 기준도 들어갑니다. 표적을 완전 반영해도 이득은 0.5~1점입니다(`03` §2.1, S8의 가정).

## 확인하지 못한 것

- 논문의 표 2·3·그림 3은 이 코드와 같은 경로로 생성되었는지(코드 정리 시점 때문), 5개 DRA의 실제 호출 설정(OpenAI DR, Sonar DR의 파라미터), DR Tulu·Tongyi DR 서버 설정.
- 코드는 실행하지 않았습니다.
