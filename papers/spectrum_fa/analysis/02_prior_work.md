# 02. 계보, 관련 분석, 자료 표

## 1. 계보

- **프로그램 분석 쪽:** SBFL(Spectrum-Based Fault Localization). 테스트 통과·실패와 커버리지에서 의심도를 계산하는 Ochiai(1957), Tarantula(Jones 2001), Jaccard, Dstar(Wong 2012), Kulczynski2(Naish 2011)이고, 논문이 서베이로 인용한 것은 de Souza 외 2016(arXiv:1607.04347)입니다(논문 §2.3, 표 1). FAMAS는 이 공식들을 MAS 궤적에 옮기면서 에이전트·행동 단위 보정(γ, β)과 반복 보정(α, λ 감쇠)을 더했습니다.
- **MAS 실패 귀인 쪽:** MAST(유형 분류) → Who&When(어느 에이전트·어느 단계, LLM 판정자 세 방식) → AgenTracer(반사실 재실행·주입 라벨, 학습, 동시기 연구로 논문이 언급) → Who&When Pro(재생 후 주입). FAMAS는 이 줄기에서 LLM 판정자를 쓰지 않고 **같은 과제의 재실행 통계**로 귀인하는 갈래입니다. 단 로그를 세 쌍으로 바꾸고 군집하는 단계에는 LLM(Qwen2.5-72B)이 들어갑니다.
- **이후:** 이 논문을 비교 대상으로 삼은 후속 연구는 이번 조사에서 찾지 않았습니다(웹 검색 0회). 같은 문제를 다룬 다른 제안(TRIAGE, TraJudger, 의도-행동 일관성 기반 귀인)이 Crossref 제목 검색에 보이지만 읽지 않았습니다.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 한 줄 | FAMAS와의 관계 |
|---|---|---|
| [who_and_when](../../who_and_when/)(9) | 귀인 벤치마크와 LLM 판정 세 방식 | **FAMAS의 유일한 평가 데이터.** 우리 재계산(에이전트 수준이 마지막 발화자·상수와 구분되지 않음, 알고리즘 생성 표 1 Random 행 자리 바뀜)이 FAMAS 표 2에 그대로 이어짐(`03` §3, §4). FAMAS 표 2의 LLM 행은 그 논문의 표 1 값 |
| [who_when_pro](../../who_when_pro/)(252) | 재생 후 주입 라벨 12,326건 | 라벨 출처가 다름(주입 대 사람). FAMAS는 두 데이터로 평가되지 않음. Pro의 "항상 orchestrator" 기준선과 같은 종류의 상수 규칙을 FAMAS 평가에도 적용(`03` §4) |
| [whole_elephant](../../whole_elephant/)(298) | TraceElephant, 전체 관측으로 귀인 | 에이전트 수준 정확도가 최빈 상수(60.4%)와 구분되지 않음. 같은 결론이 FAMAS에도 성립(`03` §4). FAMAS는 관측을 늘리는 방향(재실행 20개)이지만 LLM이 읽는 입력이 아님 |
| [agentracer](../../agentracer/) | 재실행·주입 라벨로 학습한 추적기 | 같은 시기(동시기 연구로 FAMAS가 인용). 라벨 생성에 재실행을 씀. FAMAS는 재실행을 **예측 시점**에 씀 |
| [dover](../../dover/) | 개입 기반 귀인 검증(체크포인트 재생) | Who&When 손수 만든 GAIA 29건 중 14건이 라벨 불확실(`dover C1`). FAMAS 손수 만든 58건 결과가 같은 라벨 위(`03` §6). 개입 없는 재실행 기준선이 없다는 `dover`의 지적이 FAMAS의 재실행 통과율(10.3%, 2.1%)과 직접 닿음 |
| [agentdebug](../../agentdebug/) | 귀인을 수리에 씀, 이득 75-77%가 같은 시도 수 Best-of-N으로 설명 | FAMAS는 수리를 하지 않음. 20번 재실행이 정답을 낸 비율(통과 재실행)이 같은 종류의 "재시도 몫" |
| [mast](../../mast/), [trail](../../trail/) | 실패 유형 분류, span 단위 주석 | FAMAS 출력은 유형이 아니라 위치. FAMAS의 군집된 행동 라벨(`click`, `plan`, `verify` 등)은 유형이 아님 |
| [precise_debugging](../../precise_debugging/) | 편집 정밀도 지표 | 직접 관계 없음(코드 디버깅). SBFL의 원 영역(프로그램)과 이 논문 사이의 다리로만 |
| [beyond_final_code](../../beyond_final_code/)(354) | 실행 오류 증상 통계 | 귀인은 하지 않음. 증상(예외 클래스) 대 위치(FAMAS)의 대비 |
| [validation_evidence](../../validation_evidence/)(374), [false_success_agents](../../false_success_agents/) | 자기 검증·거짓 성공 | FAMAS의 통과/실패 판정 Ω는 정답 비교이며 에이전트의 자기 보고를 쓰지 않음. 독립 오라클이 있어야 작동 |

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 스펙트럼 공식, 커버리지 행렬, top-1 평가 | SBFL 문헌(논문 §2.3, [2, 12, 14, 26, 27, 38]) |
| 평가 데이터와 LLM 기준선 | Who&When(논문 [46]) |
| 로그의 세 쌍 추출 | LLM 정보 추출(논문 [37]), 청크 분할로 긴 문맥 문제를 완화([9, 30]) |
| γ, β, α, λ-감쇠 | 이 논문(§4.2). 동기와 절제는 같은 벤치마크에서 설계·평가됨 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 크기·마지막 push | 확인 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2509.13782 | arXiv 비독점 배포 | v1 20쪽 | 2026-12-06 |
| 출판본 | doi.org/10.1145/3797113 (PACMSE 3(FSE), pp. 1888-1909) | Crossref: CC BY 4.0(vor) | 22쪽 | 본문 못 받음(HTTP 403) |
| 공개 코드·데이터 | github.com/geyu00/FAMAS (커밋 9e4fd18) | 라이선스 파일·표기 없음 | 저장소 약 144 MB(전체 트리), 별 6, 2026-04-08 | `gh api`, 아래 참고 |
| Who&When 데이터 | `../../who_and_when/repo/Who&When` (이 저장소에 이미 있음) | 코드 MIT | - | 라벨 대조에 사용 |

- 저장소 트리는 7,558 파일이고 `data/trajectories/` 아래가 144.5 MB(원 재실행 로그 `jsonl/` 132.1 MB, 군집 결과 `llm_cluster/` 12.2 MB, `answers.txt` 175개)입니다. 파일당 최대 0.43 MB, data 합계는 한도(200 MB) 안이지만 저장소가 100 MB를 넘어 **sparse checkout**으로 코드, `expected_results`, `answers.txt`, `llm_cluster/`만 받았습니다(26 MB). 원 재실행 로그(`jsonl/`)는 받지 않았습니다.
- 코드는 **재실행 자체를 포함하지 않습니다**(README: "does not implement trajectory replay itself"). 스펙트럼, 평가 지표, 추출·군집용 선택적 LLM 호출 스크립트(기본 예시 모델 gpt-4o-mini, deepseek-chat)가 있습니다.
