# 02. 계보와 관련 분석

## 1. 계보 (논문이 스스로 밝힌 것)

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| Arena와 BT 집계, 능동 표집 제안 | Chiang 외 2024 | 평가 대상. 저자들은 "능동 표집으로 돌아가자"를 권고 4로 냄(§1, §6) |
| BT 모형, 최대우도의 존재 조건 | Bradley & Terry 1952, Ford 1957, Hunter 2004 | §5.2의 연결성 조건, 부록 J 피셔 정보 0.25 |
| Elo의 불확실성 | Boubdir 외 2024 | BT 전이성 논의(§5) |
| 순서통계량의 선택 편의 | Arnold 외 1992, David & Nagaraja 2003 | 부록 C 정리 1, 부록 I 식 (6) |
| 굿하트 법칙, 벤치마크 과적합 | Goodhart, Thomas & Uminsky 2020, Bowman & Dahl 2021, Raji 외 2021 | 동기(§1) |
| 데이터 접근의 기업 편중 | Longpre 외 2024 | §4.1의 해석 |
| ArenaHard | Li 외 2024 | §4.2의 시험 집합 |

## 2. 가까운 대안과 이후 흐름

- **공급자 쪽 반박(2차 출처, 이 분석은 본문만 확인):** LMArena의 "Our Response to 'The Leaderboard Illusion' Writeup"(arena.ai/blog/our-response)는 (a) 사전 공개 시험 정책은 2024-03부터 있었고 모든 공급자가 다중 변형을 시험할 수 있음을 명시하겠다, (b) 그림 7은 "평균 1200에 임의 분산인 가우스를 쓴 시뮬레이션"이며 실제 효과는 "50번 시험, 3,000표에서 약 +11 Elo"라 새 표가 쌓이면 줄어든다, (c) 신뢰구간이 겹치는 점수 차는 잡음, (d) 오픈 모델 비중은 40.9%이지 8.8%가 아니다, (e) 112%는 ArenaHard 값이다, (f) 상위 모델이 상향 표집되고 퇴출 표시를 명확히 하겠다고 썼습니다. 03에서 (b)의 +11을 우리 구적값과 비교했습니다(§2). (a)–(f)는 LMArena의 주장이고 검증하지 않았습니다.
- **조작·취약성 방향의 후속:** 이 저장소의 `leaderboard_hacking/`(Fleisig 외, 아레나에 조작 표·사본·프롬프트를 주입하는 오프라인 반사실). 이 논문이 "일부 공급자의 정책적 이득"을 다룬다면 그쪽은 "공격자의 표 몇 개"를 BT 식으로 유도합니다. 두 폴더는 같은 BT 점수방정식의 다른 단면입니다.
- **판정자·아레나 일치도:** `llm_as_judge/`(MT-Bench와 Arena 표, 판정자 편향, 질문 군집 구간). 이 논문의 BT 가정 논의에는 군집·짝 구조가 없습니다.
- **순위 설계 민감도:** `coupled_token_eval/`(같은 난수를 공유하는 결합 생성, 승률 순위 설계). 선호 투표의 표집 잡음에 대한 다른 해법입니다.
- **같은 그룹의 평가 비판:** `hal_leaderboard/`(Kapoor 공저, 표준 하네스와 파레토 구분 가능성), `eval_error_bars/`·`little_power/`(구간·검정력), `benchmark_health_index/`, `construct_validity/`.

## 3. 이 저장소 분석과의 관계 (README 인용 카드 기준)

| 폴더 | 관계 |
|---|---|
| `leaderboard_hacking` | 같은 BT 점수방정식. 필요 표 수 유도(스트림 1% ≈ 3.4 Elo)가 이 논문의 표 접근·선택 논의에 정량 틀을 줌. 이 논문의 실제 정책 효과와 저쪽의 공격자 모형을 섞지 말 것 |
| `llm_as_judge` | 판정자 일치도·편향의 Arena 표 사용. 이 논문의 ArenaHard 판정자(GPT-4o 단일 실행)에 같은 편향 논의 적용 가능 |
| `coupled_token_eval` | 순위 분산 절감의 다른 경로. 이 논문은 분산이 아니라 선택 편의를 다룸 |
| `hal_leaderboard` | 자기 보고 로그 분석 신뢰도 점검 틀. 같은 저자군 |
| `eval_error_bars`, `little_power` | 이 논문의 점수 차(예: 1052 대 1069)를 구간으로 보는 법 |

## 4. 자료 표

| 항목 | 주소 | 라이선스·크기 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2504.20879 | CC BY-SA 4.0 | 1.9 MB(v2) |
| 프로젝트 페이지 | cohere.com/research/lmarena | - | 학회 목록의 `url` |
| 공식 코드 | 없음 | - | `gh search repos`로 논문 저자 저장소를 찾지 못함(2026-12-17). 본문에 저장소 주소 없음 |
| 스크랩·퇴출·점유 자료 | 공개 안 됨 | - | 부록에 표 2·4·5와 그림에 인쇄값만 있음 |
| 아레나 공개 대결(부분) | HF `lmarena-ai/arena-human-preference-100k` | 380 MB(`leaderboard_hacking` 확인) | 받지 않음. 이 논문의 자료 중 일부 |
| 공급자 반박 | arena.ai/blog/our-response | - | 2차 출처 |
| NeurIPS 2025 | neurips.cc/virtual/2025/poster/121845 | - | OpenReview 4Ae8edNqm0 |
