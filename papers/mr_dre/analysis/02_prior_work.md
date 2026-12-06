# 02. 계보와 관련 분석

## 1. 계보

| 갈래 | 대표 | Mr Dre가 가져온 것, 바꾼 것 |
|---|---|---|
| 딥리서치 단발 보고서 벤치마크 | DeepResearch Bench(RACE, FACT; Du 외 2025), ResearchRubrics(Sharma 외 2025), Dr. Bench(Yao 외 2025), ResearcherBench(Xu 외 2025), DR-ReportEval(Fan 외 2025), LiveResearchBench(Wang 외 2025) | 앞의 세 개의 **전문가 작성 질문별 루브릭**을 그대로 데이터로 쓰고(표 4), 평가를 Cov·Fa·Gr·Pre 세 차원으로 합침(표 1). 이 분석의 대상은 평가 프로토콜 자체가 아니라 그 위에 얹은 개정 지표입니다 |
| 인용·사실성 | ALCE(Gao 외 2023), VeriScore(Song 외 2024), Liu 외 2023 | 인용 충실도·근거성은 VeriScore를 보고서에 맞춰 단순화(§3.2, 부록 B.2) |
| 자기 수정·반성 | Self-Refine(Madaan 외 2023), Reflexion(Shinn 외 2023), CRITIC(Gou 외 2024), Huang 외 2024, RefineBench(Lee 외 2025a) | Reflect 설정이 자기 피드백형, Content 설정이 외부(시뮬레이션) 피드백형. 서술에서 "자기 수정은 취약하다"는 Huang 외와 같은 방향(§7) |
| 딥리서치의 반복 초안 | Qiao 외 2025(WebResearcher), Han 외 2025(TTD-DR) | 사용자 피드백이 없는 내부 반복이라 대조 대상으로만 언급(§7) |
| 개정 성공 지표 | 없음(새로 만듦) | Inc와 Brk. 구조상 SWE의 "수정이 새 회귀를 만들었는가"와 같은 문제를 기준 단위 점수 하락으로 정의 |

판정자 구성 요소의 출처: 3진 채점(Sharma 외, Yao 외), 인용 지지 판정(VeriScore), 판정자 모델 선택(DR Tulu의 평가를 따름, B).

## 2. 이 저장소의 다른 분석과의 관계

(`ls`로 폴더 존재를 확인한 것만 적습니다. 괄호는 그 폴더 README의 인용 카드 기준입니다.)

| 폴더 | 관계 |
|---|---|
| `blind_following/`(375) | **가장 가까운 대조.** 안내(guidance)의 맞음/틀림/없음 세 팔이 있고 시작 전 안내. Mr Dre는 실패 뒤 피드백이고 맞음·없음만 있습니다. Mr Dre의 Reflect가 "없음", Content1이 "맞음"에 해당하는 구성을 우연히 갖지만 틀림 팔은 없습니다. Fu 외에서는 맞는 안내가 안내 없음 대비 성공을 평균 +41%p 올렸는데(`blind_following 03 §5`), 여기서는 같은 1회차 보고서에서 맞는 표적 피드백(Content1)의 2회차 net Cov가 진단 없는 Reflect보다 낮은 에이전트가 4/5입니다(`03` §2). 측정 대상(성공 여부 대 루브릭 점수)과 시점(시작 전 대 실패 뒤)이 달라 직접 비교는 아닙니다 |
| `buck_stops/`(301) | 귀인(진단) 뒤 반성(수리)하는 구조이나 귀인 정오 팔이 없습니다. Mr Dre는 진단 품질을 바꾸지 않고 수정 뒤의 회귀를 잰다는 점에서 보완 관계 |
| `xyeval/`(372), `mirage_bench/`(373) | 틀린 제안·틀린 설명을 주입한 비교의 선행. Mr Dre에는 이에 해당하는 팔이 없음 |
| `score_self_correct/`(121), `critic/`(122), `cannot_self_correct/`, `self_correction_survey/`, `self_repair/` | 수정 뒤 "맞던 것이 틀려짐(Δ c→i)"을 센 선행. Mr Dre의 Brk가 같은 양을 기준 단위·루브릭 점수로 잰 변형. `self_repair_trap/`, `precise_debugging/`은 수리가 새 결함·약화를 만든다는 같은 방향 |
| `verify_before_commit/`(299), `agentic_rubrics/`(297) | 루브릭·감사자 기반 LLM 판정의 신뢰 문제. Mr Dre의 판정자도 같은 계열의 한 모델(GPT-4.1-mini) 하나입니다 |
| `last_step_matters/`(302) | 같은 딥리서치 에이전트(오픈 웨이트 계열) 영역. 불확실성·궤적 쪽이고 개정은 다루지 않음 |
| `tide/`(303) | 다회차 상호작용을 궤적 지표로 보는 논문. TIDE는 성공이 종결이라 회귀를 못 보고, Mr Dre는 회차 사이 회귀를 직접 셈 |
| `agentic_eval_randomness/`, `eval_error_bars/`, `little_power/` | 단일 실행·구간 없음의 문제. Mr Dre도 문항·설정당 1회 실행이고, 통계는 일방 쌍 t 검정뿐 |


## 3. GitHub·자료 표

| 항목 | 값 |
|---|---|
| 공식 코드 | `github.com/BaleChen/Mr-Dre` |
| 라이선스 | MIT(LICENSE 파일, "Copyright (c) 2026 Bale Chen") |
| 커밋 | `d1b839ce293731f181e7bd751a1ef87a18874e49`(2026-11-02, "docs(readme): document the mrdre commands"), 전체 30커밋 |
| 별·포크·이슈 | 별 3, 포크 0, 열린 이슈 0(2026-12-06) |
| 만든 날, 마지막 push | 2026-01-12, 2026-11-02 |
| 크기 | 저장소 1.8 MB(clone 6.9 MB), 본문 파이썬 코드와 `data/` 3개 JSONL(0.2, 1.5, 1.6 MB) |
| 공개된 결과 파일 | **없음.** 에이전트 출력, 판정 결과, 문항별 점수 파일이 저장소에 없음 |
| 벤치마크 입력 | `data/ResearchRubrics.jsonl`(101문항), `RigorousBench.jsonl`(214문항, 현재 Dr. Bench), `ResearcherBench.jsonl`(65문항). 원 데이터셋의 라이선스는 각 원 프로젝트를 따름(확인하지 않음) |
| README 소식 | 2026-07 "ACL 2026 채택, SAC Highlight Award", 2026-11 `mrdre` CLI 공개(코드가 논문 실험 이후에 정리된 판일 수 있음, `04` D10) |

결과 파일이 없어 문항 단위 재계산, 짝 비교(McNemar, 부트스트랩)는 하지 못했습니다. 대신 인쇄 표 2·3·10·11과 PDF 그림 3·6·7의 벡터 라벨·오차 막대로 재계산했습니다(`03`).
