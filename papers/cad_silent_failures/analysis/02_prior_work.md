# 02. 계보와 관련 연구

## 1. 이 논문의 자리

논문의 새 점은 CAD 지오메트리 평가 자체가 아니라(저자도 "처음 측정했다고 주장하지 않는다", §1, §2) **완료 선언과 말한 확신을 같은 시도에서 결정적 커널 오라클의 판정과 짝지어 센 것**입니다. 구성 요소별 출처는 다음과 같습니다.

| 구성 요소 | 논문이 기대는 것 | 이 논문이 더한 것 |
|---|---|---|
| 과제 형식(명세 → 파라메트릭 코드, 요구 → 검사) | Text2CAD, Text-to-CadQuery, Text2CAD-Bench [10–12], CAD-Judge [18] | 허용오차 대역 + 결정적 판정, 판정 LLM 없음 |
| 에이전트 루프 | ReAct [1], CAD-Assistant, CADSmith [13, 15] | **선언 계약**(측정 후 선언)을 변수로 분리(§3, F1) |
| 거짓 성공 정의 | Advani(`false_success_agents/`, τ²·AppWorld의 선언 ∧ 환경 상태), UTBoost [4] 계열 오라클 누수 | 선언 ∧ 유효 솔리드 ∧ 검사 실패, 요구별 채점, 오라클 자체 감사 |
| 과신 측정 | Kaddour 외 [9](사전·사후 성공 예측 격차), Tian 외 [26](말한 확신) | 같은 오라클로 조건별 ECE·AUROC |
| 자기 수정 | Huang 외 [22], Kamoi 외 [23, 24](외부 피드백이 필요) | 외부 피드백이 있어도 **선언을 언제 받느냐**가 위험을 가른다는 주장(F1) |
| 다중 에이전트 실패 | MAST [29], Who&When [30] | CDS(문맥 발산) 계측과 null 결과 |
| 평가 위생 | Agentic Benchmark Checklist [5], 사전 지정 예측 P1–P3 | 오라클 강화 감사(F6), 허용오차 민감도(F7), 전문가 κ |

## 2. 가장 가까운 연구와의 차이

| 연구 | 같은 점 | 다른 점 |
|---|---|---|
| CADSmith [15] | 커널 측정에 기반한 에이전트 CAD 검증 | 발산을 결함으로 보고 줄이는 쪽. 선언·보정이 측정량이 아님. 이 논문의 도구 사용 조건은 CADSmith 바깥 루프와 비슷하되 문서 검색·VLM 판정이 없음(§8) |
| Son 외 [27], MUSE [28] | 기하·요구 통과율 | 선언 조건부 아님, 보정 축 없음. MUSE는 VLM 판정이 섞임 |
| Advani(`false_success_agents/`) | 같은 시도의 선언 ∧ 환경 상태 불일치 | Advani는 과제 전체 보상 0과 정규식 단언. 여기는 검사 단위로 쪼개고 오라클을 감사하나 과제는 13개 합성 |
| Kaddour 외 [9] | 에이전트의 사전·사후 성공 예측 대 실제 | 여기서는 완료 선언과 확신을 하네스가 강제한 측정 뒤에 받음 |

## 3. 이 저장소의 관련 분석과의 관계

(각 폴더 README의 인용 카드 기준입니다.)

| 폴더 | 관계 |
|---|---|
| `failure_transparent_agents/`(392) | 응답 수준의 거짓 성공을 증거 계약으로 0.8%까지 낮춘 연구. 두 논문 모두 **구조화 계약이 지표를 크게 낮춘다**고 보고하나 392는 모든 과제가 구성상 실패라 정밀도·재현율을 못 재고 라벨이 LLM 판정자입니다. 여기는 결정적 오라클이 있고 성공이 가능한 과제라 선언 정밀도와 선언율을 함께 봅니다(`03` §3) |
| `false_success_agents/` | 정의(선언 ∧ 채점 실패)의 같은 구성. Advani는 판정 LLM의 한계(AUROC ≤ 0.65)를 보이고, 이 논문은 판정자를 두지 않는 대안을 보입니다 |
| `overclaim_bench/` | 보고가 궤적과 맞는지(범위 주장). 이 논문은 결과 정확성이고 보고 범위는 보지 않음 |
| `unfaithful_work_reports/` | 보고 충실성(청구항 단위, 사람 주석). 결과 오라클이 없어 선언 대 결과의 교차는 이 논문 쪽 |
| `validation_evidence/` | 에이전트가 돌린 검증 통과가 버그를 못 가름(46.0%). 이 논문의 도구 사용 조건은 에이전트가 하네스 측정값과 명세를 맞대는 검증이고 측정이 오라클과 같은 성질이라는 점에서 대비됩니다(`03` §5) |
| `utboost/`, `swebench_solved_issues/`, `swebench_test_overfitting/`, `paichecker/` | 숨은 테스트 오라클의 거짓 통과·거짓 실패. 여기서 오라클 강화로 18건이 통과 → 실패로 뒤집힌 것과 전문가 감사로 3건이 반대로 뒤집힌 것이 같은 이야기의 CAD판입니다 |
| `agentic_benchmark_checklist/`, `agents_that_matter/` | 저자가 따른다고 한 체크리스트. 표본 크기와 군집을 고려하는 점에서 일치 |
| `cannot_self_correct/`, `self_repair/` | 외부 피드백이 있는 자기 수정이 낫다는 결론과 같은 방향 |
| `verbal_confidence/`, `calibration_without_gt/`, `last_step_matters/` | 말한 확신의 포화와 시점별 판별력. 여기서 확신이 항상 0.93–1.0으로 포화된다는 관찰과 같은 현상 |
| `agent_abstain/`, `abstain_validate/` | 기권 지표. 이 논문의 선언 정밀도 상승은 기권 증가와 섞이는 문제를 가집니다(`03` §3) |


## 4. 자료 표

| 항목 | 값 |
|---|---|
| 저장소 | https://github.com/rodriguescarson/cad-silent-failure-bench |
| 커밋 | `c95d9ebedd5a3ce0c36513cb41768cdc63ef1369`(clone 2026-12-27, 마지막 push 2026-09-04) |
| 라이선스 | 코드 MIT, 데이터·과제·기록·논문 CC BY 4.0(`LICENSE-DATA`) |
| 별 | 0 (2026-12-27) |
| 크기 | git 트리 약 2.7 MB, clone 60 MB(3D 뷰어 STL 포함) |
| 아카이브 | Zenodo 10.5281/zenodo.22286324(v1.0, 논문이 인용), 10.5281/zenodo.22312792(v1.1, 네 모델 계약 제거 팔과 허용오차 민감도) |
| 이 분석에서 받은 파일 | `data/primary_population.jsonl`(0.5 MB), `regraded_full_*.jsonl`, `ablation_legacy_*.jsonl`, `rerun_tu_*.jsonl`, `scoring_answer_key.json`, `expert_kappa.json`, `tolerance_sensitivity.json`, `stats.json`(합계 1.4 MB, `data/`는 gitignore) |
| 받지 않은 것 | 전사(`*.transcripts.jsonl`, 약 1 MB 단위이나 에이전트 궤적이라 공개본에 넣지 않음), 3D 뷰어 STL |
| 코드 실행 | 하지 않음(승인 필요). 정적으로 읽음(`04`) |

학회: 2026-12-27에 NeurIPS 2026 공식 목록 JSON(9,273건), FSE 2026 연구 논문, ASE 2026 연구 트랙, ICSE 2026·2027 연구 트랙 페이지에서 제목을 찾았으나 없었습니다. "학회 표기 없음 (arXiv)"입니다.
