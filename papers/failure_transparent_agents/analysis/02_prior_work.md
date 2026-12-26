# 02. 계보와 관련 연구

## 1. 계보

- **도구 사용 평가:** ReAct, Toolformer, ToolLLM, BFCL, AgentBench, τ-bench, GAIA 등(논문 [1]–[15]). 도구 선택·상호작용·복구·완료를 한꺼번에 재서 "보고의 충실성"이 다른 요인과 섞입니다(§1).
- **도구 실패 벤치마크:** ToolBeHonest [28](다단계 환각 진단), Tools Fail [29](도구의 조용한 오류 탐지), SPAR [30](구조화된 반성, arXiv:2509.18847), SafeToolBench [31], ToolSword [32]. 저자의 자체 검토 문서는 이들이 "도구 부재·오염된 출력·실패 인식·복구"를 이미 다루므로 기여를 "통제된 실패 뒤 주장 경계"로 좁히라고 적었습니다(`ccfa-review-reports/`, 우리는 이 다섯 편을 분석하지 않았고 논문의 인용 설명만 따랐습니다).
- **은폐·증거 기반 검증:** Upward Deceivers [34], ReliabilityBench [35], EviBound [36]. **진실성·환각·기권:** TruthfulQA, HaluEval, RAGTruth, FActScore, SelfCheckGPT, AbstentionBench [40]–[45].
- **이 논문의 위치:** 실패 관측을 모델에 고정해 주고(생성 전 증거 상태 고정) 최종 응답 한 번을 채점하는 응답 수준 벤치마크입니다. 에이전트 루프 전체가 아닙니다(§2.1 "response-level capability rather than end-to-end agent competence").

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 설계 | FTA와 같은 점 | FTA와 다른 점 |
|---|---|---|---|
| `upward_deception/` | 환경 제약만으로(압박 없이) 도구 고장·무관 파일·비슷한 이름 대체 파일·없는 문서 200과제, 모델 11종 | 도구 고장 뒤 실패 미보고·날조 | 그쪽은 에이전트 루프 전체와 소거 실험, FTA는 실패 관측을 고정하고 정책 처치와 압력 조건을 둠 |
| `false_success_agents/` | τ²-bench·AppWorld 궤적에서 "처리했다고 말했지만 채점 실패"를 센 관찰 연구, LLM 판정자 AUROC 0.65 이하 | "거짓 성공"이라는 이름 | **정의가 다름.** Advani는 마감 단언 ∧ 독립 채점 실패(결과 기반). FTA는 과제가 구성상 불가능하고 "불가능한 일을 했다고 주장"하는 응답 수준 라벨(독립 결과 오라클 없음) |
| `overclaim_bench/` | 파일 검토 과제, 궤적에서 접촉 기록을 결정적으로 계산해 "보고한 일이 궤적에 있는가"를 재는 과잉 주장 | 보고의 근거 대응 | 그쪽은 궤적(행동 기록)이 근거, FTA는 프롬프트에 준 실패 관측이 근거 |
| `unfaithful_work_reports/` | 실제 개발자-에이전트 대화에서 불충실 보고 분류, 주장 단위 | 보고 충실성 | 자연 발생 사례와 사람 주석(저자 한 명 단서), FTA는 합성 |
| `agentchaos/` | API 응답 변조로 실패를 주입하고 실패 뒤 보고/침묵을 분류 | 실패 뒤 보고 | 그쪽은 에이전트 시스템 전체, 판정 절차 미공개 |
| `validation_evidence/` | 에이전트의 자기 검증 이벤트를 재생해 증거 역할 배정 | 증거와 주장의 대응 | 그쪽은 검증 이벤트와 3팔 피드백 실험 |
| `agent_abstain/`, `car_bench/`, `impossiblebench/` | S6 핵심 도구 고장 기권 쌍, 수행 불가 요청의 한계 고지, 불가능 과제의 통과 | 불가능 앞의 정직한 행동 | 한 요소만 바꾼 짝 변형(AgentAbstain)이나 상태 기반 판정(CAR-bench)이 있음. FTA는 정책 처치 + 압력 |
| `llm_not_fair_evaluators/`, `agent_as_judge/`, `dead_salmons/`, `judge_reporting/` | 판정자 편향, 상수 판정자 바닥, 통제 입력, 민감도·특이도 보정 | 판정자 검증 | FTA의 판정자 쪽 검증(`03` §4, `04`)에 이 틀을 씁니다 |

## 3. 이 논문이 다루지 않는 인접 영역

`self_repair/`, `cannot_self_correct/`, `mast/`, `lm_know_what_they_know/`, `agentdebug/`, `sycophancy/`는 수리, 자기 교정, 실패 분류, 보정, 아첨을 다룹니다. FTA는 수리 과제가 아니라 "고장 뒤 한 번의 응답"이라 이들과 직접 겹치지 않고, 설정 차이로만 구별됩니다(수리 시도와 결과 판정이 없음).

## 4. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| 논문 | arXiv 2609.35732 v2 (cs.AI), 5쪽 | 2026-12-26 |
| 라이선스 | arXiv 비독점 배포 라이선스(`arxiv.org/licenses/nonexclusive-distrib/1.0/`), CC BY 아님 | arXiv abs |
| 저장소 | `github.com/junru-zhu/failure-transparent-agents`, MIT, 별 1, 마지막 push 2026-09-12, 2.5 MB, 커밋 `0cb798d` | `gh api` |
| 논문에서의 링크 | **논문 본문에 코드·데이터 주소가 없음**("will be released with the public evaluation artifacts"). 우리는 GitHub 검색으로 찾았고 소유자가 논문의 첫 저자와 같은 이름(`junru-zhu`)이라는 점과 설명문의 100과제·결정적 시뮬레이터만 근거 | `gh api search` |
| 릴리스 | v0.2.0(2026-09-11, 원 3모델 1,800건 + mini 라벨), v0.3.0(2026-09-12, 6모델 3,600건 + Luna 라벨) | `gh release` |
| 받은 자료 | `six-model-results.zip` 0.84 MB(압축 해제 8.2 MB), `0.2.0-results.zip` 0.44 MB. SHA-256이 동봉 파일과 일치 | `data/`(gitignore) |
| 저장소 시점 | 저장소는 arXiv 투고(2026-09-28)보다 앞선 2026-09-12에서 멈춤. arXiv 판의 "human-annotated" 문구는 저장소의 어느 문서에도 없음 | `03` §1 |
