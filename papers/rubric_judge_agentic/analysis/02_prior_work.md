# 02. 계보와 관련 연구

## 1. 계보

| 줄기 | 대표 | 이 논문과의 관계 |
|---|---|---|
| LLM 판정자의 사람 일치 | MT-Bench·Chatbot Arena(Zheng 외 2023), G-Eval(Liu 외 2023), Prometheus(Kim 외 2024) | 쌍 선호·응답 점수의 사람 일치. 이 논문은 **항목 단위 이진 검증**으로 단위를 바꿈 |
| 판정자 메타 평가 벤치마크 | LLMBar(Zeng 외 2024), JudgeBench(Tan 외 2025), RewardBench(Lambert 외 2025) | 응답 수준 결과. 루브릭 수준이 아님(논문 §2의 차별점) |
| 루브릭 수준 메타 평가 | RubricEval(Pan 외 2026, arXiv:2603.25133) | 짧은 대화, 사람 주석이 제한적(논문 §2). 같은 묶음의 `rubric_artifacts`(318번)가 루브릭 문구 자체의 영향을 봄 |
| 루브릭 기반 평가 | FLASK(Ye 외 2024), InFoBench, BiGGen Bench, FActScore, VerIF(Peng 외 2025, 같은 연구실) | 루브릭을 쓰는 쪽. 판정자 신뢰도는 가정 |
| 에이전트 판정자 | Agent-as-a-Judge(Zhuge 외 2025) | 에이전트가 에이전트를 채점. 판정자 신뢰도 비교 없음 |
| 판정 전략 | BatchEval(Yuan 외 2024a), 자기 일관성 투표(Wang 외 2023), 프롬프트 변형 | 이 논문 §4.4가 RuVerBench 위에서 시험 |
| 원 벤치마크 | ResearcherBench(2025), ResearchRubrics(2026), DeepResearch Bench II(2026), OctoBench(2026) | 루브릭·과제의 출처(필터·샘플링 후 재사용). 한 출처는 한 생성기의 출력 |

구성 요소별 출처: 이진 BAcc(Brodersen 외 2010), Cohen κ와 조정 라벨(표준 절차), 자기 일관성 다수결 식 `P_k(correct)=Σ C(k,j) p^j(1−p)^(k−j)`(부록 D.4, 새 식 아님).

## 2. 가까운 대안 대 이 논문

| 대안 | 차이 |
|---|---|
| 응답 수준 판정자 벤치마크(JudgeBench 등) | 어려운 판정이 많지만 항목 분해가 없음. 이 논문은 항목 단위라 FPR·민감도로 환산 가능 |
| 판정자 정책 불변성 시험(`safety_judge_invariance`) | 정책 문구를 바꿔도 판정이 같은가. 이 논문은 문구가 아니라 대상(보고서·궤적)에 대한 정확도 |
| 라벨 없는 판정자 순위(`simplex_judges`) | 정답 없는 설정. 이 논문은 사람 라벨이 있어 PPI·혼동 행렬 직접 추정의 영역 |
| 판정 불안정(재판정 일치)(`agentic_rubrics`) | 사람 라벨이 없는 재현성. 이 논문은 타당도(사람 라벨 대비), 반복 SD는 부록 표 10만 |

## 3. 이 저장소의 관련 분석 (README 인용 카드)

- `agentic_rubrics/`: 루브릭(Sonnet 작성)을 GPT-5가 판정해 패치를 거름. 항목 판정 불안정 2–9%(항목 100개), 사람 검증 없음. 이 논문이 사람 라벨로 채우는 빈칸이지만 대상이 다름(`03` §10.1).
- `simplex_judges/`: 이진 판정의 순위 식별 조건(불변성, J>0). 이 논문의 판정자 18개를 "후보"에 쓰려면 생성기별 혼동 행렬이 필요(`03` §10.2).
- `safety_judge_invariance/`(같은 묶음): 정책 문구 불변성. 이 논문의 Strict/Flexible 변형은 문턱 민감도.
- `llm_as_judge/`: MT-Bench·Chatbot Arena의 κ·일치율. 이진 항목 단위는 아님.
- `car_bench/`: 사용자 시뮬레이터와 판정자를 같은 모델로 쓴 사례. 이 논문의 DR에서 Gemini 계열이 Gemini 출력 보고서를 판정하는 구조와 같은 종류의 자기 계열 위험(둘 다 시험되지 않음).
- `pararecover/`: 14개 항목 LLM 판정 루브릭으로 재계획 응답을 채점하고 그 점수로 DPO. 판정자 정확도가 보상 신호가 되는 경우로 이 논문의 FPR·투표 결과가 직접 해당.
- `paichecker/`, `rmcb_confidence/`: 점검기·추정기의 상수 바닥 비교, GPT-5-nano 라벨. 이 논문의 BAcc가 상수를 50으로 만드는 점과 같은 주제(`03` §2.1, §4).
- `eval_error_bars/`, `little_power/`: 군집 SE와 검정력. 이 논문의 항목 군집(§2.2), 20% 부분집합의 작은 클래스(§8.1).
- `trail/`, `who_and_when/`, `mast/`: 궤적에 대한 LLM 판정 벤치마크. 이 논문은 궤적 전체에서 규칙 준수 항목을 확인하는 쪽이라 목적이 다름.
- `agentic_benchmark_checklist/`, `construct_validity/`: 벤치마크 타당도. 이 논문의 필터가 주관 기준을 제거한 점(구성 범위)과 중국어 비중 미보고가 해당.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push |
|---|---|---|---:|---|
| 코드와 데이터 | github.com/THU-KEG/RuVerBench (커밋 0af0256) | 코드 MIT, 데이터 CC BY-NC 4.0 + 상류 조건(`DATA_LICENSE.md`) | 17 | 2026-08-28 |
| 논문 | aclanthology.org/2026.emnlp-main.2192 (PDF 1.3 MB), arxiv.org/abs/2606.29920 | Anthology: CC BY 4.0 표기, PDF 첫 쪽 ©2026 ACL. arXiv: 비독점 배포(CC BY 아님) | | |
| 원 벤치마크 | ResearcherBench(arXiv:2507.16280), DeepResearch Bench II(arXiv:2601.08536), OctoBench(ACL 2026), ResearchRubrics(ICLR 2026) | 상류 조건 | | |
