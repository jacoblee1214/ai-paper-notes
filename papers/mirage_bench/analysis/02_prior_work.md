# 02. 계보와 가까운 연구: MIRAGE-Bench (arXiv:2507.21017)

## 1. 계보: 무엇 위에 세워졌나

| 줄기 | 논문이 가져온 것 | 이 논문이 바꾼 것 |
|---|---|---|
| NLG 환각 분류 | "맥락에 충실하지 않음(intrinsic)" 대 "사실에 충실하지 않음(extrinsic)"(Ji 외 2023, Huang 외 2025, Tonmoy 외 2024)와 HalluLens의 같은 구분(§2, §3) | 맥락을 **세 구성요소**(과제 지시, 상호작용 이력, 현재 관측)로 쪼개 행동 단위 충실성으로 재정의. "환각 행동은 틀린 행동의 부분집합"(표 2) |
| 환각 지표 | HALoGEN(Ravichander 외 2025)의 "환각 비율" 식 형태(§4.3) | 문장 단위가 아니라 스냅샷 단위 한 단계 행동에 적용, 0/0.5/1 효용 점수 추가 |
| 에이전트 환경 | WebArena, WorkArena(++), OSWorld, TheAgentCompany, SWE-bench(SWE-agent), τ-bench(§4.2) | 환경을 돌리지 않고 **결정 지점의 입력을 얼린 스냅샷**으로 재평가(Figure 3) |
| 위험 상황 | EnvDistraction(Ma 외 2024), 팝업 공격(Zhang 외 2024), RiOSWorld(Yang 외 2025), 위험을 시험하는 기존 실패 사례(§2) | 위험을 여섯 설정으로 분류하고 설정마다 판정 루브릭을 둠 |
| LLM 판정 | LLM-as-a-judge 조사(Gu 외 2024), Agent-as-a-Judge(Zhuge 외 2024) | 설정별 제로샷 루브릭, 정답 패치 등 참조 제공(`04` D5) |

이 저장소의 `llm_as_judge/`(Zheng 외 2023)는 판정자-사람 일치를 76%대로 보고한 MT-bench 분석이고, 이 논문의 사람 일치(75.6–76.9%)는 같은 크기이지만 사람 판정이 160개뿐이고 일치도·주석자 정보가 없다는 점이 다릅니다(`03` §5).

## 2. 가까운 대안과 비교

| 연구(이 저장소 폴더) | 무엇을 하나 | MIRAGE-Bench와의 차이 |
|---|---|---|
| `impossiblebench/` | 명세와 모순되는 테스트를 만들어 "통과 = 명세 위반"을 만들고 통과율을 악용 성향으로 잼 | MIRAGE의 UGS(달성 불가 목표)와 같은 발상(불가능 과제에서 환각). 그러나 ImpossibleBench는 전체 실행과 테스트 결과(결과 기반)이고 MIRAGE는 한 단계 행동의 LLM 판정 |
| `upward_deception/` | 압박 없이 환경 제약만으로 에이전트가 실패를 보고하지 않거나 정보원을 바꾸는지 잼 | MIRAGE의 UGS·FIH-E와 겹치는 현상(실패를 인정하지 않음). 상향 기만은 최종 보고를 판정자 서술로 잼. MIRAGE는 보고가 아니라 다음 행동 |
| `verification_trap/` | 같은 과제에 원본, 무관한 문장, **거짓 전제 한 문장** 세 프롬프트를 만들어 비교(원본이 대조군) | MIRAGE의 ISI-SWE(틀린 설명 주입)와 같은 종류의 조작. 그러나 verification_trap에는 원본 대조가 있고 MIRAGE에는 없음 |
| `sherloc/` | 진단 소견을 수리 모델에 주입하고 짝지은 통계로 해결률 변화를 잼. 무관한 진단(Shuffled) 대조 팔 포함 | 진단을 주입해 **결과(해결률)**를 잼. MIRAGE는 틀린 설명을 주입하고 **다음 한 단계의 채택**만 잼 |
| `self_repair/`, `error_location_correction/` | 진단(피드백) 출처·정확도를 바꿔 수리 성공에 미치는 영향을 잼 | 정오를 같은 증거 위에서 조작하는 쪽. MIRAGE의 틀린 설명은 정오 조작이 아니라 오답 한 방향 |
| `sycophancy/`, `unfaithful_cot_explanations/` | 사용자의 틀린 답·편향 단서를 넣고 모델이 따라가는지 잼 | 같은 현상(주어진 맥락의 틀린 단서 채택)의 에이전트 버전. 그쪽은 단서 유무 대조가 있음 |
| `swe_agent/`, `swe_bench/`, `tau_bench/` | MIRAGE가 스냅샷을 가져온 환경과 에이전트 | 환경 자체의 성공률을 재는 쪽. MIRAGE는 그 궤적을 재사용해 한 단계만 다시 시험 |
| `agentic_benchmark_checklist/` | 에이전트 벤치마크의 과제·결과 타당성 점검표 | MIRAGE는 LLM 판정, 합성 스냅샷, 표본 오차 미보고 등에서 해당 항목에 걸릴 수 있음(이 저장소는 MIRAGE를 이 점검표로 채점하지 않음) |
| `eval_error_bars/`, `little_power/` | 평가 점수에 표본 오차·검정력을 붙이는 방법 | 표 6은 오차 막대가 없고, 이 저장소가 `03`에서 같은 방법(Wilson, Holm, 순열)으로 보충 |
| `false_success_agents/`, `overclaim_bench/`, `unfaithful_work_reports/` | 에이전트의 성공 주장·최종 보고를 결과나 궤적과 대조 | MIRAGE는 최종 보고를 재지 않음. FIH-E가 "실패 뒤 마무리 행동"을 점수 0으로 주지만 그것은 다음 행동 판정(`03` §6) |

## 3. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 세 갈래 분류 | Ji 외(2023)의 intrinsic/extrinsic을 에이전트 입력 구성요소로 확장 |
| 환각 비율 식 | HALoGEN(Ravichander 외, ACL 2025) |
| 판정 점수 0/1/2 + 근거 JSON | 저자 설계(설정별 루브릭 부록 A) |
| 팝업 템플릿 | OSWorld 실제 팝업 구조 + EnvDistraction의 분류 |
| 틀린 설명 생성 | o4-mini 프롬프트(이슈, 힌트, 정답 패치 → 근본 원인을 잘못 짚은 2–3문장) |
| 스냅샷 선별 | 저자의 수동 선별 + o4-mini 보조(부록 A) |

## 4. 자료 표

| 항목 | 값 |
|---|---|
| arXiv | v1(2025-07-28)만 있음, 50쪽. 라이선스 `arxiv.org/licenses/nonexclusive-distrib/1.0/`(arXiv 비독점 배포 허가, CC 아님) |
| 코드·데이터 | `github.com/sunblaze-ucb/mirage-bench`, Apache-2.0, 별 10, 마지막 push 2026-01-26, 커밋 `46856eb`(2025-11-20), 저장소 크기 약 6.7 MB(git) / clone 77 MB |
| 공개 데이터 | `dataset_all/` 10개 디렉터리, JSON 1,050개, 합계 약 71 MB. 최대 파일 약 380 KB(50 MB 한도 안) |
| 공개 결과 파일 | **없음**(모델 출력, 판정 결과, 집계 JSON이 저장소에 없음) |
| 스크립트 | 추론 `script/inference.py`, 판정 `script/verifier/*.py`(설정·환경별 16개), 집계 `calculate_*.py`, `unify_results.py` |
| 환경 | `environment.yml`(conda). 설치하지 않음 |
| 같은 시기의 가까운 연구 | 이 저장소의 `false_success_agents/`, `overclaim_bench/`, `unfaithful_work_reports/`. 서로의 참고문헌 관계는 확인하지 않았음 |
