# 02. 계보, 가까운 대안, 이 저장소의 관련 분석

## 1. 계보와 구성 요소의 출처

Agentless의 구성 요소는 대부분 기존 기법이고 저자도 "어느 기법도 혁신적이지 않다"고 쓴다(§3 끝). 새로운 점은 이 조합을 "에이전트 없이"도 강한 기준선으로 제시한 것이다.

| 구성 요소 | 출처(논문 인용, 아닌 것은 표시) | Agentless에서의 역할 |
|---|---|---|
| 벤치마크 | SWE-bench(Jimenez 외, ICLR 2024), SWE-bench Lite | 평가(§4). 이 저장소의 `swe_bench/` |
| 저장소 구조 `tree` 식 입력 | 자체 설계(Aider의 저장소 지도에서 영감, §2.1) | 파일 수준 위치 찾기(§3.1.1) |
| 임베딩 검색 | 고전 IR 기반 결함 위치 찾기(Zhou 외, 인용 [109]), LlamaIndex | 파일 후보 보강(§3.1.1) |
| Search/Replace diff | Aider(Gauthier 2024) | 수리 출력 형식(§3.2) |
| 표본 다수 생성 후 선택 | LLM 기반 자동 프로그램 수리(Xia 외 ICSE 2023, 인용 [94]) | 40 패치(§3.2, §4) |
| 재현 테스트 생성 | SpecRover, CodeR(에이전트 안에서 이미 사용, §2.3) | 패치 선택(§3.3.1) |
| 정규화 후 다수결 | 논문은 출처를 달지 않음. 우리가 보기에 자기 일관성(`self_consistency/`)과 같은 기법 | 패치 재순위(§3.3.2) |
| 회귀 테스트 필터 | 생성·검증(generate-and-validate) 수리(Long·Rinard 2016, 인용 [62]) | 패치 거르기(§3.3.2) |

## 2. 가까운 대안(논문 §2.1과 표 1이 비교하는 틀)

| 틀 | 핵심 설계 | Agentless와의 차이(논문 서술) |
|---|---|---|
| SWE-agent | 에이전트-컴퓨터 인터페이스(ACI), 여러 턴 | 도구·턴 없음 |
| Aider | 저장소 지도 + diff + 회귀 테스트 검증 | 가장 가까움. Agentless는 위치 찾기를 3단계로 쪼개고 재현 테스트를 더함 |
| Moatless | 코드 검색 도구 + 검색 + diff | 에이전트가 검색을 반복 호출 |
| AutoCodeRover | 코드 검색 API를 에이전트가 호출 | 검색 순서를 코드가 고정 |
| SpecRover | AutoCodeRover + 명세 추론 + 재현 테스트 | Agentless는 재현 테스트가 맞는지 에이전트가 아닌 실행 결과로 거른다(§2.3) |
| OpenHands(OpenDevin) | 범용 에이전트 플랫폼 | `openhands/`가 같은 문항 짝지은 비교를 이미 함 |
| RepoGraph, Isoform | Agentless 이전 버전 위에 만든 도구(표 1 표기) | 후속 연구가 Agentless를 구성 요소로 씀 |

## 3. 이후의 변화(저장소와 제출 기록으로 확인한 것만)

- **OpenAI가 SWE-bench Verified의 기본 스캐폴드로 채택**한다고 저자가 쓴다(§5.1.4, §7: GPT-4o와 o1 모델군 보고). 이 주장은 OpenAI 블로그 인용으로만 확인되며 이 저장소에서는 원문을 읽지 않았다.
- **리포지터리 릴리스.** v0.1.0(2024-07-02, 82개 시점)과 v1.5.0(2024-10-29 직전, 논문 v2 시점). 마지막 push 2024-12-22(별 약 2,140, MIT, 보관 아님). 논문 v2에 해당하는 태그는 v1.5.0이다(`04` 서두).
- **같은 방법을 다른 모델로 돌린 공개 제출**(SWE-bench/experiments, 해결 목록 직접 확인).

| 제출 | Lite | Verified | 비고 |
|---|---|---|---|
| Agentless-1.5 + gpt-4o(논문 v2) | 96/300 (32.00%) | 194/500 (38.80%) | 논문 표 1, 6과 일치 |
| Agentless-1.5 + claude-3.5-sonnet-20241022 (2024-12-02) | 122/300 (40.67%) | 254/500 (50.80%) | 같은 문항 짝지은 비교로 gpt-4o 판보다 +8.7%p(claude만 39, gpt-4o만 13, p = 4.1e-4) |
| Agentless Lite + o3-mini (2025-02-14) | 97/300 (32.33%) | 212/500 (42.40%) | 이름만 같고 단계를 줄인 변형 |
| OpenHands CodeAct 2.1 + sonnet-20241022 (2024-10-25) | 125/300 (41.67%) | 265/500 | Agentless-1.5 claude와 짝지은 차이 −1.0%p(p = 0.79) |

  즉 모델을 올린 뒤에도 "에이전트 없는 파이프라인"과 "에이전트"는 Lite에서 구분되지 않는다(우리 재계산, `03` §7).
- **평가 방법 쪽의 변화.** Verified(Chowdhury 외, OpenAI 2024)는 Lite-S와 같은 방향의 필터이며 논문은 이를 자신의 분류가 확인됐다고 쓴다(§6.2). 필터의 기준과 규모는 서로 다르다(Lite-S는 51문항 제외, Verified는 사람 검수로 500문항 선별).

## 4. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `openhands/`(126) | 같은 300문항에서 OpenHands v1.8과 Agentless v1.0(82개)을 짝지어 비교(차이 −0.7%p). 이 분석은 v2(96개)로 다시 계산하고 v1.0 값이 일치함을 확인(`03` §3.3) |
| `swe_agent/`, `swe_bench/` | 에이전트 인터페이스 설계와 벤치마크 원문. Agentless는 둘의 대조 사례 |
| `swebench_solved_issues/`(5) | Verified에서 해결로 판정된 패치를 더 많은 테스트로 다시 검사. Agentless의 재현 테스트 선택과 같은 "더 강한 테스트로 거르기"의 평가 쪽 거울 |
| `impossiblebench/`(4) | 테스트와 명세가 모순일 때 통과가 부정행위가 되는 설정. Agentless의 재현·회귀 테스트는 이슈와 저장소 테스트로 만들어져 "테스트를 고치는" 경로가 없다는 점에서 대조 |
| `self_repair/`(1), `cannot_self_correct/`(6), `self_correction_survey/`(7) | 자기 수리·수정의 한계. Agentless는 자기 수정 루프 없이 표본 선택 + 외부 실행 결과로 대신한다는 설계 선택 |
| `error_location_correction/`(2) | 위치 찾기가 어렵고 수정은 위치가 주어지면 좋아진다는 결과. Agentless의 계층 위치 찾기와 같은 가설 |
| `agents_that_matter/` | 비용·정확도 파레토와 단순 기준선 요구. Agentless는 이 요구를 SWE-bench에서 낸 사례(`03` §5에서 비용 주장 재검토) |
| `agentic_eval_randomness/` | 같은 설정 반복 실행 시 pass@1이 2.2–6.0%p 흔들림. Agentless 논문은 단일 실행이라 이 폭이 구간에 더해진다 |
| `self_consistency/`(103), `training_verifiers/`(104), `prm_verify_step/`(102), `ttc_scaling/`(101) | 표본 다수 생성 후 다수결·검증기로 고르기. Agentless의 선택 단계는 학습 없는 검증기(실행 결과) + 다수결 |
| `precise_debugging/`(257) | 통과율은 높아도 편집 정밀도가 낮을 수 있음. Agentless는 Search/Replace로 편집을 작게 만들지만 정밀도는 보고하지 않음 |
| `mast/`(8), `who_and_when/`(9), `agentdebug/`(18) | 에이전트 궤적의 실패 귀인. Agentless는 단계가 고정이라 귀인 대상이 단계 3개로 줄어듦 |

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2407.01489 | CC BY 4.0 | v1 2024-07-01, v2 2024-10-29 |
| 공식 코드 | github.com/OpenAutoCoder/Agentless | MIT | 별 약 2,140, 마지막 push 2024-12-22. 이 분석은 태그 v1.5.0(커밋 `b150f28`)을 읽음 |
| 문항 분류 | 같은 저장소 `classification/swebench_lite_classifications.csv` | MIT | 300행, 문제 설명·정답 패치 포함(32,032줄) |
| 실험 결과 | github.com/SWE-bench/experiments `evaluation/lite|verified/` | 라이선스 표기 없음 | 해결 목록(results.json)만 사용 |
| 릴리스 자료 | 같은 저장소 v1.5.0 릴리스 | MIT | Lite 실행 전체 zip 724 MB, Verified 1.2 GB: 받지 않음 |
| 논문 인용된 Verified | openai.com/index/introducing-swe-bench-verified | (논문 인용) | 이 분석은 읽지 않음 |
