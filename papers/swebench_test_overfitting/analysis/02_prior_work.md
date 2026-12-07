# 02. 선행 연구와 계보

## 1. 계보

| 갈래 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 자동 프로그램 수리의 과적합 | Smith 외 2015 *Is the Cure Worse Than the Disease?* (FSE) | 용어와 정의의 출처. 학생 프로젝트와 LLM 이전 도구가 대상. 이 논문 v1 제목이 그 제목의 말장난 |
| 불완전한 검증기로 재표본추출 | Stroebl 외 2024 *Inference Scaling FLaws* | HumanEval·MBPP에서 "관측된 테스트를 통과할 때까지 샘플링"하면 거짓 통과가 한계가 됨. 저장소 수준 과제는 다루지 않음 |
| 생성 테스트로 후보 선택 | CodeT(ICLR 2023), Agentless(FSE 2025), MASAI, SpecRover, Trae Agent, R2E-Gym | 선택 단계에서 t_gen에 기댐. 과적합은 측정하지 않음 |
| 코드·테스트 공동 정제 | S*, CodeMonkeys, InfCode, PatchPilot, CodeR | 정제 루프의 원형. 이 논문은 그 루프를 단순화해 재현 |
| 이슈 재현 테스트 생성 | SWT-Bench(NeurIPS 2024), TDD-Bench Verified, e-Otter++(ICSE 2026) | t_gen의 출처와 벤치마크(449문항) |
| 강화학습 보상 해킹 | CURE, Baker 외 2025 | 같은 병리가 RL 보상으로 나타난 경우. "테스트 끄기" 보상 해킹 |
| 같은 저자의 후속·인접 | Chen 외 2026 *Can Old Tests do New Tricks…*(FSE) | 기존(회귀) 테스트의 효용. 이 논문이 t_old를 "제한된 이득"으로 인용 |

이 논문의 위치: "과적합이 이슈 해결에서도 일어나는가"를 **합계 수준으로** 처음 센 논문입니다. 과적합을 가르는 새 방법은 내놓지 않았고(v1 8절의 "향후 계획"에서만 언급, v3에서 삭제) 완화책도 시험적(정보 숨기기)입니다.

## 2. 가까운 대안

| 대안 | 과적합 판정 방식 | 이 논문과의 차이 |
|---|---|---|
| 개발자 테스트 전체 실행 + 차분 테스트(PatchDiff, `swebench_solved_issues`) | 해결 판정된 패치를 저장소의 모든 테스트와 LLM 차별 테스트로 재검사. 7.8%(68/877)가 개발자 테스트에서 실패, 29.6%가 정답 패치와 다르게 동작 | 숨은 테스트 **통과 뒤**의 오판. 이 논문은 생성 테스트 **통과 뒤**의 숨은 테스트 실패. 두 층이 다름 |
| 테스트 보강(UTBoost, SWE-ABS, Probe to Generate) | 약한 숨은 테스트를 보강해 잘못된 통과를 잡음 | 이 논문과 같은 "오라클을 믿을 수 있는가"의 반대편 |
| 숨은 테스트에 대한 사람 감사(OpenAI의 SWE-bench Verified 감사, SWE-bench+) | 이슈 명세 부족·테스트 과도 특화를 사람이 분류 | 이 논문은 사람 검토를 쓰지 않음 |
| 테스트 존재 신호(`bug_repro_cogen`) | 에이전트가 쓴 재현 테스트가 결함에서 실패하고 수정에서 통과하면 신호 | 같은 구조(생성 테스트 대 정답 테스트). 후보 BRT 정밀도 0.44 대 필터 없음 0.18 |
| 에이전트 검증 증거 역할(`validation_evidence`) | 통과를 B·S·G 상태에서 재생해 역할 분류 | 이 논문의 t_gen 통과를 같은 분류로 읽을 수 있음(`03` §6) |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `swebench_solved_issues` | 숨은 테스트 통과의 거짓 양성(7.8%, 29.6%, 외삽 11.1% [8.5, 14.3]). 이 논문의 "오라클"(t_gold)이 이미 그 정도로 약함. 같은 SWE-bench Verified지만 도구·모델이 다름(Claude 3.5 기반 세 도구, 이 논문은 Agentless + Claude 3.7). 449문항 부분집합에서 PatchDiff 수치를 다시 셈(`03` §7) |
| `validation_evidence` | 에이전트가 돌린 검증의 46.0%가 버그를 못 가름(gpt-5.6, 양성 비교 가능 이벤트). 역할 분류(정답 정렬 / 후보 특화 / 회귀 전용 / 오도)가 이 논문의 t_gen 통과 유형과 대응 |
| `tdd_codegen_theory` | 거짓 통과를 (a) 약한 검사(β) (b) 잘못 정렬된 검사(λ)로 나눔. 이 논문은 둘을 구분하지 않았다고 명시 |
| `bug_repro_cogen` | 에이전트의 재현 테스트가 의심을 멈추는 문제. "후보 BRT의 56%에서 수정이 정답 BRT를 실패" |
| `self_repair_trap` | 통과율은 오르는데 통과한 문항의 단언 강도가 낮아짐(ChatAssert). 이 논문의 "정제하면 통과는 늘고 숨은 실패도 늠"과 방향이 같음 |
| `impossiblebench` | 테스트를 고치거나 특수 처리하는 부정행위. 이 논문 표 4의 "테스트 수정"(4/22)과 대비 |
| `agentless` | 이 논문의 패치 생성기. Lite 재현 테스트 40개 중 정답 패치에서 통과하는 문항 94/213 = 44.1%(`agentless` 카드 6번) |
| `swe_bench` | 해결 = F2P 전부 ∧ P2P 전부(부록 A.4)와 숨은 테스트의 구성 |
| `agentic_benchmark_checklist`, `construct_validity` | 채점기 타당도 점검의 틀 |
| `eval_error_bars`, `little_power`, `agentic_eval_randomness` | 군집 SE, 짝지은 검정력, 반복 실행. 이 논문은 셋 다 없음 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2511.16858 | CC BY 4.0 | PDF 0.77 MB | v3 분석. ACM DOI 10.1145/3803437.3805574 |
| 패치 파일 | zenodo.org/records/17238245 | CC BY 4.0 | 0.9 MB | 초기·정제 패치만. 라벨·테스트 결과 없음 |
| e-Otter++ 테스트 | zenodo.org/records/16755224 | CC BY 4.0 | JSON 0.8–0.9 MB 두 개(받음), 압축 285–413 MB 8개(받지 않음) | 문항별 생성 테스트 패치(449개) |
| Agentless | github.com/OpenAutoCoder/Agentless | MIT | 별 약 2.1천, 마지막 push 2024-12-22 | 이 논문이 쓴 패치 생성기 |
| 공식 코드 | 없음 | | | 논문에 코드 링크 없음. 정제 루프는 설명(그림 2, 보상식)만 있음 |
