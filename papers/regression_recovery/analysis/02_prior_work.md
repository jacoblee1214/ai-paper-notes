# 02. 선행 연구와 관계

## 1. 계보

| 흐름 | 대표 | PCRR과의 관계 |
|---|---|---|
| 실행 기반 이슈 해결 평가 | SWE-bench(Jimenez 외, ICLR 2024), SWE-bench Pro, SWE-PolyBench | F2P·P2P 두 테스트 집합이 평가 단위입니다. PCRR은 이 단위를 그대로 쓰되 시작 상태를 "F2P 통과 ∧ P2P 실패"로 바꿉니다. |
| 에이전트·수리 파이프라인 | SWE-agent, AutoCodeRover, RepairAgent, Agentless(`agentless/`) | 후보 패치의 출처입니다. 회복 실험에서는 어느 것도 쓰지 않고 단발 SEARCH/REPLACE만 씁니다. |
| 피드백 기반 반복 개선 | Self-Refine, Reflexion, Self-Debugging(`reflexion/`, `self_debug/`) | 논문은 "직교"라고 규정합니다. 실제로 PCRR은 **피드백 없는 한 번의 시도**라 이 흐름의 핵심(실행 피드백)을 뺀 설정입니다. |
| 최종 결과 너머의 과정 평가 | AgentLens(arXiv:2605.12925, 회귀 순환·눈먼 재시도), Failure as a Process(arXiv:2607.09510), Where LLM Agents Fail(arXiv:2509.25370, `agentdebug/`) | 가장 가까운 동기입니다. 이들은 궤적 관찰이고 PCRR은 관찰된 상태를 고정해 개입 실험의 시작점으로 쓴다는 점이 다릅니다. |
| 자동 프로그램 수리의 과적합·회귀 | Smith 외 2015("Is the Cure Worse Than the Disease?"), Monperrus 2018 | "수리가 다른 동작을 깨면 안 된다"는 요구의 출처입니다. PCRR은 그 위반 상태에서 출발합니다. |

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `debugging_debuggers/` (PROBE) | **가장 가까운 설계.** 같은 첫 시도 실패 257건 위에서 피드백 종류(구조화 진단 + 제한된 지침 대 평가기 피드백)만 바꿔 회복을 잽니다. 첫 시도 실패만 다루므로 회귀를 정의상 재지 못합니다. PCRR은 회귀 상태를 시작점으로 삼는 쪽입니다. |
| `fl_agentic_repair/` | 결함 위치 정보를 수리 에이전트에 안내로 주고 궤적 16,248개를 비교합니다. PCRR의 Effect-Aware는 정답 정보가 아니라 **패치에서 정적으로 뽑은 효과 정보**를 주는 점이 다릅니다(둘 다 틀린 안내 팔은 없음). |
| `swebench_test_overfitting/`, `utboost/`, `swebench_solved_issues/` | SWE-bench 테스트 오라클의 거짓 통과·거짓 실패 문제. PCRR의 회복 성공 판정(F2P ∧ P2P 통과)과 편입 판정(F2P 통과 ∧ P2P 실패) 모두 같은 오라클에 의존합니다(`03` §7, `04` D2). |
| `self_repair/`, `cannot_self_correct/`, `self_correction_survey/` | 자기 수정이 오라클 피드백 없이는 거의 개선하지 못한다는 흐름. PCRR의 1회·무피드백 설정이 이 한계를 그대로 안고 있습니다. |
| `agentless/` | 회귀 테스트 필터를 파이프라인 단계로 둔 선례(`agentless 05 §2.2`). PCRR 후보의 출처 목록(9개 공개 제출 실행과 Gemini·Claude 궤적)에 Agentless는 없습니다. |
| `agentdebug/`, `agentracer/`, `who_and_when/`, `mast/` | 실패 궤적에서 오류 단계·원인을 찾는 연구. PCRR의 "회복"은 원인 진단이 아니라 편집 생성이라 진단 품질과 교차하지 않습니다. |
| `mr_dre/` | 같은 보고서에서 피드백 종류를 바꾸고 이전 내용 보존(Break rate)을 센 가장 가까운 "보존 대 개선" 구조(문서 개정). 코딩이 아니고 LLM 판정자 기반입니다. |

## 3. 구성 요소 출처

- 정식 과제 계약(F2P, P2P, base_commit): SWE-bench Lite 62, Verified 5. 
- 후보 패치: `original_pcrr` 58(2025-02~09 SWE-bench 공개 제출 9개 실행: aegis-o3mini, CodeFuse-CGM, Refact Agent, Codev, KGCompass 두 종, ExpeRepair, entroPO-R2E-Qwen3-Coder-30B 두 종), `public_final_patch` 4, 궤적 5(Gemini 3 Flash 3, Claude 4.5 Opus 2)(`03` §7).
- 회복 평가: SWE-bench Docker 하니스, OpenRouter 경유 3개 모델(부록 A).
- Effect-Aware 맥락: 저자 자체 정적 분석(AST 호출 그래프, 패치 효과 6종 RETURN·EXCEPTION·STATE·CALL·SIGNATURE·CONTROL 라벨). `src/recovery_v2_context.py`.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2612.41320 | CC BY 4.0 | PDF 5.5 MB | v1만 있음. PDF에 "© 2027 IFAAMAS" 고지 |
| 아티팩트 | huggingface.co/datasets/DataRepo/pcrr-artifact | **선언 없음**(HF 메타데이터 license null, README에도 없음) | 187 파일, 2.0 MB | 최종 수정 2026-10-08. 익명 심사용 판이라 "채택 후 보관 판을 낼 예정"(§4) |
| 공식 코드 | 별도 GitHub 저장소 없음(논문에 주소 없음, 아티팩트의 `src/`, `scripts/`가 전부) | 선언 없음 | | 실행하지 않고 정적으로만 읽음 |

아티팩트에는 67개 패치(후보 해시마다 하나), 과제 계약, 6개 설정의 문항별 결과 CSV, 프롬프트 24종, 설정 8종, 부트스트랩·McNemar 표가 있어 03의 재계산이 가능했습니다. 라이선스가 없어 데이터는 게시본에 넣지 않고 재계산 결과 수치만 넣습니다.
