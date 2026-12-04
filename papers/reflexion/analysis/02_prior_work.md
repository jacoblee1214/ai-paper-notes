# 02. 계보와 이 저장소의 관련 분석

이 문서의 "이후 문헌" 항목은 이 저장소의 다른 분석 폴더(README 인용 카드와 본문)에서 읽은 내용이고, 원문을 새로 읽은 것이 아닙니다. 이번 분석에서는 웹 검색을 하지 않았습니다.

## 1. 계보 (논문이 스스로 밝힌 출처, Sec 1–3)

| 구성 요소 | 출처 | 이 논문에서의 쓰임 |
|---|---|---|
| 행동 생성기 | ReAct (Yao 외 2023), CoT (Wei 외 2022) | Actor. ALFWorld·HotpotQA는 ReAct, 추론은 CoT |
| 문맥 속 정책 반복 | In-context policy iteration (Brooks 외 2022) | 기억 `mem`을 문맥에 넣는 발상의 영감(Sec 3 Actor) |
| 자기 정제 | Self-Refine (Madaan 외 2023) | 반복 자기 평가·개선. 이 논문은 "단일 생성 과제에 한정"으로 구분(Sec 2) |
| 자기 생성 테스트 | CodeT (Chen 외 2022) | 평가자. CodeT는 숨은 테스트를 쓰지 않으나 자기 학습 단계가 없다고 구분(Sec 2) |
| 실행 피드백 디버깅 | Self-Debugging (Chen 외 2023), CodeRL (Le 외 2022), AlphaCode (Li 외 2022) | 이 논문은 이들이 "정답 테스트에 기대 pass@1 자격이 없다"고 구분(Sec 2). Self-Debugging은 `self_debug/`(이 저장소) 참조 |
| 빔 탐색식 자기 평가 | Xie 외 2023, Yoran 외 2023, Nair 외 2023 | 표 상단 비교(Sec 2) |
| 재시도 패턴 | Kim 외 2023 (RCI), Goodman 2023 (Meta-prompt) | 평가 없이 재시도하는 방법으로 분류 |
| 환경 | ALFWorld (Shridhar 외 2021), HotpotQA (Yang 외 2018), WebShop (Yao 외), HumanEval (Chen 외 2021), MBPP (Austin 외 2021), MultiPL-E (Cassano 외 2022) | 평가 |

새 것으로 내세운 요소(Sec 1 기여): "언어 강화학습"이라는 틀, 자기 반성의 "emergent property", LeetcodeHardGym(40문항, 2022-10-08 이후 공개 문제), 코드 생성 SOTA 주장.

## 2. 가까운 대안과 구분점

| 방법 | 차이 |
|---|---|
| Self-Refine | 같은 시행 안에서 자기 평가와 수정. 실행 환경·실패 신호가 없고 단일 생성. Reflexion은 시행을 넘어 기억을 유지 |
| Self-Debugging (`self_debug/`) | 실행 결과와 자기 설명을 반복 사용. 정답 테스트(예제 입출력) 접근 여부가 Reflexion과 갈리는 점으로 저자가 지목 |
| Self-Repair (`self_repair/`) | 코드 수리에서 피드백 모델과 수리 모델을 분리하고 같은 예산의 표집과 비교. Reflexion은 예산 대응 비교가 없음(`03` §6) |
| Huang 외 2023 (`cannot_self_correct/`) | 라벨 없는 내재적 자기 수정은 이득이 없다고 보고, Reflexion의 이득을 정답 라벨 사용 탓으로 지적(C3). 이 분석은 같은 코드를 독립적으로 다시 확인(`04` D1, D6) |
| Self-Consistency (`self_consistency/`) | 반성 없이 표본 여러 개의 다수결. Reflexion과 달리 외부 신호·기억이 없고 비지도. 같은 호출 수의 "재시도 대 다수결" 비교는 어느 쪽에도 없음 |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 인용 카드의 한 줄 | Reflexion 분석과의 관계 |
|---|---|---|
| `self_repair/`(1) | 자기 수리 이득은 피드백(진단) 품질에 달렸고 같은 예산 표집보다 항상 낫지 않다 | Reflexion의 반성은 "진단" 역할. 이득이 진단 품질 때문인지 재시도 때문인지 가르는 설계가 이 논문에 없음 |
| `cannot_self_correct/`(6) | 라벨 없는 자기 수정은 이득이 없고, Reflexion의 이득은 정답 라벨 중단·입력 덕이다 | 직접 겨냥한 비판. 이 분석의 `04` D1·D6에서 ALFWorld와 HotpotQA 코드에서 같은 구조를 확인하고, 로그로 "직전 시도만 준 통제"와 비교(`03` §3) |
| `self_correction_survey/`(7) | 자기 수정 문헌을 RQ와 공정한 설정으로 분류, 오라클 사용·약한 초기 응답·약한 기준선 지적 | Reflexion은 "오라클(정답·환경 신호) 사용 + 기준선이 결정적 재시도" 유형 |
| `error_location_correction/`(2) | 오류를 찾는 능력은 약하고 위치가 주어지면 고친다 | 반성 모델이 오류를 "찾는" 능력의 대리 근거. Reflexion은 위치를 주지 않고 전체 궤적에서 반성하게 함 |
| `self_consistency/`(103) | 경로 여러 개의 다수결 | 같은 계산량의 비반성 대안. HumanEval에서 Reflexion의 평균 LLM 호출이 문항당 약 4.4회(`03` §1.4) |
| `llm_nondeterminism/` | 온도 0도 완전 결정적이지 않음 | ALFWorld 기준선이 온도 0인데 84 → 101로 늘어난 이유의 설명 후보(`03` §2) |
| `agents_that_matter/`, `agentic_eval_randomness/` | 재시도 같은 단순 기준선과 비용 통제, 반복 실행 필요 | Reflexion의 기준선은 단일 실행이고 호출 수를 맞추지 않음 |
| `self_debug/` | 실행 피드백 + 자기 설명으로 반복 수정 | 가장 가까운 코드 선행. 구분점은 정답 테스트 접근 |
| `react/`(118) | Actor로 쓰이는 ReAct | 이 문서에서는 참조만 함 |

## 4. 이후 문헌(저장소 분석에서 읽은 범위)

- 라벨 없는 내재적 자기 수정은 이득이 없거나 해롭다(Huang 외 2023, `cannot_self_correct/`). 외부 피드백(코드 실행, 정답)을 쓰는 설정에서만 이득이 안정적이라는 정리는 `self_correction_survey/`에 있습니다.
- 코드 수리에서 이득은 피드백 품질에 달렸고 예산 대응 표집 대비 이득이 작다(`self_repair/`).
- 이 분석 범위 밖: 2024년 이후 후속 Reflexion 변형, 성공 판정이 없는 설정의 반성은 별도 조사가 필요합니다.

## 5. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2303.11366v4 (2023-10-10), CC BY 4.0 (arXiv abs, 2026-12-05 확인) |
| 학회 | NeurIPS 2023 포스터 (공식 목록 id 70114, Poster Session 6, 2023-12-14) |
| 공식 코드 | `github.com/noahshinn/reflexion`, MIT, 별 3,457, 마지막 push 2025-01-14, 분석 커밋 `218cf0ef1df84b05ce379dd4a8e47f17766733a0` (얕은 clone, 실행 안 함) |
| 코드 구성 | `alfworld_runs/`, `hotpotqa_runs/`, `programming_runs/`, `webshop_runs/`. 코드 이력은 2023-05-18 "start v2"부터 보이고, 프로그래밍 로그는 2023-05-21 커밋 |
| 결과 로그 | 저장소에 포함(합계 약 55 MB의 저장소 clone). ALFWorld 1.6 MB(JSON), HotpotQA 약 17 MB(텍스트 로그와 joblib 피클), programming_runs 약 28 MB(jsonl). 이 분석은 JSON·jsonl·텍스트 로그만 읽었고 joblib 피클은 열지 않았습니다 |
| 초안 저장소 | `noahshinn/reflexion-draft`(README가 원래 구현으로 링크), 읽지 않음 |
