# 02. 계보, 가까운 대안, 자료

## 1. 계보

| 선행 | 하는 일 | UTBoost와의 관계 |
|---|---|---|
| SWE-bench (Jimenez 외, ICLR 2024) | PR 테스트(F2P, P2P)를 통과하면 해결 | 평가 대상. 정규식 파서가 판정의 일부(§2) |
| SWE-bench Verified (OpenAI 2024) | 93명이 테스트 범위·이슈 명확성을 주석해 500문항 | UTBoost는 그 500문항에서도 26개의 약한 테스트를 찾았다고 주장. 주석 기준은 "너무 구체적인 테스트"이지 부족한 커버리지가 아님(논문 §2) |
| EvalPlus (Liu 외, NeurIPS 2023) | HumanEval·MBPP에 타입 인식 변이 입력으로 테스트 보강 | 같은 발상(테스트 보강). 저장소 단위 과제는 테스트를 넣을 위치를 모르므로 직접 적용 불가라고 §5.1이 설명 |
| Aleithan 외 (SWE-Bench+, arXiv:2410.06992), Chen·Jiang (arXiv:2410.12468) | 통과 패치를 수동으로 검토해 오답을 찾음(각각 한 에이전트, 상위 10개) | UTBoost는 자동화로 "새 제출에도 적용되는 보강 테스트"를 만듦(§5.2). 이 저장소의 135번 분석(`swebench_plus/`)이 같은 문제를 수동 판정 쪽에서 다룸 |
| Agentless (Xia 외, FSE 2025) | 위치 찾기 → 수리의 단순 구조 | UTGenerator의 구조(§3.3, 한계 절). 이 저장소: `agentless/` |
| Intramorphic testing (Rigger·Su, Onward! 2022) | 원본과 수정한 시스템의 출력이 같아야 한다는 관계로 오라클 문제를 푸는 테스트 | 정답 패치를 참조 구현으로 보는 형식. "실세계 소프트웨어 평가에 처음"이라는 주장(§3.1) |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 3단계 위치 찾기(파일, 함수·클래스, 줄) | Agentless |
| 테스트 생성 프롬프트와 diff 출력 형식 | Agentless의 repair 단계(`genTest.py`가 이를 수정) |
| 불일치 → 사람 검토 → 확정 | 논문 자체의 절차. 형식화된 기준 없음 |
| 파서 수정 | SWE-bench 하네스(커밋 4c21a48)의 `log_parsers.py` 패치 |

## 3. 이후 문헌과 이 저장소의 분석

세 층으로 보면 UTBoost는 **"숨은 테스트 통과" 층을 확장 테스트로 다시 검사하는 연구**입니다.

| 층 | 연구 | 수치 | 이 논문과의 관계 |
|---|---|---|---|
| 1. 에이전트가 만든 테스트 → 숨은 테스트 | `swebench_test_overfitting/` (FSE Companion 2026) | 생성 재현 테스트 통과 중 21.8% 숨은 테스트 실패, 반대 방향(거짓 실패)도 21.5% | 생성 테스트가 양방향으로 틀림을 보임. UTBoost는 생성 테스트의 오류율을 보고하지 않음 |
| 2. 숨은 테스트 통과 → 개발자 테스트·차분 테스트 | `swebench_solved_issues/` (ICSE 2026, PatchDiff) | 해결 패치의 7.8%가 개발자 테스트 전체에서 실패, 29.6%가 정답과 다르게 동작 | UTBoost의 U2·U6과 같은 현상을 다른 방법(LLM 차분 테스트)으로 셈. 같은 Verified지만 에이전트가 다름 |
| 3. 벤치마크 신호 자체 | `swebench_illusion/` (ICSE-SEIP 2026) | 이슈 본문만으로 정답 파일 맞히기가 Verified 60–76% | 평가 대상 문항의 기억 가능성. UTBoost와 직교 |
| 인접 | `agentless/`, `swe_bench/`, `tdd_codegen_theory/`(거짓 통과 이론), `validation_evidence/`(검증 증거의 성격) | | |
| 같은 묶음 | `swebench_plus/`(135) | | 수동 판정 쪽. README가 있으면 인용 카드만 읽을 것(이 분석은 고치지 않음) |

세 연구의 거짓 통과 수치는 **분모와 모집단이 달라 직접 비교할 수 없습니다.** UTBoost: 보강 대상 인스턴스의 통과 패치 중 28.4%/15.7%, 전체 통과 패치 중 4.6%/2.1%(우리 재계산). PatchDiff: 해결 패치 877개(세 도구) 중 7.8%/29.6%.

## 4. 자료 표

| 자료 | 위치 | 라이선스 | 상태 |
|---|---|---|---|
| 공식 코드 | github.com/CUHK-Shenzhen-SE/UTBoost | MIT | 별 36, 마지막 push 2025-08-12, 커밋 4f32782 (25개 커밋), 정적으로만 읽음. 저장소 크기 약 19 MB, 이 폴더의 `repo/`(gitignore)에 얕게 clone |
| 미러 | github.com/uiuc-kang-lab/UTBoost | MIT | 별 0, 마지막 push 2025-07-14 |
| 보강 데이터 | Hugging Face `Bertsekas/SWE-Bench_{Lite,Verified}_UTBoost` | 미확인 | README가 안내. 받지 않았음 |
| 보강 테스트 목록 | `repo/assets/useful_scripts/augTest.json` (83 KB, 36개) | MIT(저장소) | 재계산에 사용 |
| 생성 후보 | `repo/assets/useful_scripts/dir_generated_test_cases.zip` (압축 11 MB, 풀린 크기 약 50 MB) | MIT | `data/gen/`에 풀어서 건수와 유사도만 계산 |
| 파서 수정 주석 | `repo/update_SWE_Bench/updated_parser_test_instance_dict{,_verified}.json` | MIT | 164, 271건 |
| 에이전트별 해결 목록 | SWE-bench/experiments `evaluation/{lite,verified}/<폴더>/results/results.json` | 저장소 라이선스에 따름 | 107개 파일 합 1.8 MB를 받아 짝지은 검정에 사용(`03` §3) |
| 원문 | arXiv v1 abs 라이선스 CC BY 4.0, Anthology PDF "©2025 ACL" | | 그림 게시 불가(README) |
