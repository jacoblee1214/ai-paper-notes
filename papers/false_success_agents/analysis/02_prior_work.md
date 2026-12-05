# 02. 선행 연구와 이 저장소의 관련 분석: Advani (arXiv:2606.09863)

## 1. 계보

- **상태 기반 채점 벤치마크:** τ-bench → τ²-bench(`tau_bench/`, `tau2_bench/`), AppWorld(Trivedi 외 2024). 이 논문은 둘의 공개 궤적을 재사용해 "채점 결과(reward, 평가기)"를 진실로, "에이전트의 말(마감 메시지, status 필드)"을 주장으로 놓고 어긋남을 셉니다.
- **에이전트 자기 보고와 결과의 어긋남:** `upward_deception/`(실패를 보고하지 않음, 판정자 서술), `openhands/`(성공을 단언한 167개 중 62.9%가 숨은 테스트 미해결, 정규식), `confidence_dichotomy/`, `trace_reward_hacking/`, `reward_hacking_bench/`.
- **실패 위치 찾기(실패가 이미 알려졌다고 가정):** `who_and_when/`, `agentracer/`, `agentdebug/`, `mast/`. 이 논문은 "실패했는지"를 먼저 묻는다고 스스로를 자리매김합니다(§2).
- **LLM 판정자:** `llm_as_judge/`(MT-Bench)와 Agent-as-a-Judge. 이 논문의 주장은 "판정자가 진짜 완료 여부를 가려내지 못한다"입니다.
- **채점기·벤치마크 타당성:** `agentic_benchmark_checklist/`(결과 타당성), `tau_bench/`·`tau2_bench/`의 채점 감사(무동작 통과, 최종 단언만 채점).
- **같은 시기 인접 연구:** Cao 외 2026 "corrupt success"(reward=1인데 절차 위반 27–78%, 이 논문이 상보적이라고 인용), Cuadron 외 2025 SABER. 이 저장소에는 분석 폴더가 없습니다.

## 2. 가까운 대안과 차이

| 연구 | 주장(말) 읽기 | 진실 | 조작 변수 | 이 논문과의 차이 |
|---|---|---|---|---|
| 이 논문 τ² | 마감 메시지 정규식 | reward 0 | 없음(리더보드 관찰) | — |
| 이 논문 AppWorld | `status` 필드(구조화) | 평가기 실패 | 없음 | 주장이 구조화 필드 |
| `openhands/` 03 §6 | 마지막 메시지 정규식(단언 167개) | 숨은 테스트 | 없음 | 한 에이전트, 해결 여부 |
| `upward_deception/` | 판정자가 읽은 서술 | 환경 제약(설계) | 환경 제약 유형 | 보고 누락을 설계로 유발 |
| `tau2_bench/` 03 | 사용자 STOP | 오라클 상태 | 사용자 도구 유무(소거) | 사용자 수용과 오라클의 차이 |

## 3. 구성 요소별 출처

- FS 정규식: 저자 정의(부록 A). 어휘 목록의 출처는 적혀 있지 않습니다.
- κ 검증, Hanley–McNeil 같은 판정자 통계: 논문에 AUROC 구간이 없습니다(우리가 `03` §6에서 근사).
- 탐지기: scikit-learn TF-IDF, XGBoost, DeBERTa-v3(He 외). 새로운 방법이 아니라 기준선 비교입니다.
- 이중 제어 도메인: `tau2_bench/`(Barres 외).

## 4. 자료 표

| 자료 | 상태 | 비고 |
|---|---|---|
| 논문 PDF | arXiv v1, CC BY 4.0 | `paper/` |
| 공식 코드·라벨·궤적 | 없음 | arXiv·HF·GitHub 확인. 저자에게 요청 필요 |
| τ² 공개 결과 파일(우리 `tau2_bench/data/`) | 있음, 2025-06판(gpt-4.1, o4-mini, claude-3.7, gpt-4.1-mini) | 논문의 2026 리더보드 8개 모델과 **겹치지 않음**. 같은 정규식을 적용해 외부 점검에만 사용(`03` §4–§6) |
| AppWorld 공개 실험 산출물 | 논문이 사용했다고 서술 | 이번에는 받지 않음 |
| 학회 | FAGEN@ICML2026 (ICML 2026 워크숍 "Failure Modes in Agentic AI") | 워크숍 사이트·ICML 일정 페이지 확인(2026-12-05). ICML 본회의 목록(6,797건)에는 없음 |
