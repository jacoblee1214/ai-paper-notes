# 02. 선행 연구와 관계

## 1. 계보

| 흐름 | 대표 | ExComm이 이어받은 것 / 바꾼 것 |
|---|---|---|
| 병렬 표집과 다수결 | Self-Consistency(arXiv:2203.11171), Large Language Monkeys(논문 [5]) | 독립 N개 풀이의 다수결이 기본선(표 2의 Independent). ExComm은 N개를 독립으로 두지 않고 풀이 도중에 서로의 믿음을 부분적으로 연결 |
| 순차 수정 | Self-Refine([2]), 진화적 사고([3]), "LLM은 아직 스스로 못 고친다"([10]), 자기 수정 서베이([11]) | 단일 궤적이 자기 오류를 탐지한다는 가정을 비판하는 근거. 표 2의 SR 기준선은 단일 에이전트의 주기적 자기 수정이고 Base 대비 평균 이득이 -0.3(Gemini), +1.0%p(Qwen3.5-4B)이며 벤치마크별로는 -2.1~+4.6%p |
| 검증기 기반 선택 | 검증기 학습(Cobbe 2021), PRM(Lightman 2023), 트리 탐색([6], [7]) | 표 2의 Tree Search는 LLM 판정자(PRM 프롬프트)가 단계마다 점수를 매겨 하위 절반을 상위 절반의 복제로 덮어씀(`04` §2). 오류를 가지치기로 거름 |
| 도구 기반 비판 | CRITIC(Gou 2023) | ExComm의 검증 에이전트는 코드·검색 도구로 충돌한 사실만 확인하는 도구 상호작용 비판. 논문은 CRITIC을 인용하지 않음 |
| 충돌 인식 메타 검증 | Co-Sight(Zhang 외 2025, arXiv:2510.21557)의 CAMV | **가장 가까운 선행.** Co-Sight 초록: 검증을 "충돌 식별과 표적 반증"으로 다시 정의하고 전문가 에이전트 사이 불일치 지점에만 계산을 쓴다. ExComm은 이 프레임워크 위에서 구현되었고 충돌 검출·표적 해결의 구조가 같다. 논문 본문은 Co-Sight를 기반 프레임워크로만 인용하고 CAMV와의 차이를 쓰지 않았다. 차이 후보는 (a) 단계마다 온라인 적용, (b) 소프트 믿음 갱신, (c) 궤적 다양화인데 Co-Sight 원문은 초록만 확인해 근거가 약하다 |
| 다중 에이전트 통신 | Multi-Agent Debate(Du 2024), Mixture-of-Agents(Wang 2025) | 해결 단계(후보 답)의 정제용 프로토콜을 탐색 단계 루프에 맞게 고쳐 기준선으로 씀(표 5). 이 개조는 저자가 했고 원 방법의 설정이 아님 |
| 에이전트 TTS | Scaling test-time compute for LLM agents(Zhu 외 2025, [8]) | 이 논문이 "에이전트 TTS는 덜 탐구됐다"고 보는 근거 |

## 2. 가장 가까운 대안과 차이

| 항목 | ExComm | Self-Consistency (`self_consistency/`) | CRITIC (`critic/`) | Tree Search(논문 표 2 기준선) |
|---|---|---|---|---|
| 개입 시점 | 풀이 도중(매 단계) | 풀이 뒤(답 집계) | 초안 뒤(회차마다) | 단계마다(선택) |
| 신호 | 에이전트 간 사실 충돌(LLM이 사실 시트를 비교) + 단일 에이전트 내재 오류 | 최종 답의 빈도 | 도구 결과와 답의 불일치 | LLM 판정자 점수 |
| 정답 정보 | 사용하지 않음(평가에만) | 사용하지 않음 | 정답을 정지에 쓰지 않음(`critic` C5) | 사용하지 않음 |
| 확인 방식 | 같은 모델의 검증 에이전트가 도구로 확인 | 없음(다수결) | 도구 | 없음 |
| 오류 처리 | 해결을 믿음에 덧붙임 | 없음 | 도구 근거로 수정 | 낮은 가지 폐기 |
| 계산 | N 에이전트 + 단계마다 충돌 추출, 검증 에이전트, 다양화 호출 | N 풀이 | 회차마다 도구 호출 | N 에이전트 + 단계마다 판정 호출 |

## 3. 구성 요소별 출처

- **다수결 집계**: Self-Consistency. ExComm은 최종 집계를 그대로 두고 `self_consistency/`의 결론(정답이 단독 최빈일 때만 m이 클수록 1에 가까움, C5)이 여전히 적용된다. 통신이 오류를 줄여도 공유된 오답이 남으면(표 1 "Common" 5.6-13.6%) 다수결이 구제하지 못한다.
- **충돌 탐지·표적 해결**: Co-Sight CAMV(초록 수준 확인).
- **도구 기반 검증 에이전트**: CRITIC의 도구 상호작용 비판. 도구 없는 자기 비판이 이득이 없거나 해롭다는 `critic` C2, `cannot_self_correct`의 결론과 방향이 같고 ExComm은 그 처방(외부 근거)을 따른다.
- **오류 회복률 지표**: ProcessBench(Zheng 외 2025, [24])의 비평 모델 틀을 정답 풀이를 입력으로 주는 쪽으로 고치고 회복 단계를 더함(부록 B).
- **다양성 지표**: 100 - Self-BLEU([28, 29]). 코드에서 이 지표는 계획 문서(plan)에 적용됩니다(`04` D8).
- **소프트 갱신**: 비교 가능한 선행 연구는 논문에 없음. 하드 대 소프트 비교(표 6)가 유일한 근거.

## 4. 이 저장소의 다른 분석과의 관계

폴더 존재는 `ls`로 확인했습니다. 각 폴더 README 인용 카드를 읽었습니다.

- `ttc_scaling/`(101, Snell 외 2024): 순차 수정과 병렬 탐색의 계산 최적 배분은 난이도에 의존하고, 수정이 정답의 약 38%를 오답으로 바꾼다는 한 문장이 있다. ExComm의 N=1 SR 기준선과 "순차 수정은 자기 오류 탐지에 의존한다"는 전제와 연결. ExComm은 난이도별 배분을 하지 않고 모든 문제에 같은 N, 같은 통신을 쓴다.
- `self_consistency/`(103): ExComm의 Independent 기준선이 곧 N=4 Self-Consistency입니다. 다수결 점근값이 "정답이 단독 최빈인 문항 비율"이므로 통신이 이를 바꾸는지가 ExComm의 실질 질문이고, 논문은 N=4 → 8에서 Independent가 평균 +4.9%p, ExComm이 +4.3%p 오른다고 보고합니다(표 2, 4b, `03` §3).
- `critic/`(122): 도구 대 비도구 비판의 가장 가까운 선행. 도구가 있는 비판이 낫다(`critic` C1, C2)는 것은 ExComm 설계의 근거가 되지만 논문이 인용하지 않는다.
- `cannot_self_correct/`(6), `self_correction_survey/`(7), `self_repair/`(1), `error_location_correction/`(2), `score_self_correct/`(121), `reflexion/`(119): "스스로 못 고친다"는 ExComm 서론의 근거 [10, 11]와 같은 계열. ExComm은 단일 에이전트가 아니라 여러 궤적의 상충을 외부 단서로 쓰는 점이 다르다.
- `llm_modulo/`(123), `training_verifiers/`(104), `prm_verify_step/`(102): 생성기와 검증기를 분리하고 건전한 검증을 요구하는 계열. ExComm의 검증 에이전트는 같은 모델이고 건전한 하드 비판자가 아니다(`04` §3).
- `agentdebug/`(18), `who_and_when/`(9), `mast/`(8), `agentracer/`(3): 실패 귀인과 오류 단계 찾기. ExComm의 비평 모델 기반 회복률은 ProcessBench형 단계 라벨링이고 이들과 달리 정답 풀이를 입력으로 줍니다.
- `agentic_eval_randomness/`, `eval_error_bars/`, `little_power/`, `statistical_precipice/`: 이 논문의 30문항 AIME와 3회 평균 평가를 보는 방법 근거(`03` §2).
- `echo_terminal/`(290), `agent_abstain/`(289), `verification_trap/`: 같은 묶음과 이전 묶음에서 에이전트 평가를 본 폴더.

## 5. 공개 자료

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2605.22102 | CC BY 4.0(arXiv abs, 2026-12-06 확인) | v1 한 판 |
| 공식 코드 | github.com/woominsong/ExComm | Apache-2.0(GitHub API) | 커밋 `0ae7cee`(2026-12-05), 별 0, 저장소 496 KB, 단일 커밋 |
| 기반 프레임워크 | github.com/ZTE-AICloud/Co-Sight | 저장소에 라이선스 메타데이터 없음(ExComm NOTICE는 Apache-2.0으로 적음) | 별 1,139, 마지막 push 2026-11-28 |
| 프로젝트 페이지 | woominsong.github.io/excomm/ | - | 코드 README가 링크. 열어 보지 않음 |
| 결과 파일 | 없음 | - | 문항별·궤적별 결과, 비평 모델 출력, 오류 라벨이 공개되지 않음. `analysis/data/aime2024_solutions.json`(80 KB)은 비평용 AIME 2024 참조 풀이 |
