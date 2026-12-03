# 02. 계보와 관련 연구

## 1. 계보

| 줄기 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 다중 에이전트 토론 | Du 등 2023(arXiv:2305.14325), AutoGen, CAMEL | Broadcast 프로토콜의 모델. 최종 정확도만 보고하는 쪽 |
| 역할 분화 파이프라인 | MALT(2412.01928), DPSDP(2025), 과학 에이전트 서베이 | PER의 동기. "리뷰어를 두면 수리가 늘 것"이라는 기대 |
| 자기 수정 분해 | Self-Refine, Reflexion, Huang 등 2310.01798, CorrectBench 2510.16062, Li 2601.00828 | 검출·수정·성공을 분리해 본 단일 에이전트 선행. 이 논문은 이를 리뷰어-풀이자 인터페이스로 확장 |
| 과정 인식 평가 | AgentBench, AI Agents That Matter(2407.01502), MAST(2503.13657) | 최종 정답만 보지 않는 평가의 근거 |

저자가 새로 쓴 용어(NeglectRate, TryButFailRate, Reviewer-Solver Coupling, ReviewerGuidedRepairRate, MisleadingResistance)는 표 7이 스스로 "new"라고 표시합니다. 단일 에이전트 "self-correction blind spot"(Tsui 2025)의 다중 에이전트 판입니다.

## 2. 구성 요소별 출처

- 벤치마크: Omni-MATH(Gao 등, 2410.07985)와 Omni-MATH-2(Ballon 등, 2601.19532), 모두 MIT(데이터 카드 기준).
- 행위자·평가자: openai/gpt-oss-120b(Apache 2.0).
- 프레임워크: AgentVerse 계열 코드(저장소 `src/agentverse`).
- 통계: Wilson, Newcombe 구간, 문항 묶음 부트스트랩(저자 스크립트, 공개 파일에는 문항별 트레이스 트리가 없어 실행 불가).

## 4. 자료 표

| 항목 | 값 |
|---|---|
| 코드 | github.com/ChihHsuan-Yang/NeurIPS26_Precise-but-Uncoupled, Apache-2.0, 별 1, 마지막 push 2026-10-31, 커밋 `512791983c3c`, 크기 약 7 MB(clone 79 MB) |
| 데이터 | HF `AgentsSci/NeurIPS26_Precise-but-Uncoupled`, 라이선스 composite(MaScQA 비상업, LAB-Bench SA·학습 금지 요청), 마지막 수정 2026-09-24 |
| 공개 시점 | 논문 본문은 "기관 승인 뒤 공개"라고 적었고 arXiv v1은 저장소를 링크하지 않습니다 |
| 같은 저자의 자매 자료 | `AgentsSci/AAAI_Wrong-but-Useful`(arXiv:2608.14375, 오답이어도 유용한 메시지), SciAgentTrace 데이터셋. 이번 분석에서는 열어보지 않았습니다 |
