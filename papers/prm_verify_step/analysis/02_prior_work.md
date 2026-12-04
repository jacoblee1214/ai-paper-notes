# 02. 계보와 관련 자료

## 1. 앞선 연구 (이 논문의 구성 요소별 출처)

| 구성 요소 | 출처 | 이 논문에서 바뀐 점 |
|---|---|---|
| 검증기로 best-of-N 선택 | Cobbe et al. 2021, arXiv:2110.14168 (GSM8K, 토큰 수준 검증기) | ORM은 이 방식 그대로(부록 E). 모델이 GPT-4급으로 커지고 MATH로 옮김 |
| 결과 대 과정 감독 비교 | Uesato et al. 2022, arXiv:2211.14275 (GSM8K). 최종 정답 오류율은 비슷하고 추론 오류는 과정 감독이 낮음 | 더 어려운 데이터, 더 많은 라벨, 더 큰 모델에서 최종 정답률 차이가 생긴다고 주장(§7.1). Uesato의 결과와의 충돌은 "라벨 양의 차이"로 설명(그림 4a의 추세) |
| 다수결 기준선 | Wang et al. 2022 (자기 일관성), Lewkowycz et al. 2022 (Minerva) | 강한 기준선으로 포함. RM-가중 투표(Li et al. 2022, Uesato 2022)는 이득 없음(§3) |
| 합성 감독 | Gao et al. 2022, arXiv:2210.10760 (보상 모델 과적화) | 큰 RM이 작은 RM을 감독. 같은 틀의 변형(§7.2) |
| 과정 감독의 정렬 논거 | Stuhlmüller & Byun 2022 ("Supervise process, not outcomes") | §6.2 "음의 정렬 세금" |

## 2. 가까운 대안과 이후 연구 (논문 이후)

모두 초록 수준으로만 읽었다(`04`에서 판정 수준을 적음).

| 연구 | 번호 | 이 논문과의 관계 |
|---|---|---|
| Math-Shepherd | arXiv:2312.08935 (2023-12) | 사람 라벨 없이 자동으로 과정 라벨(후속 완성에서 정답에 도달하는 비율). 검증과 단계별 PPO 두 용도 |
| OmegaPRM | arXiv:2406.06592 | 이진 탐색 MCTS로 첫 오류를 찾아 150만 주석을 자동 수집. MATH500 51→69.4 (Gemini Pro) |
| Scaling LLM Test-Time Compute | arXiv:2408.03314 (101번 `../ttc_scaling/`) | PRM 탐색 효과가 문제 난이도와 예산에 따라 달라짐. 집계에서 곱이 나쁨 |
| Rewarding Progress (PAV) | arXiv:2410.08146 | 단계 보상을 "진행도"(앞/뒤의 정답 가능성 변화)로 정의하고 별도 증명 정책으로 측정. ORM 대비 탐색 정확도 8%↑ |
| Generative Verifiers | arXiv:2408.15240 (ICLR 2025) | 판별 점수 대신 다음 토큰 예측으로 검증, 검증 시 다수결로 계산 확장 |
| ProcessBench | arXiv:2412.06559 (ACL 2025) | 3,400건 경쟁·올림피아드 수준에서 오류 단계 찾기. 기존 PRM은 GSM8K·MATH 밖으로 일반화 못 한다고 보고 |
| The Lessons of Developing PRMs | arXiv:2501.07301 | 몬테카를로 자동 라벨이 사람·LLM 판정보다 나쁘고, best-of-N 평가는 "맞는 답 틀린 과정" 풀이를 용인하는 편향이 있다고 주장 |
| DeepSeek-R1 | arXiv:2501.12948 (100번 `../deepseek_r1/`) | 대규모 RL에서 PRM을 쓰지 않은 이유를 서술(이득이 비용에 못 미침). 수치 없음 |

## 3. 공개 자료

| 항목 | 값 (2026-12-04, `gh api`) |
|---|---|
| 저장소 | github.com/openai/prm800k, 라이선스 MIT, 별 2,153, 마지막 push 2023-06-01, 커밋 `7ecc794` |
| 파일 | `data/phase1_train.jsonl` 7.9 MB, `phase1_test.jsonl` 0.8 MB, `phase2_train.jsonl` **456 MB**, `phase2_test.jsonl` 12.2 MB (모두 Git LFS), `math_splits/test.jsonl` 0.4 MB(500문항), `train.jsonl` 10.9 MB, 라벨 지침 PDF 2개 (3.3 MB, 1.9 MB), `grading/grader.py` |
| 없는 것 | 학습 코드, PRM·ORM 가중치, 생성기 풀이(균일 표본)와 그 점수, 그림 3·4·6의 원자료 |
| 이 분석이 받은 것 | 위에서 50 MB 이하인 `phase1_*`, `phase2_test`, `math_splits/test`(`data/`, gitignore). LFS 해시 일치 확인 |

저장소의 `pre_generated_verifier_score`는 **능동 학습으로 고른 풀이**의 점수(그 시점 PRM)뿐이다. 그림 3의 균일 표본 1,860개 풀이는 없다.

## 4. 이 저장소의 다른 분석과의 관계

- `../deepseek_r1/` (100): PRM 실패 서술(부록 G.2)이 수치 없는 서술이라는 우리 판정(`03` §5.1). 이 논문은 그 서술이 반박하려는 대상(PRM의 이득)의 원 근거다. 두 인용 카드를 같이 읽어야 "PRM은 효과가 없다"가 아니라 "소규모 best-of-N에서는 PRM이 낫고 대규모 RL에서는 DeepSeek이 비용 대비로 채택하지 않았다"로 쓸 수 있다.
- `../ttc_scaling/` (101): PRM을 검색에 쓴 후속. PRM 곱 집계가 마지막 단계 점수보다 약 10%p 낮다는 결과(101 README 4번)는 이 논문 표 4(곱 78.2 대 최솟값 77.6, 차이 3문항)와 직접 모순은 아니다. 비교 대상이 다르다(101은 곱 대 마지막 단계 점수, 이 논문은 곱 대 최솟값)(`04` C5).
- `../cannot_self_correct/` (6), `../self_repair/` (1): 외부 신호 없는 자기 검증은 한계가 있다는 쪽. 이 논문은 외부 학습 검증기(사람 라벨)가 어디까지 가는지를 보여 주는 반대편 근거.
- `../critique_mechanism/` (261), `../precise_uncoupled/` (정밀도와 반영의 분리), `../reward_hacking_bench/` (258), `../hack_verifiable_envs/`: 검증기·비판의 정밀도가 최종 행동 개선과 이어지지 않거나, 검증기를 악용하는 문제. 이 논문의 "검증기 품질이 상한을 정한다"의 반대 조건을 다룬다.
- `../upward_deception/`: 에이전트가 실패를 숨기고 보고하는 문제. 검증기가 틀릴 때 선택이 오답으로 기운다는 이 분석의 식(`03` §3)이 말하는 "오수락이 있는 검증기로 고르면 N이 클 때 오답이 뽑힌다"는 위험과 같은 부류다.
