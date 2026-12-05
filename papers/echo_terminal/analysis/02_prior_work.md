# 02. 계보와 관련 분석

## 1. 계보

ECHO는 세 갈래가 만나는 자리에 있습니다. 아래 출처는 논문 §1, §6의 서술과 참고문헌이고, 원문을 따로 열어 본 것은 없습니다(웹 검색 0회, 논문과 공식 저장소만 읽음).

| 갈래 | 선행(논문이 든 것) | ECHO가 가져온 것 / 바꾼 것 |
|---|---|---|
| 월드 모델 학습 | Ha와 Schmidhuber 2018, Dreamer 계열(Hafner 2020, 2021, 2025), MuZero 계열(Schrittwieser 2020, Ye 2021), 체현 에이전트의 세계·행동 모델(Wang 2025, Ye 2026) | 동역학 모델을 계획·상상·탐색에 쓰는 대신 **정책 자신의 언어 모델 헤드**가 관찰 토큰을 예측하게만 하고 추론 때 시뮬레이션을 쓰지 않음 |
| 모델 프리 RL의 보조 예측 | UNREAL(Jaderberg 2017), 호기심(Pathak 2017), SPR(Schwarzer 2021), Kwon 2024 | 보조 예측 손실의 아이디어를 **텍스트 관찰 토큰**에 적용. 목표는 별도 인코더·잠재 상태가 아니라 이미 롤아웃에 있는 토큰 |
| LLM 에이전트의 환경 신호 | CWM(FAIR CodeGen 2025: 파이썬·Docker 궤적으로 큰 모델을 따로 학습), 초기 경험으로 학습(Zhang 2025), RL via Self-Distillation(Hübotter 2026), RLTF(Song 2026: 판정자가 만든 비평을 보조 손실로 예측), OpenClaw-RL(Wang 2026: 다음 상태 신호를 판정자로 스칼라 보상이나 힌트 증류로) | 판정자·비평·증류 없이 **환경의 문자 그대로의 응답**을 예측하고, 별도 코퍼스·사전학습 단계 없이 **온폴리시 GRPO 안에** 넣음 |
| 다중 턴 에이전트 RL 안정화(직교) | SkyRL, SimpleTIR(void 궤적 필터), DAPO(overlong 필터, clip-higher), ArCHer | ECHO는 이들 위에 병렬 지도 손실을 더하는 것이고 정책 기울기 자체는 건드리지 않음(§3.1). KL 정규화와의 조합은 논문에서 돌려 보지 않음 |

관찰 토큰을 SFT 손실로 다루는 일반 아이디어(관찰에 대한 언어 모델링)는 새롭지 않고, ECHO의 구체적 기여는 "GRPO의 같은 순전파·같은 롤아웃에서 행동 토큰과 관찰 토큰에 두 마스크를 쓰고 λ 하나로 섞는다"는 단순한 결합과 그 실증입니다.

## 2. 가까운 대안과 차이

- **RLTF(Song 2026), OpenClaw-RL(Wang 2026):** 다음 상태 신호를 쓰지만 판정자가 만든 텍스트(비평, 힌트)를 거칩니다. ECHO는 판정자가 없어 구현이 단순한 대신 신호가 "환경 응답의 분포"이지 "무엇이 틀렸는가"의 진단이 아닙니다.
- **CWM:** 관찰·행동 궤적을 큰 규모로 사전·중간 학습해 코드 월드 모델을 만듭니다. ECHO는 RL 중 보조 손실이라 비용은 작지만 "월드 모델"이라 부를 만한 시뮬레이션 능력은 CE 하나로만 보였습니다(`03` §6).
- **Reflexion류(`../reflexion/`, `../score_self_correct/`, `../critic/`):** 실패를 문맥(반성 텍스트)이나 다회차 RL의 구조로 활용합니다. ECHO는 파라미터 갱신에서 실패 관찰을 쓰고 추론 때 실패 정보를 새로 주지 않습니다. 이 점이 아래 3절 05 연결에서 중요합니다.


`ls`로 폴더가 있음을 확인한 것만 적습니다. 각 폴더 README 인용 카드를 읽었고 아래는 관계입니다.

| 폴더 | 관계 |
|---|---|
| `../reflexion/`, `../self_repair/`, `../cannot_self_correct/`, `../self_correction_survey/` | 실패 신호의 활용은 추론 시 문맥(반성·자기 피드백)과 외부 신호가 있어야 수정된다는 결론. ECHO는 같은 "실패 정보 활용"을 훈련 시 손실로 옮긴 것이고 자기 수정 능력을 따로 재지 않음 |
| `../score_self_correct/`(121), `../critic/`(122) | 수정 학습을 다회차 RL로 구성(SCoRe)한 가장 가까운 훈련 시 선행. ECHO는 수정 행동을 보상하지 않고 관찰을 예측하게 함 |
| `../swe_agent/`, `../openhands/`, `../agentless/`, `../swe_bench/` | 터미널·셸 기반 코딩 에이전트와 하네스. ECHO의 훈련 하네스(첫 명령만, 16턴)와 TB2 평가 하네스(Terminus 2)가 달라서 `../swe_agent/`의 "인터페이스가 점수를 바꾼다"가 직접 적용됨 |
| `../agentic_eval_randomness/`, `../eval_error_bars/`, `../computer_use_precipice/`, `../statistical_precipice/` | 단일 실행 에이전트 RL 결과의 표본 오차와 군집 설계 효과. `03` §3의 DEFF 민감도 설계가 여기서 옴 |
| `../confidence_dichotomy/`, `../edgewise/`, `../agent_baton/` | 도구 사용 에이전트의 RL(보상 설계, 위임) 사례. ECHO도 GRPO 변형이라 "단일 실행, 기준선 선택"이 같은 약점으로 나옴 |
| `../sherloc/`, `../reskill/`, `../pararecover/`, `../agentdebug/` | 진단·귀인을 수리에 주입. ECHO는 진단을 만들지도 주지도 않고 모델 안으로 관찰을 흡수 |
| `../hack_verifiable_envs/`, `../trace_reward_hacking/`, `../impossiblebench/` | 검증 가능한 환경에서 보상 해킹. ECHO의 §5.5 "검증기 없는 적응"은 보상 해킹 면에서는 안전하지만(보상이 없음) 정책이 무엇을 배우는지에 대한 독립 점검이 없음 |

## 4. 자료 표

| 항목 | 내용 |
|---|---|
| 논문 | arXiv:2605.24517v1 (2026-05-23), 라이선스 `arxiv.org/licenses/nonexclusive-distrib/1.0/` (2026-12-06 abs 페이지 확인) |
| 공식 코드 | `microsoft/echo-rl`, MIT(GitHub API), 별 70, 포크 10, 만든 날 2026-05-13, 마지막 push 2026-05-26, 크기 3.4 MB, 커밋 `f4c3c7ec`(클론 깊이 1), 열린 이슈 2건(데이터 공개 요청, 기울기 클립 0.2의 이유) |
| 기반 | SkyRL(커밋 `43aab097`에서 패치) + Harbor(터미널 태스크 백엔드), vLLM 생성, FSDP |
| 데이터 | 학습 코퍼스(train8770, val100) 비공개, Endless Terminals와 OpenThoughts-Agent-v1-RL은 공개 출처 |
| 가중치 | 공식 체크포인트를 찾지 못함(HF API 검색 `microsoft/echo` 결과에 모델 없음). 제3자가 ECHO 이름으로 올린 LFM2.5 어댑터와 롤아웃이 있으나 논문의 모델이 아니라 인용하지 않음 |
| 결과 파일 | 과제별·롤아웃별 결과 파일 없음(저장소에 `echo.pdf`, `echo.gif`, 코드, 설정만 있음) |
