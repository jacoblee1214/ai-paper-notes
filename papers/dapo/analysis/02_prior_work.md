# 02. 계보와 관련 분석

## 1. 계보와 구성 요소별 출처

| 구성 | 출처(논문 참고문헌 번호 또는 코드 주석) | 이 논문이 한 일 |
|---|---|---|
| 클립 대리 목적 | PPO [21] | 클립 범위를 상한·하한으로 분리(ε_high) |
| 그룹 상대 이점, 비판자 없음 | GRPO [38] (DeepSeekMath) | 기준선으로 채택하고 KL 항 제거(§2.3) |
| 규칙 기반 검증 보상 | DeepSeek-R1 [2], 정리 증명·코드·수학 선행 [30–37] | 정답 일치 ±1(식 7). 정수 답으로 변환해 파서 오류를 줄임(§3.5) |
| 이중 클립 | Ye 외, arXiv:1912.09729 (verl `core_algos`의 주석) | **논문에 없고 공개 스크립트에 `clip_ratio_c=10.0`으로 켜져 있음**(`04` D2) |
| 길이 정규화(표본 평균 대 토큰 평균) | GRPO 식 5의 1/\|o_i\| | 토큰 단위로 바꿈(식 12). 같은 시기 Dr. GRPO가 같은 항을 편향으로 분석함(arXiv:2503.20783, 이 저장소 187번) |
| 필터링 | 그룹 정답이 모두 같은 프롬프트 제거(식 11) | "Dynamic Sampling"이라 이름 붙이고 배치를 다시 채움. 같은 아이디어를 선행 문헌이 어떻게 썼는지는 논문에 인용이 없음 |
| 길이 벌점 | 길이 초과 벌점은 R1 등에서 비공개 | Soft Overlong Punishment(식 13) |

**새로 더한 것**으로 주장하는 것은 위 네 기법의 조합과 공개 구현입니다. 우리 판단으로 개별 기법 중 새로운 것은 Clip-Higher(분리된 ε)와 Overlong Reward Shaping이고, Token-level Loss와 Dynamic Sampling은 구현 선택에 이름을 붙인 성격이 큽니다(선행 문헌 전수 조사는 하지 않음).

## 2. 가까운 대안 (이후 문헌, 초록 수준으로 확인)

arXiv API로 제목과 초록을 확인한 것만 적습니다(2026-12-26).

- **Dr. GRPO**(arXiv:2503.20783): GRPO의 최적화 편향이 응답 길이, 특히 오답의 길이를 인위적으로 키운다고 분석하고 편향 없는 변형을 제안. DAPO의 토큰 단위 손실과 같은 항을 다른 방향에서 고침(`03` §5).
- **The Entropy Mechanism of RL for Reasoning LMs**(arXiv:2505.22617): 엔트로피 변화가 행동 확률과 로짓 변화의 공분산으로 결정된다고 유도하고, 공분산이 큰 토큰의 갱신을 제한해 엔트로피를 관리. DAPO는 같은 현상(엔트로피 붕괴)에 클립 범위로 대응.
- **Skywork-OR1**(arXiv:2505.22312): 엔트로피 붕괴를 별도로 조사하고 "조기 붕괴를 막는 것이 시험 성능에 중요"하다고 보고.
- **Spurious Rewards**(arXiv:2506.10947): GRPO의 클립 항에 "클리핑 편향"이 있어 무작위 보상으로도 Qwen2.5-Math의 성능이 오르고, 이 효과는 모델에 크게 의존한다고 보고. 클립 범위를 만지는 Clip-Higher와 Qwen 계열 한 모델에서만 검증했다는 점(§4)을 함께 읽어야 할 근거.
- **Group Sequence Policy Optimization (GSPO)**(arXiv:2507.18071): 토큰 단위 중요도 비율 대신 시퀀스 우도 비율로 클리핑·최적화.
- **MiniMax-M1의 CISPO**(arXiv:2506.13585): 토큰 갱신이 아니라 중요도 가중치를 클립.
- **Beyond the 80/20 Rule**(arXiv:2506.01939): 엔트로피가 높은 소수 토큰(분기점)이 RLVR을 좌우하고 그 토큰에만 그래디언트를 줘도 성능이 유지됨.
- **ProRL**(arXiv:2505.24864): KL 제어와 참조 정책 재설정으로 장기 RL이 기본 모델이 못 푸는 문제까지 푼다고 보고(DAPO는 KL 항을 뺌).

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `deepseek_r1/` | 비교 기준선(DeepSeek-R1-Zero-Qwen-32B 47.0, 표 16)의 출처. 그쪽 분석은 이 기준선이 학습률 2e-6, KL 0.001, 최대 길이 32,768, 단일 실행으로 튜닝되지 않았음을 적었습니다. DAPO의 "50% 단계" 비교는 이 약한 기준선 대비입니다(`03` §6) |
| `nemotron_cascade/` | 다단계 RL 후학습의 단계별 절제. 같은 문제(단계마다 한 번의 실행, 구간 없음, 체크포인트 선택 기준 없음)가 반복됨 |
| `negative_only_po/` | GRPO를 기준선으로 쓰는 RLVR 논문. 이점 정규화(표준편차로 나눔)와 프롬프트 가중의 효과를 기대 갱신 식으로 분해한 것이 이 논문의 표준편차 정규화와 같은 구조에 닿음 |
| `self_distilled_rlvr/` | 다른 RLVR 레시피. 같은 4축 |
| `statistical_precipice/`, `eval_error_bars/`, `signal_and_noise/`, `quantifying_variance/` | 30문항 벤치마크와 단일 실행의 불확실성을 보는 틀. `03` §2–3의 표본 오차 분해가 여기에 기댐 |

## 4. GitHub·자료 표 (2026-12-26 확인)

| 자료 | 위치 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 저장소 | github.com/BytedTsinghua-SIA/DAPO | GitHub API에 없음(`eval/math_dapo.py` 머리에 Apache-2.0 고지) | 별 약 1,970, 마지막 push 2025-05-11, 3.3 MB. 학습 코드는 없고 평가 스크립트, AIME 2024 parquet(30문항 × 32 = 960행), README |
| 학습 코드 | github.com/verl-project/verl-recipe `dapo/` | Apache-2.0 | 실행 스크립트 `run_dapo_qwen2.5_32b.sh`와 트레이너. 재현 커밋은 `REQUIRED_VERL.txt`의 4f80e46 (verl). 분석에 쓴 recipe 경로 커밋 550c887(2026-12-17) |
| 프레임워크 | github.com/verl-project/verl | Apache-2.0 | 별 약 24,700, `core_algos.py`의 손실 집계·클립 코드를 읽음. 논문 당시와 달라진 현재 코드 |
| 데이터 | HF `BytedTsinghua-SIA/DAPO-Math-17k`, `AIME-2024` | 확인 안 함 | 받지 않음(크기만 확인 대상) |
| 가중치 | HF `BytedTsinghua-SIA/DAPO-Qwen-32B` | 확인 안 함 | 받지 않음(32B 모델) |
| 학습 기록 | W&B `verl-org/DAPO Reproduction on verl` | 해당 없음 | 공개 곡선이 있으나 이 분석에서 열지 않음 |
