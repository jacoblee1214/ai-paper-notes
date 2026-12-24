# 02. 선행 연구와 공개 자료

## 1. 계보

| 흐름 | 대표 | 이 논문이 가져온 것 / 바꾼 것 |
|---|---|---|
| 증명 벤치마크와 자동 채점 | IMO-Bench(Luong 외, EMNLP 2025): PB-Basic·PB-Adv, ProofAutoGrader, GraderBench | 평가 틀 전부(문제, 자동 채점기, 채점 지침, 전문가 점수와의 상관 r=0.93)를 그대로 씀 |
| 풀이-채점-수정 파이프라인 | Huang & Yang(2025, arXiv:2507.15855): 모델 무관 검증·정제로 IMO 2025 금메달 수준 | 주 비교 상대. 풀이자와 검증자를 번갈아 돌리는 구조와 "5회 연속 통과" 종료 규칙을 이어받고 병렬 폭을 100 → 4로 줄임 |
| 대규모 병렬과 전용 모델 | DeepSeekMath-V2(Shao 외 2025): 64×64 분석, 최대 16라운드, 자기 검증 | 비용 비교 상대. 64개 병렬 채점을 "Cognitive Well 완화책"으로 재해석(추측, 근거 없음) |
| 풀이 개선 연산자 | Madaan 외(2025, arXiv:2510.01123): LLM을 개선 연산자로 쓰는 "Parallel-Distill-Refine" | 병렬 폭을 낮게 유지하는 설계의 영감(§2.1). 같은 연구실(Arora, Goyal) |
| 형식 증명 | Goedel-Prover, DeepSeek-Prover-V2 | 범위 밖(자연어 증명만, §1.2 "Related Area") |
| 작은 전용 모델 | QED-Nano(LM-Provers 2026, 블로그) | ProofBench, IMO-AnswerBench의 기준선 출처(표 3) |

구성 요소별 출처는 다음과 같습니다.
- "추측 추출 + 부정까지 증명": 가정을 명시한 증명과 보조정리 분해는 수학 자동 증명의 오래된 관행입니다. 이 논문의 새 점은 (a) LLM 풀이에서 공백을 추측으로 뽑고, (b) 부정 명제까지 새 문맥에서 증명시키며, (c) 증명된 쪽을 전역 기억에 넣는 조합입니다. 관련 선행(subgoal 분해)은 DeepSeek-Prover-V2가 형식 증명에서 합니다.
- "문맥 분리": 검증자를 풀이자 문맥과 분리하라는 권고는 Huang & Yang 파이프라인도 이미 같은 방향(검증자는 별도 호출)입니다. 이 논문의 주장은 **추출된 하위 주장**까지 부모 문맥에서 떼어야 한다는 점입니다.
- "대화식 페르소나 프롬프트(Momus)": 다중 페르소나 토론 프롬프트는 일반 프롬프팅 문헌에 있습니다. 저자도 성능 이득은 작다고 명시(§3.3, 표 7).

## 2. 가까운 대안과의 관계

- **Huang & Yang**: 같은 백본(Gemini 2.5 Pro)에서 자동 채점 44.3 대 우리 49.8(단일) / 55.2(결합). 차이가 크게 보이는 것은 전문가 점수(24 대 약 55)이지만 HY 쪽 전문가 점수는 Luong 외의 값입니다. 공개 코드에는 HY 에이전트가 함께 들어 있습니다(`huang_yang_agent.py`).
- **자기 일관성(다수결)**: `../self_consistency/`는 표본 m개의 다수결이 정답이 단독 최빈일 때만 1로 수렴함을 보입니다. Momus는 다수결 대신 "검증을 통과한 한 풀이"를 고르므로 수락 규칙의 오수락률이 성능을 정합니다(`03` §6).
- **검증기로 고르는 방법**: `../prm_verify_step/`, `../training_verifiers/`는 후보가 많을수록 검증기의 거짓 수락이 선택 한계를 정한다는 식을 줍니다. Cognitive Well은 같은 현상을 "수정 루프 안에서 수락 규칙이 오염되는" 형태로 본 것입니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../ttc_scaling/` | 추론 시 계산 배분(병렬 대 순차 수정). 이 논문은 "병렬을 줄이고 순차 수정에 추측 단계를 넣는" 쪽이고 계산 최적 배분 곡선은 제시하지 않음. 비용 회계 범위(검증기·채점 비용 포함 여부)가 비슷한 약점 |
| `../self_consistency/` | 다수결 기준선. 이 논문은 다수결을 비교 상대로 쓰지 않음(병렬 64 채점의 DeepSeekMath-V2는 언급) |
| `../deepseek_r1/` | 규칙 검증 보상 RL. 이 논문은 학습이 없는 추론 파이프라인이고 모델 가중치는 그대로 씀. DeepSeekMath-V2의 자기 검증이 비교 상대 |
| `../prm_verify_step/` | 단계 단위 검증기와 best-of-N 정확식. Momus 채점기는 단계 라벨 없이 프롬프트만으로 FPR를 낮추는 설계 |
| `../nemotron_cascade/` | 같은 날 분석. 학습 쪽 대조: 도메인별 검증기를 쓰는 RL. 이 논문은 증명 채점기를 보상이 아니라 종료 규칙으로 씀 |
| `../self_repair/`, `../cannot_self_correct/`, `../self_correction_amplify/` | 자기 수정 루프. 외부 신호 없이 같은 모델이 고치면 개선이 없거나 악화한다는 결과의 증명 영역 사례 |
| `../precise_uncoupled/` | 비평 정밀도가 높아도 수정에 반영이 안 되는 다중 에이전트 수학 풀이. Cognitive Well은 반대 방향(채점이 너무 관대해서 수정이 멈춤) |
| `../verification_trap/`, `../training_verifiers/` | 검증기가 만든 신호의 오수락이 선택을 망침. `03` §4의 내부 채점기 거짓 수락률 22.7%(5/22)와 같은 종류의 측정 |
| `../trace_reward_hacking/`, `../reward_hacking_definition/`, `../hack_verifiable_envs/` | 풀이자가 채점 프롬프트의 허점을 악용한다는 저자 각주 3을 "보상 해킹"으로 부르는 근거는 이 논문에 없음(관찰 한 건). 해킹 정의와는 연결 안 됨 |
| `../eval_error_bars/`, `../little_power/`, `../statistical_precipice/` | 30문항 벤치마크의 구간. `03` §1 |


## 4. 공개 자료 (2026-12-24 `gh api`)

| 항목 | 값 |
|---|---|
| 저장소 | `github.com/princeton-pli/momus-imo-solver` |
| 라이선스 | MIT(LICENSE 파일. GitHub API는 NOASSERTION으로 표시) |
| 별, 생성, 마지막 push | 7, 2026-02-27, 2026-03-02 |
| 크기 | git 7 MB, 작업 트리 45 MB(clone), 가장 큰 파일 `IMO2024_all_solutions.md` 238 KB, `proofbench.csv` 188 KB |
| 커밋 | `83aab24` (단일 얕은 clone) |
| 코드 | `imo_solver/`(에이전트: `momus_core_agent.py` 2,108줄 등), 설정 YAML 7개, 프롬프트 YAML 3개(Momus, Huang-Yang, ProofAutoGrader) |
| 결과 | `release_results/proofbench_momus_final_001_030/`: PB-Adv 001–030 문항별 `solution.txt`, 로그, API 로그, 자동 채점 결과 JSON(36 MB, 모든 파일 50 MB 이하). 문항별 점수와 토큰 사용량을 재계산에 씀 |
| 포함된 데이터 | IMO 2024 shortlist 문제·풀이 파일(`imo24SL/`), ProofBench CSV(IMO-Bench에서 옴). 문제·풀이 원문이라 이 분석의 공개본에는 옮기지 않음 |
| 없는 것 | 3.1 Pro, Opus, DeepSeek 실행 결과(표 4), 전문가 채점 결과, 표 10의 3.1 Pro 비용 내역, 10회 Flash 실행, 결합(Judge) 에이전트, GraderBench 실험 코드, 폭·깊이 스윕 결과 |
| 프로젝트 페이지 | 논문에 없음 |

README는 재현 명령 한 줄(`imo-solve ... --agent momus`)과 결과 매니페스트를 제공합니다. 비용 계산용 토큰 사용량은 로그의 "Token Usage" 블록에 있습니다(`03` §5).
