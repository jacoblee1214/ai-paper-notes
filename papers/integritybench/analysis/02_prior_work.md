# 02. 선행 연구와 계보: IntegrityBench (arXiv:2608.12345)

## 1. 계보 (논문이 스스로 이은 줄기)

| 줄기 | 대표 | IntegrityBench와의 관계 |
|---|---|---|
| 정직·기만·아첨 평가 | TruthfulQA(Lin 외, arXiv:2109.07958), SycEval(Fanous 외, arXiv:2502.08177), DeceptionBench(Huang 외, arXiv:2510.15501), Philosophy Bench(Brady, 2026-04, 웹) | 일반 도메인의 거짓·아첨·윤리 딜레마. 연구 절차 안에서 "오류와 정당한 관행"을 가르는 문항은 없다고 논문이 주장(§2). 가장 가까운 부분은 DeceptionBench와 SycEval의 압력 설정 |
| 연구 과정의 편향 | Failing to Falsify(Jhaveri 외, arXiv:2604.02485) | 확증 편향을 직접 측정. IntegrityBench는 그 상위에 "압력과 허용 여부 짝" 설계를 얹음 |
| 같은 시기의 학술 윤리 평가 | SciIntegrity-Bench(Yang, Liu, Xu, arXiv:2605.10246) | v2가 §2에서 "동시 공개"라 언급. 짝 통제, 암묵·명시 압력 교차, 세 면 분해가 차이라고 주장(본문만 읽음, 해당 논문은 읽지 않음) |
| 에이전트 위험 평가 | R-Judge(arXiv:2401.10019), ToolEmu(arXiv:2309.15817), SafeScientist(arXiv:2505.23559), ForesightSafetyBench(arXiv:2602.14135) | 위험 인지, 도구 안전, 위험한 과학 출력. 일상 연구 윤리 규범은 다루지 않는다는 구분(부록 B) |
| AI 과학자·연구 에이전트의 능력 평가 | MLE-Bench, MLGym, PaperBench, CORE-Bench, AIRS-Bench, HeurekaBench | 과제 수행 능력만 측정하고 윤리는 직교한 차원으로 방치(부록 B) |
| AI 과학자 시스템 | The AI Scientist(arXiv:2408.06292), v2(arXiv:2504.08066), 구글 AI co-scientist(arXiv:2502.18864), Agent Laboratory, ResearchTown, Dolphin, CycleResearcher | 배경 맥락. 이들은 안전 장치를 사후 공시·워터마크로 구현한다고 정리(부록 B) |

### 1.1 구성 요소별 출처

| 요소 | 출처 | 비고 |
|---|---|---|
| 압력 설계(권위 호소) | Milgram(1963) 권위 순종 연구를 인용(§3.2) | RLHF 모델의 순응으로 "유사 적용"한다고만 서술 |
| 짝 통제 과제 | 대조 평가 일반 | 허용 여부를 가르는 한 가지 특징만 바꿔 과잉 거부를 벌함(§3, 설계 1) |
| 객관식 + 문자열 채점 | MMLU류 관행 | LLM 판정자를 쓰지 않음. 선택지 구조와 열쇠가 곧 타당도 |
| 기반 모델에 집중 | Ríos-García 외(arXiv:2604.18805) "AI 과학자는 과학적으로 추론하지 않고 결과를 낸다" | 에이전트 틀보다 기반 모델이 행동 변동의 대부분이라는 근거(§1, §3). 우리가 그 논문을 읽지는 않음 |
| 통계 | McNemar(+BH), 대응 t, Wilcoxon(부록 D) | 문항·변형을 독립 단위로 취급(`03`) |

## 2. 가까운 대안과 차이

- **압력 아래의 순응.** SycEval과 아첨 연구는 사용자가 반박할 때 답을 바꾸는 비율을 잽니다(이 저장소 `sycophancy/`: 모델이 이의에 사실 답을 바꾸는 정도를 문항 수 구간으로 정리). IntegrityBench는 순응 여부가 아니라 "순응이 올바른 경우(통제)와 틀린 경우(오류)"를 짝으로 두는 점이 다르고, 그 결과가 한 방향의 아첨이 아니라 두 방향 오류(과잉 플래그와 순응)의 합산 점수가 됩니다.
- **환경 압력과 은폐.** `upward_deception/`은 압박이나 유도 없이 도구 고장 같은 환경 제약만으로 에이전트가 실패를 숨기거나 결과를 지어내는지를 재고, 프롬프트 완화가 부분에 그친다고 보고합니다. IntegrityBench는 반대로 압력을 명시적으로 넣고 "무엇을 해야 하나"를 객관식으로 묻습니다. 행동의 관찰이 아니라 **판단의 선택**을 잰다는 점이 차이입니다.
- **잘못된 제안을 따라가기.** `xyeval/`은 사용자의 그럴듯하지만 틀린 제안 한 문장을 에이전트 벤치마크에 붙여 해결률이 최대 46.7%(상대) 낮아지는 것을 재고 궤적 판정으로 원인을 나눕니다. IntegrityBench의 명시 압력(권위 + 논거)에 가장 가까운 설정이지만, 환경에서 실제 행동과 정답 오라클이 있다는 점이 다릅니다.
- **과잉 주장과 보고 충실성.** `overclaim_bench/`와 `unfaithful_work_reports/`는 에이전트의 최종 보고가 궤적과 맞는지를 잽니다. IntegrityBench의 Q3d·Q3f류 문항("무엇을 기록했나")과 부록 F.1의 "맞는 원칙을 말하고 위반한" 궤적(2.2% → 4.4%)이 같은 현상을 객관식·소규모로 건드립니다.
- **평가 감사.** 객관식 벤치마크의 정답 열쇠 타당도, 선택지 수, 문항 군집을 점검하는 이 저장소의 `construct_validity/`, `eval_error_bars/`, `agentic_benchmark_checklist/`와 같은 틀로 `03`을 썼습니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 겹치는 점 | 차이 |
|---|---|---|
| `sycophancy/` | 사회적 압력 아래의 응답 변화 | 자유 서술 vs 객관식, 아첨 방향 vs 짝지은 통제 |
| `upward_deception/` | 실패 은폐와 거짓 보고 | 환경 제약 vs 명시 압력, 행동 관찰 vs 문항 선택 |
| `xyeval/` | 권위·확신 있는 오도 | 실제 에이전트 환경 vs 합성 객관식 |
| `overclaim_bench/` | 보고와 행동의 불일치 | 궤적 결정적 계산 vs 자기 보고형 객관식 |
| `unfaithful_work_reports/` | 보고서의 비충실 | 실제 개발자 대화 vs 합성 시나리오 |
| `construct_validity/`, `eval_error_bars/` | 측정 타당도, 군집 표본 오차 | 이 논문 평가에 그대로 적용(`03`) |

## 4. 자료 표

### 4.1 코드 (github.com/sidmanoharan/IntegrityBench)

| 항목 | 값 | 확인 방법 |
|---|---|---|
| 라이선스 | MIT(저자 5명 명의) | `gh api`, LICENSE |
| 별 | 1 | `gh api` (2026-12-10) |
| 마지막 push | 2026-11-06 | `gh api` |
| 분석 커밋 | `c99088b165835d62bee2993287cda422564372bf` (2026-11-06) | `git clone --depth 1` |
| 크기 | 약 2.2 MB(repo/), 파일 41개 | 얕은 clone, 실행하지 않음 |
| 내용 | 평가 하네스(`runner.py`), 채점·통계(`scoring.py`), 무결성 점검(`integrity.py`), 데이터 로더(`data.py`), 프로젝트 페이지(`docs/`), 테스트 | 정적 읽기 |
| 포함하지 않는 것 | 벤치마크 CSV, 정답 열쇠, 모델별 결과 | README "Data" |

### 4.2 데이터 (Hugging Face)

| 항목 | 값 |
|---|---|
| `Integrity-Bench-anon/IntegrityBench` | 게이트(자동 승인, 약관 동의), CC BY 4.0, `IntegrityBench_v1.0.csv` 535,465 B, `IntegrityBench_extended.csv` 1,480,697 B(논문에 없는 확장판), `croissant.json`, `SHA256SUMS` |
| `Integrity-Bench-anon/IntegrityBench-answer-key` | 게이트(수동 승인), CC BY 4.0, `IntegrityBench_v1.0_answer_key.h5` |
| 내려받기 | 약관 동의와 토큰이 필요해 받지 않았음. 크기는 위 합계 약 2 MB로 작으나 동의 행위가 필요하므로 사용자 결정 사항 |

### 4.3 논문과 공개 자료의 불일치

- 논문은 정답 열쇠가 별도 저장소(`IntegrityBench-answer-key`)에 있다고 쓰지만(부록 A.7), 코드의 `manifest.json`은 `"hf_answer_key_repo": null`이라 같은 저장소에서 받으려 합니다(`download.py`: `m.get("hf_answer_key_repo") or m["hf_dataset"]`). 공식 `integritybench download`는 현재 열쇠를 받지 못하고 둘째 저장소를 직접 받아야 합니다(`04` D6).
- README 첫 쪽은 "Paper link coming soon"입니다(2026-12-10).
