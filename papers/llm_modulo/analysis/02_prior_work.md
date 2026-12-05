# 02. 계보와 관련 연구

읽은 깊이를 적습니다. **본문·표를 읽음**은 arXiv PDF를 받아 `pdftotext`로 표를 확인한 것이고, **초록만 읽음**은 arXiv API의 초록만 본 것입니다. 이 문서의 외부 수치는 읽은 깊이를 따릅니다.

## 1. 계보

### 1.1 이 논문 이전 (같은 저자 집단의 증거 사슬)

| 연도 | 논문 | 이 논문에서의 역할 | 읽은 깊이 |
|---|---|---|---|
| 2022 | PlanBench (Valmeekam 외, arXiv:2206.10498, NeurIPS 2023 D&B) | 평가 도구와 600문항 Blocksworld 세트의 출처(Sec 2.1) | 초록만 읽음. 재계산에 쓴 문항별 결과 파일은 PlanBench 저장소에서 받음(§3) |
| 2023 | On the Planning Abilities of LLMs (Valmeekam 외, arXiv:2305.15771) | A1(GPT-4 약 12%), A9(82%·70%) 두 수치의 원출처 | **표·본문 읽음** (표 1, 표 4) |
| 2023 | Can LLMs Really Improve by Self-critiquing Their Own Plans? (Valmeekam 외, arXiv:2310.08118) | A4의 계획 쪽 근거 | **표·본문 읽음** (표 1–3) |
| 2023 | GPT-4 Doesn't Know It's Wrong (Stechly 외, arXiv:2310.12397) | A4의 그래프 색칠 근거 | 초록 + 본문 일부 |
| 2024 | On the Self-Verification Limitations of LLMs (Stechly 외, arXiv:2402.08115) | A4의 Game of 24, 색칠, STRIPS 근거 | **표 1·2 읽음** |
| 2024 | Chain of Thoughtlessness? (Stechly 외, arXiv:2405.04776), On the Brittle Foundations of ReAct (Verma 외, arXiv:2405.13966) | A3의 근거 | 초록만 읽음 |
| 2023 | ICAPS 튜토리얼(Kambhampati 외)과 Annals NYAS 2024 "Can LLMs reason and plan?" | 같은 입장의 서술형 선행 | 읽지 않음 |

이 논문의 정직한 위상: **새 실험이 거의 없는 입장 논문**이고, 증거 사슬은 모두 같은 연구실(ASU Yochan)의 선행 논문입니다. 저자 열이 이 논문과 겹칩니다(Kambhampati, Valmeekam, Guan, Verma, Stechly 등 8명). 그래서 `04`에서 선행 원문 표로 대조합니다.

### 1.2 틀의 구성 요소별 출처

| 구성 요소 | 논문이 밝힌 출처 | 비고 |
|---|---|---|
| "Modulo" 이름 | SAT Modulo Theories(Nieuwenhuis & Oliveras 2006)에서 느슨하게 영감(각주 7) | SMT는 이론 솔버가 부분 해를 점검하는 구조라 유추일 뿐 형식적 대응은 없다 |
| 생성-검사 순환 | FunSearch(Romera-Paredes 2023), AlphaGeometry(Trinh 2024)를 "정신이 같은 선행"으로 소개(Sec 5) | 이 논문이 "처음 일반 형태로 제안"(Sec 5 첫 문장) |
| 하드 비판자 | VAL(Howey 2004), 시뮬레이터 | PDDL 검증기는 정확한 판정을 한다 |
| 소프트 비판자·사람 대리 | Verma 외 2024b, Guan 외 2024(VLM 행동 비판자) | 인용만 |
| 도메인 모델 획득 | Guan 외 2023(NeurIPS, LLM으로 PDDL 월드 모델 구성) | 인용만 |
| 구성적 비판자 | Bryce & Kambhampati 2007(부분 계획기) | 인용만 |
| 사람의 1회성 역할 | Polanyi의 역습(Kambhampati 2021) | 사람을 내부 순환에서 빼는 설계 근거는 Clever Hans 효과 |

### 1.3 이 논문 이후 (읽은 깊이 포함)

| 연도 | 논문 | 내용 | 읽은 깊이 |
|---|---|---|---|
| 2024 | Gundawar 외, Robust Planning with LLM-Modulo: Travel Planning (arXiv:2405.20625) | 이 논문 Sec 4의 여행 계획 사례의 원본(워크숍 논문). 180문항 검증 세트에서 GPT-4-Turbo 4.4% → 20.6%, GPT-3.5 0% → 5% | **표 1 읽음** |
| 2024 | Gundawar 외, Robust Planning with Compound LLM Architectures: An LLM-Modulo Approach (arXiv:2411.14484) | 4개 스케줄링 영역으로 확장. 초록이 "완전한 건전 검증기 집합"을 전제로 밝힘 | 초록만 읽음 |
| 2024 | Valmeekam 외, LLMs Still Can't Plan; Can LRMs? (arXiv:2409.13373) | o1-preview: Blocksworld 97.8%, Mystery 52.8%, Randomized Mystery 37.3%, 긴 문제 23.6% | **표 읽음** |
| 2024 | Valmeekam 외, Planning in Strawberry Fields (arXiv:2410.02162) | LRM-Modulo: o1-preview에 외부 검증기를 붙여 BW 어려운 세트 23.65% → 98.2%, 여행 계획 10% → 65% | **표 5 읽음** |
| 2026 | Soteria (arXiv:2611.17880, reading_list 1125행: NeurIPS 2026 구두) | 도구 호출 에이전트의 계획을 사양에 대해 형식 검증하고 실행 중 위반을 막는 틀. 정책 위반 0, 평균 성공률 기준선의 1.7배(초록) | 초록만 읽음 |
| 2026 | Verification Trap (arXiv:2610.05170, EMNLP 2026 본회의) | 생성기와 검증기가 같은 잘못된 전제를 공유하면 검증이 교정 신호가 못 됨. 5개 코드 모델, 3개 벤치마크, 64샘플 선택 | 초록만 읽음 |
| 2026 | Negative-Only Policy Optimization (arXiv:2611.17287, NeurIPS 2026 스포트라이트) | 검증된 부정(반례)만 믿을 수 있고 검증된 긍정은 "반박되지 않은 후보"뿐인 한쪽 검증 영역의 RL | 초록만 읽음 |
| 2026 | The Consistency Dilemma (arXiv:2606.30653) | 생성자-평가자 자기 일관성이 높을수록 실수에 더 취약(임상 환경) | 초록만 읽음 |

논문 인용 수와 독립 재현은 확인하지 못했습니다. arXiv 전문 검색("LLM-Modulo")에서 이 논문을 인용·비판하는 독립 연구실의 재현은 찾지 못했고, 후속 정량 근거는 모두 같은 연구실의 논문입니다(2405.20625, 2411.14484, 2409.13373, 2410.02162). 외부 경쟁 입장은 검색하지 않았습니다. 이 한계는 README의 단서에 적습니다.

## 2. 가까운 대안

| 대안 | 차이 |
|---|---|
| LLM을 번역기로 쓰고 기호 솔버에 넘김(LLM+P, Logic-LM 계열; Sec 1의 Liu 2023, Pan 2023, Xie 2023) | 솔버의 표현력·탐색 복잡도 제약을 그대로 물려받음. 이 논문은 LLM이 후보를 내고 비판자가 거르는 방식이라 표현력 제약이 없다고 주장(Sec 3 설계 선택) |
| 자기 수정·자기 비판(Self-Refine, Reflexion, RCI) | 비판자가 LLM. 이 논문은 그 비판자를 건전성이 없다는 이유로 배제 |
| 학습된 검증기·PRM 계열(`../prm_verify_step`, `../training_verifiers`) | 이 논문 각주 9는 "보증을 포기하면" 검증기를 판별적으로 학습할 수 있다고 인정. 학습된 검증기는 보증 대신 일반성을 택함 |
| 자기 일관성·샘플링 + 선택(`../self_consistency`, `../ttc_scaling`) | 외부 검증 없이 다수결. Stechly 표 1의 "Sampling" 열이 이 비교 기준 |
| 테스트 기반 자기 수정·디버깅(`../self_debug`, `../self_repair`) | 실행기가 비판자 역할이지만 단위 테스트는 건전한 수락기가 아님(`03` §6) |
| 도구 상호작용 비판(CRITIC, `../critic`) | 외부 도구로 비판을 받는 점에서 가장 가깝다. 122번 분석이 진행 중이라 경로만 잇는다 |

## 3. 자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push |
|---|---|---|---|---|
| 이 논문의 공식 코드 | **없음**(논문에 저장소 링크 없음) | - | - | - |
| `karthikv792/LLMs-Planning` (PlanBench, 커밋 `fc638a1`) | PlanBench 코드, 2305.15771·2409.13373 분석 코드, `back_prompting_parallel.py`에 LLM-Modulo 구현이 있다고 README가 밝힘, 모델별 문항별 `results/` JSON | MIT | 478 | 2026-06-02 |
| `Atharva-Gundawar/LLM-Modulo-prompts` | 여행 계획 프롬프트·예제(README 356바이트) | 없음 | 11 | 2024-11-17 |

- 위 표는 `gh api` 메타데이터로만 확인했고 저장소를 clone하지 않았습니다(코드 실행 금지, 필요한 파일만 읽음). 이 논문의 표 1에 해당하는 문항별 결과 JSON은 `results/blocksworld`, `results/mystery_blocksworld`와 `_3` 변형(3블록 100문항)에서 `gh api`로 받았습니다(크기 합계 약 49 MB, `data/planbench/`, gitignore). 개별 파일은 모두 3 MB 이하입니다.
- 이 파일로 표 1의 24칸 중 23칸이 개수까지 일치합니다(`03` §2). 판정(`llm_correct`)은 저자의 VAL 판정이며 다시 돌리지 않았습니다.

## 4. 이후 문헌이 "LLM은 계획을 못 한다"를 어떻게 바꿨나

- **추론 모델(2024-09)**: Valmeekam 외(2409.13373, 표 읽음)에서 o1-preview가 Blocksworld 600문항 중 587(97.8%)을 풉니다(Wilson 95% [96.3, 98.7]). 이 논문 표 1의 같은 세트 최고치는 Claude-3-Opus 제로샷 356/600(59.3%)입니다. Mystery BW는 o1-preview 제로샷 317/600(52.8%), 이름을 무작위 문자열로 바꾼 Randomized Mystery는 224/600(37.3%)입니다. 같은 문헌의 LLM은 이 변형에서 0–4% 수준이었습니다. 그러나 문제가 커지면 무너집니다. 6–20블록, 20–40단계 110문항에서 o1-preview는 26/110(23.6%)이고 대부분이 28단계 미만 문항에서 나옵니다(원문). 풀 수 없는 문제의 식별도 약합니다. BW 100개 풀 수 없는 인스턴스 중 명시적으로 "불가능"을 말한 것은 27%, 빈 계획 19%, 불가능한 완전한 계획 54%입니다.
- **Valmeekam 외 자신의 정리**: 같은 논문 초록은 "o1의 성능은 도약이지만 포화되지 않았고 정확성·효율·보증 문제가 남는다"로 요약합니다. 즉 저자들은 "LLM은 계획할 수 없다"에서 "LRM은 훨씬 낫지만 보증이 없다"로 물러섰고, 보증을 외부 검증기에 두는 LLM-Modulo 논거는 유지합니다(2410.02162: LRM-Modulo).
- **판정**: "자율 LLM은 계획 못 한다"의 시점·범위는 2023–2024-상반기 모델(GPT-3.x, GPT-4, GPT-4o, Claude-3-Opus, LLaMA-3, Gemini 1)과 PlanBench Blocksworld·Logistics·Mystery BW 세트로 한정됩니다. 그 뒤의 증거는 "일반 명제"가 아니라 "특정 분포에서의 성능"으로 읽어야 합니다(`04` C1). 추론 모델 이후 PlanBench에서의 결과는 같은 연구실 논문이고 독립 재현은 읽지 못했습니다.

## 5. 이 저장소의 관련 분석과의 관계

각 폴더의 README 인용 카드를 읽었습니다.

| 분석 | 이 논문과의 관계 |
|---|---|
| `../cannot_self_correct`(6) | 같은 방향의 주장("자기 비판은 안 된다")인데 증거의 성격이 다르다. 이쪽은 추론 과제와 정답 라벨 유무를 다룬다. 그 분석은 "프롬프트만 쓴 내재적 자기 수정에 한정"과 "8개 설정 중 4개만 유의"라는 단서를 단다. 이 논문의 "LLM은 자기 검증을 못 한다"를 인용할 때 같은 단서가 필요하다(`04` C3) |
| `../reflexion`(119) | 이 논문 Sec 2.3과 각주 4가 Reflexion을 "하위 목표 상호작용이 무시되는 세계 또는 외부 시뮬레이터가 검증하는 구조"로 읽는다. 119번 분석이 이를 지지한다: ALFWorld의 성공 신호는 시뮬레이터 `won`, HotpotQA는 정답 EM 라벨, 코드는 자체 생성 테스트. 자체 테스트가 통과해도 오답인 비율이 HumanEval 1.4%, MBPP 16.3%이므로 **불건전한 수락기의 실제 사례**다 |
| `../score_self_correct`(121) | 학습으로 자기 수정을 시키는 방향. 학습 중 정답 비교기·테스트가 보상이므로 "외부 건전 신호 없이는 안 된다"는 이 논문의 입장과 모순되지 않는다. 평가 때만 외부 입력이 없다 |
| `../critic`(122) | 진행 중. 도구 상호작용 비판(CRITIC)이 LLM-Modulo의 비판자에 가장 가까운 선행이다. 경로만 잇는다 |
| `../self_repair`(1), `../self_debug` | 코드 쪽의 같은 질문. 실행 피드백이 비판자로 작동하는 정도와 피드백 품질의 영향 |
| `../prm_verify_step`(102), `../training_verifiers`(104), `../self_consistency`(103), `../ttc_scaling`(101) | 검증기로 후보를 거르는 계열. LLM-Modulo의 "건전한 하드 비판자"와 달리 학습된 검증기는 오류율이 0이 아니다 |
| `../self_correction_survey`(7), `../error_location_correction`(2) | 자기 수정에서 병목이 "고치기"가 아니라 "찾기"라는 서사. 이 논문의 "검증이 어렵다"와 같은 방향 |
| `../llm_nondeterminism`, `../agentic_eval_randomness` | 이 논문 표 1은 시드·온도를 적지 않았다. 온도 0에서도 비결정성이 있다는 이 저장소의 분석(와 2410.02162 각주 7)을 단서로 붙인다 |
