# 02. 선행 연구와 관계: s1 (arXiv:2501.19393)

이 문서의 "이후 문헌" 항목은 arXiv 초록과 해당 PDF에서 직접 읽은 문장까지만 근거로 씁니다. 본문을 읽지 않은 것은 "초록 수준"이라고 적습니다.

## 1. 계보

1. **테스트 시 계산을 늘리면 성능이 오른다는 생각**: 병렬(다수결, best-of-N)과 순차(수정)로 나눈 틀은 Snell 외 2024(`../ttc_scaling/`, arXiv:2408.03314)와 Brown 외 2024 Large Language Monkeys(arXiv:2407.21787)에서 옵니다. s1은 이 틀을 그대로 받아(§3.1) 순차만 다룹니다.
2. **o1과 R1**: OpenAI o1(2024)이 "추론 길이를 늘리면 성능이 오른다"는 곡선을 보였지만 방법을 숨겼고(§1), DeepSeek-R1(`../deepseek_r1/`, arXiv:2501.12948)이 RL + 80만 건 증류로 재현했습니다. s1은 "SFT 1,000문항과 디코딩 개입"이라는 극단적으로 작은 재현을 내세웁니다.
3. **적은 데이터 정렬**: LIMA(Zhou 외 2023, arXiv:2305.11206)의 "1,000개로 충분하다"는 가설을 추론으로 옮긴 것이 s1의 논거(§6.1)이고, 같은 시기 LIMO(Ye 외 2025, arXiv:2502.03387, 817문항)가 같은 방향입니다. s1의 v3 표 5가 LIMO를 비교에 넣었습니다.
4. **증류 데이터**: s1K의 추론 흔적은 Gemini 2.0 Flash Thinking에서, s1K-1.1은 DeepSeek r1에서 얻었습니다(§2, 부록 A). 같은 시기의 Sky-T1(17K, QwQ 증류), Bespoke-Stratos(17K, r1 증류)와 같은 "추론 모델 증류" 계열입니다.
5. **디코딩 개입으로 길이 제어**: 길이를 프롬프트로 지시(토큰·단계·클래스 조건부)하거나 길이 제어 RL(L1, 본문 인용)과 대비되는 "토큰 위에서 직접 끊고 잇기"입니다. "Wait"를 덧붙이는 아이디어 자체는 o1/R1 흔적의 "Wait" 같은 자기 점검 어휘를 흉내 낸 것입니다(논문 §1의 설명은 없고 우리 해석).

## 2. 가까운 대안과 이후 문헌

| 문헌 | 관계 | 근거 수준 |
|---|---|---|
| Does Thinking More always Help? (arXiv:2506.04210) | "Wait"로 생각을 늘리는 방식을 여러 모델·벤치마크에서 실험해 **처음엔 오르다가 내려가는 비단조**를 보고, 단순 확률 모형으로 "더 생각하면 출력 분산이 커져 개선처럼 보이는 착시"라고 설명하고 병렬 사고를 제안합니다. s1을 인용하며 같은 절차(끝 구분자 억제 + Wait)를 씁니다. | 초록과 PDF §1-2의 그림 2 설명을 읽음. R1-Distill 1.5B/7B/8B 대상이라 s1-32B와 다른 모델 |
| A Sober Look at Progress in Language Model Reasoning (arXiv:2504.07086, COLM 2025) | AIME24 같은 소규모 벤치마크가 시드·디코딩 설정에 민감하다는 표준화 재평가. 시드 20개에서 AIME24 pass@1이 최대 15%p 흔들린다고 서술하고, 표 4에서 s1.1-32B를 10시드로 61.3 ± 6.9(첫 열, AIME24로 추정)로 보고합니다. | 초록과 PDF 본문을 읽음. 열 머리글은 읽지 못해 값의 크기(Qwen-Instruct 15.7)로 열을 추정. s1 자체는 표에 없음 |
| Inverse Scaling in Test-Time Compute (arXiv:2507.14417) | 추론 길이를 늘리면 오히려 성능이 떨어지는 과제 모음. 길게 추론할 때의 다섯 실패 양식을 제시. | 초록 수준 |
| Can 1B LLM Surpass 405B LLM? (arXiv:2502.06703) | 정책 모델·PRM·문제 난이도에 따라 최적 TTS 전략이 다르다는 병렬·탐색 중심 분석. | 초록 수준 |
| Wait, Wait, Wait... Why Do Reasoning Models Loop? (arXiv:2512.12895, ICML 2026 스포트라이트, reading_list 5축) | 낮은 온도·탐욕 디코딩에서 추론 모델이 반복 루프에 빠지는 원인(학습 오차)과 증류 학생이 교사보다 더 반복한다는 보고. s1이 §4.2에서 말한 "Wait를 너무 많이 억제하면 반복 루프"와 같은 현상 계열이고, s1(탐욕 평가)의 설정과 맞닿음. | 초록 수준 |
| LIMO: Less is More for Reasoning (arXiv:2502.03387) | 817문항 SFT로 AIME24 63.3%, MATH500 95.6%(arXiv v3 초록). s1 v3 표 5는 같은 모델을 AIME24 56.3, MATH500 94.8, GPQA 66.7로 적어 **초록의 값과 다름**(평가 설정이 다름) | 초록만 |

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 순차 대 병렬 분류 | Snell 외 2024, Brown 외 2024 (본문 인용) |
| 정렬에 1,000개면 충분 | LIMA (Zhou 외 2023) |
| 문항 출처 | NuminaMATH, OlympicArena, OmniMath, AGIEval, MATH, AIME 1983-2021, USACO, GPQA(비 Diamond) 등 16개 + 새 두 개(s1-prob 182, s1-teasers 23) (표 7) |
| 난이도 = 작은 모델이 못 푸는 것 | 자체(Qwen2.5-7B/32B-Instruct 필터) |
| 다양성 분류 | MSC(AMS) + Claude 3.5 Sonnet 분류 |
| 평가 | lm-evaluation-harness를 고친 것(커밋 4cec66e), vLLM |
| REBASE(그림 7) | Wu 외 2024 (Inference Scaling Laws) |
| 평가 데이터 | AIME24(30), MATH500(Lightman 외 2023의 PRM800K 분할), GPQA Diamond(198) |

## 4. 이 저장소·이웃 저장소와의 관계

- `../ttc_scaling/`(Snell 외 2024): 검증기·수정 중심, 문항 100개 구간. s1은 순차 연장만 보고 비교 대상이 SFT된 모델의 사고 길이입니다. s1은 비용을 사고 토큰으로만 세고(증류 데이터 생성 비용, REBASE 보상 모델의 순전파는 빠짐, 그림 7 캡션), Snell 외의 FLOPs 대응식 같은 회계가 없습니다.
- `../self_consistency/`: 병렬 다수결의 원전. s1의 그림 4(b)가 다수결을 기본 모델에 대해서만 그려 "순차가 병렬보다 낫다"를 말하는데, 모델이 다르다는 점이 약점입니다(04 C6).
- `../deepseek_r1/`: s1의 상대 기준(표 1)이자 증류 데이터원(s1.1). R1 표들의 소규모 벤치마크 문제와 같은 종류의 통계 점검(AIME24 30문항)이 이 분석 03에 있습니다.
- `../cognitive_well/`(arXiv:2602.16793): 같은 모델 채점기가 틀린 풀이를 수락해 수정이 멈추는 현상. s1의 "Wait"가 강제하는 자기 점검과 관련해 읽을 수 있습니다(수정이 실제로 오류를 고치는지).
- `../ttc_can_hurt/`(arXiv:2603.15377): 후보가 많을수록 오답 선택 편향이 커진다는 분석. s1의 "최고 지점 선택"(표 1 열별 최댓값, 8개 Wait 설정 중 최고)과 같은 종류의 선택 편향을 03 §2.2에서 순열 검정으로 봅니다.
- `../emergence_mirage/`: 지표 선택이 만드는 착시. 지표·축 선택이 곡선 모양을 만든다는 같은 시각으로, 03 §2에서 상한 곡선과 연장 곡선을 나눠 봤습니다.
- `../statistical_precipice/`, `../sampling_not_curiosity/`, `../computer_use_precipice/`: 소규모 벤치마크 통계와 표집 통제 팔. s1의 AIME24 30문항 점검이 같은 계열입니다.

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 크기, 갱신 |
|---|---|---|---|
| 코드 | github.com/simplescaling/s1 (커밋 77272c6, 2025-06-25) | Apache-2.0 | 별 6,670, 포크 752, 열린 이슈 77, clone 41 MB(lm-evaluation-harness와 rebase 포함) |
| 모델 s1-32B | huggingface.co/simplescaling/s1-32B | Apache-2.0 | 저장소 합계 약 131 GB(여러 정밀도 파일), 다운로드 594, 갱신 2025-02-26 |
| 모델 s1.1-32B | huggingface.co/simplescaling/s1.1-32B | Apache-2.0 | 약 131 GB, 갱신 2025-02-27 |
| 데이터 s1K | huggingface.co/datasets/simplescaling/s1K | Apache-2.0 | 약 10 MB, 갱신 2025-02-11 |
| 데이터 s1K-1.1 | huggingface.co/datasets/simplescaling/s1K-1.1 | MIT | 약 20 MB, 갱신 2025-02-27 |
| 59K 전체 | huggingface.co/datasets/simplescaling/data_ablation_full59K | Apache-2.0 | 5.8 GB, 21파일 |
| 평가 결과 | huggingface.co/datasets/simplescaling/results | Apache-2.0 | 410파일 2.8 GB. 이 분석은 AIME24 문항별 파일 75개와 AIME 2025 파일 6개(합계 약 118 MB, `data/`에 받음)와 표 2의 MATH500·GPQA 파일 12개(받아서 문항별 0/1만 남기고 삭제)를 읽음. 58 MB 한 파일(온도 1 다수결 64표본)은 50 MB 한도 초과로 받지 않음 |

모델 가중치와 59K 데이터는 받지 않았습니다.
