# 02. 계보와 자료: GPT-3 (arXiv:2005.14165)

이후 논문은 초록만 읽은 것(arXiv API로 받은 초록)이며 그렇게 표시합니다. 이 저장소 안의 분석은 폴더 링크를 답니다.

## 1. 계보: 무엇에서 와서 무엇을 바꿨나

```
GPT (2018, 117M) ─ 사전학습 + 파인튜닝
      │
GPT-2 (2019, 1.5B, [RWC+19]) ─ 프롬프트로 하는 zero-shot, 같은 구조·초기화
      │            + Kaplan et al. 2020 (arXiv:2001.08361, 스케일링 법칙; ../kaplan_scaling/)
      ▼
GPT-3 (2020, 175B, 300B 토큰) ─ 규모 + in-context learning의 체계적 평가
      │
      ├─ Chinchilla (2022, arXiv:2203.15556; ../chinchilla/): 계산량 최적 배분은 같은 비율로 크기·토큰 증가 → GPT-3은 데이터가 모자란 과대 모델
      ├─ InstructGPT (2022, arXiv:2203.02155): 같은 GPT-3 계열을 사람 피드백으로 미세조정해 프롬프트 의도를 따르게 함
      ├─ 창발·반론: Wei et al. 2022 (arXiv:2206.07682), Schaeffer et al. 2023 (../emergence_mirage/)
      ├─ in-context learning의 정체: Min 2022, Xie 2021, von Oswald 2022, Akyürek 2022, Olsson 2022 (../induction_heads/)
      └─ 오염·평가: Magar&Schwartz 2022, Oren 2023 (../test_set_contamination/), Golchin&Surdeanu 2023, 이후 ../olmo/, ../dclm/의 오염 제거
```

### 1.1 GPT-2 → GPT-3: 바뀐 것과 그대로인 것

| 항목 | GPT-2 | GPT-3 | 위치 |
|---|---|---|---|
| 크기 | 최대 1.5B | 최대 175B(125M–175B 8개) | 표 2.1 |
| 구조 | 조밀 어텐션 | 조밀 + 띠 모양 희소를 층마다 번갈아 (Sparse Transformer) | §2.1 |
| 학습 토큰 | 약 수십억 단어(WebText) | 300B 토큰, 데이터 혼합 가중 | 표 2.2 |
| 평가 | zero-shot 중심 | zero/one/few-shot 세 설정을 체계적으로, 가중치 갱신 없음 | §2.4, 그림 2.1 |
| 오염 | 블룸 필터로 겹침을 확률적으로 추정 | 13-gram 정확 일치를 Spark로 전수 계산, 단 필터 버그 | 부록 C |

GPT-3의 새로움은 구조가 아니라 **규모와 평가 설계**(세 설정 + 오염 분석)에 있습니다. 구성 요소는 모두 선행 연구에서 왔습니다.

### 1.2 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 트랜스포머 디코더 구조, 수정된 초기화, pre-norm | GPT-2 [RWC+19] |
| 띠 모양 희소 어텐션 | Sparse Transformer [CGRS19] |
| 모델 크기·데이터·계산량의 멱법칙, 배치 크기와 기울기 잡음 규모 | Kaplan et al. 2020 [KMH+20], McCandlish et al. [MKAT18] |
| 데이터 필터링(고품질 참조 유사도 분류기, MinHashLSH) | 부록 A, [RSR+19](T5의 C4)를 따름 |
| in-context learning이라는 이름과 메타 학습 틀 | GPT-2의 zero-shot 프롬프트를 확장. 메타 학습 문헌 [FAL17, DSC+16] |
| 13-gram 오염 필터 | GPT-2의 블룸 필터 방식(확률적 상한)을 Spark 정확 일치로 바꿈(부록 C) |
| 모델·텐서 병렬 | 같은 클러스터(Microsoft) 구현. 논문에 세부 없음 |

## 2. Kaplan(96번)과의 관계

GPT-3의 §2.1은 "Kaplan et al.은 충분한 데이터가 있으면 검증 손실이 크기의 매끄러운 멱법칙일 것이라 한다"고 적고, 그림 2.2와 3.1에서 이 법칙을 **계산량 방향으로 두 자릿수 더 연장**합니다. 같은 저자 두 명(Kaplan, McCandlish)이 양쪽에 있고, GPT-3의 규모 선택(작은 데이터로 큰 모델)은 Kaplan의 결론을 직접 따랐다고 그림 2.2 캡션이 말합니다("we train much larger models on many fewer tokens than is typical"). 03 §4에서 하한 곡선을 다시 적합하면 L = 2.61 C^-0.0478(95% [0.0454, 0.0488])로 논문의 0.048을 재현했고, 175B 곡선의 끝은 점선보다 3.6% 위에서 끝납니다. Kaplan 논문 자체의 검증은 `../kaplan_scaling/`(96번, 진행 중)에서 다룹니다. 이 저장소 안의 경로만 링크합니다.

**이후 문헌이 바꾼 것**(Chinchilla): GPT-3의 "작은 데이터, 큰 모델" 선택은 Kaplan이 유도한 비율이고, Chinchilla는 같은 계산량에서 크기와 토큰을 같은 비율로 키우는 쪽이 낫다고 보고했습니다(초록 수준, `04` C2). GPT-3은 1.7토큰/파라미터이고 03 §2의 D ≈ 20N 경험칙으로는 3.4배 크게 잡았습니다. 이 "20"은 Chinchilla 접근 1이 10B 이하에서 준 값이고, 큰 규모에서는 접근 2가 22–29, 접근 3이 23–143입니다([`chinchilla/`](../../chinchilla/) 03 §3).

## 3. 가까운 대안(같은 시기)

| 논문 | 규모·방식 | GPT-3과의 차이 |
|---|---|---|
| T5 (11B, [RSR+19]) | 인코더-디코더, 파인튜닝 | 양방향 구조와 과제별 파인튜닝. 표 D.1의 T5-11B는 382 PF-days(1T 토큰) |
| Megatron-LM (8B), Turing-NLG (17B) | 같은 구조의 더 작은 모델 | 파라미터 10배 아래(§1) |
| 혼합 전문가(MoE) | 파라미터는 많고 토큰당 활성은 적음 | GPT-3은 "조밀하게 키우는" 쪽(§7) |
| GPT-2 (1.5B) | zero-shot 프롬프트 | 규모와 few-shot 설계 |
| 파인튜닝된 BERT-Large, BERT++ | SuperGLUE 등 | 표 3.8에서 K 8개 미만으로 BERT-Large를 넘는다고 주장 |

## 4. 이 저장소 안의 관계

| 폴더 | 관계 |
|---|---|
| `../kaplan_scaling/` (96번, 진행 중) | GPT-3의 규모 결정의 근거 |
| `../chinchilla/` (97번) | GPT-3의 과소 학습 지적 |
| `../emergence_mirage/` (94번) | GPT-3 산술 곡선의 창발 해석. 04 C4 |
| `../induction_heads/` | in-context learning의 회로 수준 설명 |
| `../test_set_contamination/` | 정확 일치가 아닌 블랙박스 오염 검정. 04 C6 |
| `../olmo/`, `../dclm/`, `../fineweb/` | 데이터 구성·오염 제거와 개방 사전학습. GPT-3의 데이터는 공개되지 않음 |
| `../data_constrained/` | 데이터 반복(에폭 2–4)의 가치. 표 2.2의 고품질 가중 반복(2.9, 3.4 에폭)과 맞닿음 |

## 5. 자료 표

| 자료 | 내용 | 라이선스·상태 |
|---|---|---|
| arXiv:2005.14165 | v1 2020-05-28, v2 6-01, v3 6-05, v4 7-22(분석 판), 제출자 Tom B. Brown, 저자 31명 | arXiv 비독점 배포 라이선스(`http://arxiv.org/licenses/nonexclusive-distrib/1.0/`, 2026-12-04 확인) |
| NeurIPS 2020 proceedings | 25쪽의 축약판(절 구성 7개, 오염 분석은 한 문단, 부록 없음), 해시 `1457c0d6bfcb4967418bfb8ac142f64a` | |
| `github.com/openai/gpt-3` | 175b_samples.jsonl(비조건부 샘플 500개), 데이터셋 통계, `model-card.md`, `overlap_frequency.md`(13-gram 빈도 표) | 별 15,684, **보관됨(archived)**, 마지막 push 2020-09-18, 라이선스 파일 없음. 학습·평가 코드와 가중치는 **없음**. 클론하지 않고 `overlap_frequency.md`만 `gh api`로 읽음 |
| 모델 접근 | OpenAI API(비공개 가중치) | 유료, 재현 불가 |

## 6. 이후 문헌(초록 수준) 요약

세부는 `04`에 있습니다.

| 논문 | 한 줄 | 다룬 주장 |
|---|---|---|
| Chinchilla (2203.15556) | 현재 대형 모델은 과소 학습, 크기·토큰 동비율, 70B x 4배 데이터가 GPT-3(175B)을 앞섬 | C2 |
| Min et al. 2022 (2202.12837) | 라벨 없는 시범도 성능이 거의 그대로, 핵심은 라벨 공간·입력 분포·형식 | C3 |
| Yoo et al. 2022 (2205.12685) | 정답 라벨의 영향은 과제·설정에 따라 다름 | C3 |
| Magar & Schwartz 2022 (2203.08242) | 오염 데이터의 암기와 활용(exploitation)을 분리, 중복 수와 모델 크기에 달림 | C5 |
| Golchin & Surdeanu 2023 (2308.08493), Deng 외 2023 (2311.09783), Oren 외 2023 (2310.17623) | 학습 데이터·가중치 없이 오염을 찾는 방법 | C5 |
| Wei et al. 2022 (2206.07682) | "창발 능력" 개념 | C4 |
| Schaeffer et al. 2023 | 창발이 지표 선택의 착시일 수 있음 | C4 |
| Xie 2021 (2111.02080), von Oswald 2022 (2212.07677), Akyürek 2022 (2211.15661), Pan 2023 (2305.09731) | ICL은 암묵적 베이즈 추론인가, 순전파 안의 경사 하강인가, 과제 인식과 과제 학습의 분리 | C6 |
| Zhao 2021 (2102.09690), Lu 2021 (2104.08786) | 퓨샷은 프롬프트 형식·예시·순서에 불안정 | C7 |
| InstructGPT (2203.02155) | 같은 모델을 RLHF로 조정 | 계보 |
