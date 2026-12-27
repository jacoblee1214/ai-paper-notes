# 02. 계보와 관련 연구: 2 OLMo 2 Furious

## 1. 계보

| 단계 | 내용 | 이 저장소 |
|---|---|---|
| OLMo 1 (0224, ACL 2024) | 7B·1B, Dolma, 코드·로그·체크포인트 공개 | `../olmo/` |
| OLMo-0424 | MMLU 향상을 위한 데이터 혼합·커리큘럼, QKV clip 8, 문맥 4096 | `../olmo/`의 후속(별도 논문 없음, 블로그) |
| OLMo-1.7, OLMoE | DCLM + Dolma 1.7 혼합. OLMo 2의 사전학습 믹스는 OLMoE와 같은 데이터 | 본 논문 §2.4.1 |
| **OLMo 2 (이 논문)** | 안정화 묶음, 중간학습(Dolmino), 소핑, Tülu 3 후학습, OLMo-core | 이 폴더 |
| Olmo 3 (arXiv:2512.13961) | OLMo-core의 `olmo3_7B`/`olmo3_32B`가 `olmo2_7B`/`olmo2_32B`를 그대로 불러 슬라이딩 윈도 어텐션(패턴 [4096, 4096, 4096, -1])만 더하고, 사전학습은 z-loss 1e-5와 AdamW β(0.9, 0.95)를 유지합니다(저장소 코드 정적 확인, `04` C10) | `04` |

OLMo 2의 위치는 "수치 레시피를 처음부터 공개한 7B–32B 완전 공개 모델"입니다. 같은 팀의 후속 평가 방법 논문(OLMES, Signal and Noise)이 이 논문의 개발·비개발 구분과 평가 설정을 만듭니다(`../signal_and_noise/`).

## 2. 구성 요소별 출처

| 구성 요소 | 출처(논문이 인용) | 이 논문의 새로움 |
|---|---|---|
| RMSNorm | Zhang & Sennrich 2019 | OLMo-0424의 비모수 LN으로 되돌리기("차이 없음") |
| 정규화를 서브층 출력에 적용(reordered norm) | Liu 외 2021(Swin v2), Chameleon Team 2024 | QK-norm과 묶어서만 효과가 있다는 관찰(그림 7, 곡선 1쌍) |
| QK-norm | Dehghani 외 2023(ViT-22B) | 위와 같음 |
| z-loss | Chowdhery 외 2022(PaLM), Wortsman 외 2023 | FlashAttention 융합 z-loss와 PyTorch 구현의 역전파 불일치(그림 8) |
| 초기화 N(0, 0.02) | 관행. 대조군은 Zhang 외 2019 깊이 규모 초기화(Gururangan 외 2023 구현) | 성장 지수(Cowsik 외 2024의 영향)와 폭 노름으로 비교(§3.2) |
| AdamW ε 1e-8, 임베딩에 weight decay 없음 | PyTorch 기본값, Takase 외 2024 | 스파이크 점수로 효과 제시(그림 9–10) |
| 반복 n-gram 필터 | 이 논문 | 문서 제거 + 로더의 손실 마스킹(설정에서 `repetition_max_period: 13`, `max_count: 32` 확인) |
| 학습률 어닐링과 선형 감쇠 | Grattafiori 외 2024(Llama 3), Hägele 외 2024(WSD) | 높은 피크 학습률이 어닐링에서 보상된다는 관찰(그림 11, 표 8) |
| 마이크로어닐 | 이 논문(Blakeney 외 2024의 도메인 업샘플링 계열) | 원천별 평가를 본 어닐링의 약 4분의 1 이하 비용으로 |
| 모델 소핑 | Wortsman 외 2022, Matena & Raffel 2022, DCLM(Li 외 2024) | 어닐링 데이터 순서만 바꾼 3–4개 평균(표 14) |
| 합성 수학 | PersonaHub(Chan 외 2024), MIND(Akter 외 2024), TinyGSM(Liu 외 2023) | MIND 재작성한 TinyGSM(표 12 실험 3) |
| 후학습 | Tülu 3(Lambert 외 2024) | 허용 라이선스 모델 풀, 13B의 RLVR 3회 |
| 평가 | OLMES(Gu 외 2024) | 개발·비개발 과제 구분 선언 |

## 3. 가까운 대안

- **완전 공개 모델:** Pythia, Amber, MAP-Neo, DCLM-7B, SmolLM2. 표 6에서 비교합니다.
- **공개 가중치 모델의 데이터 중심 레시피:** Llama 3.1(15T 토큰), Qwen 2.5(최대 18T), Gemma 2·3. 데이터와 레시피는 비공개입니다.
- **데이터 레시피 자체:** DCLM(분류기 필터), FineWeb, Nemotron-CC(합성 재작성, 같은 묶음 226번). OLMo 2는 DCLM-Baseline을 사전학습의 약 95%로 그대로 쓰고 DCLM 분류기 상위 7%를 중간학습 웹 부분으로 씁니다.
- **어닐링과 학습률 일정:** WSD 스케줄(`../wsd_scaling/`)과 Blakeney 외의 도메인 업샘플링. 두 연구 모두 "마지막 구간의 감쇠가 손실을 좌우한다"는 관찰에 닿아 있습니다.

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../olmo/` | 직전 세대. 그 폴더가 찾은 "표와 공개 설정의 불일치"(1B 토큰 수, 웜업)와 같은 유형이 이 논문에서도 나옵니다(`04` D3, D4). 그쪽은 7B 평균 순위 5/7이라는 표본 오차 판정을 했고, 여기서는 파레토 주장을 같은 방식으로 검정합니다(`03` §3). |
| `../dclm/` | OLMo 2 사전학습의 데이터 원천(3.71T 토큰, 95%)이자 비교 모델(DCLM 7B). DCLM의 MMLU 기준 문제와 같은 벤치마크 오차를 이 논문의 비교에도 적용합니다. |
| `../wsd_scaling/` | 상수 학습률 후 냉각이 코사인과 같은 손실에 이른다는 결과. 이 논문의 그림 11("높은 학습률도 선형 감쇠 후에는 같은 손실")과 같은 방향이지만 모델 크기와 측정 방식이 다릅니다(`03` §6). |
| `../small_scale_proxies/` | QK-norm과 z-loss가 큰 모델의 불안정을 막는 근거(Wortsman 외). OLMo 2는 그 두 처방을 본 레시피에 넣었습니다. |
| `../pre_ln/`, `../rmsnorm/` | 정규화 위치와 RMSNorm. OLMo 2는 서브층 출력 정규화(Post-LN과 다름: 잔차 합 앞에서만 정규화)로 갑니다. |
| `../mup/`, `../wd_lr_transfer/` | 폭에 걸친 학습률 전이. OLMo 2는 §3.2에서 활성·기울기 노름이 √d_model에 비례하는지를 전이의 지표로 쓰지만 실제 전이는 시험하지 않았습니다. |
| `../fineweb/`, `../dedup/` | 웹 데이터 필터와 중복 제거. OLMo 2는 DCLM과 FineWeb-Edu 분류기를 조합해 중간학습 웹 부분을 만듭니다. |
| `../wrap_rephrase/`, `../nemotron_cc/` | 합성 재작성. 표 12 실험 3의 MIND 재작성이 코드형 TinyGSM의 GSM* 25.0을 65.5로 바꿉니다. |
| `../signal_and_noise/` | 같은 팀의 평가 잡음 논문. 이 논문의 200문항 GSM*와 10과제 평균의 신호 대 잡음을 판정하는 틀입니다(`03` §7). |
| `../data_constrained/` | 데이터가 부족할 때의 반복 효과. OLMo 2는 13B·32B 사전학습에서 3.9T 토큰 믹스를 1.28배, 1.55배 반복합니다(`03` §5). |

## 5. 코드·자료 표

| 자료 | 위치 | 라이선스 | 상태(2026-12-27, `gh api`·HF API) |
|---|---|---|---|
| OLMo-core(2세대 학습 코드) | github.com/allenai/OLMo-core | Apache-2.0 | 별 1,905, 마지막 push 2026-12-27, 32B 학습·어닐링 스크립트 포함. 이 분석에서 clone 커밋 `adeccd3` |
| OLMo(1세대 학습 코드, 7B·13B 설정) | github.com/allenai/OLMo | Apache-2.0 | 별 6,800, 마지막 push 2025-11-24, `configs/official-1124/` 9개 설정을 받음, 커밋 `090253d` |
| OLMES(평가) | github.com/allenai/olmes | Apache-2.0 | 별 419, 마지막 push 2026-03-24 |
| open-instruct(후학습) | github.com/allenai/open-instruct | Apache-2.0 | 별 3,981, 마지막 push 2026-12-25 |
| dolma(데이터 정제) | github.com/allenai/dolma | Apache-2.0 | 별 1,578, 마지막 push 2026-08-24 |
| 가중치 OLMo-2-1124-7B, -13B, 0325-32B | huggingface.co/allenai | Apache-2.0 | 7B 매개변수 7,298,617,344, 13B 13,716,198,400, 32B 32,234,279,936(safetensors 총합) |
| 사전학습 데이터 olmo-mix-1124 | HF `allenai/olmo-mix-1124` | ODC-BY | 이 분석에서 받지 않음 |
| 중간학습 데이터 dolmino-mix-1124 | HF `allenai/dolmino-mix-1124` | ODC-BY | 이 분석에서 받지 않음 |
| SFT 믹스 tulu-3-sft-olmo-2-mixture | HF `allenai/tulu-3-sft-olmo-2-mixture` | ODC-BY | 이 분석에서 받지 않음 |
| 학습 로그 | Comet(32B), W&B(7B, 13B) | | 전체 기록은 받지 않음 |
