# 02. 계보와 관계: OLMo (arXiv:2402.00838)

## 1. 구성 요소의 출처(논문 §2.1, 표 5)

| 구성 요소 | 어디서 왔나 | OLMo의 선택 | 비고 |
|---|---|---|---|
| 편향 제거 | LLaMA, PaLM | 모든 편향 제거 | 안정성 이유(§2.1) |
| 비모수 LayerNorm | Ba 외 2016(LayerNorm) | 이득·편향 없는 LayerNorm | "가장 안전하고 가장 빠름"이라 서술하지만 비교 실험 표는 없음(RMSNorm, 모수 LN과 비교한 값 없음) |
| SwiGLU | Shazeer 2020, PaLM, LLaMA | 은닉 ≈ 8/3 D를 128 배수로 올림(11,008) | 표 5 |
| RoPE | Su 외 2021(RoFormer), 이 저장소 `roformer/` | 절대 위치 대체 | |
| 어휘 | GPT-NeoX-20B BPE | PII 마스킹 토큰을 더해 50,280, 임베딩은 50,304로 패딩 | |
| 옵티마이저 | AdamW(Loshchilov, Hutter) | β2 0.95, ε 1e-5, 감쇠 0.1 | `adamw/` 분석과 같은 계열 |
| 분산 학습 | ZeRO(Rajbhandari), PyTorch FSDP | 샤딩, bf16 혼합 정밀도 | MosaicML Composer 코드베이스 출발(감사 문구) |
| 평가 | Catwalk(AI2), Paloma(AI2) | 8과제 영점 순위 분류, bits per byte | 같은 팀의 도구 |
| 적응 | Tulu 2(Ivison 외 2023), DPO(Rafailov), UltraFeedback | SFT 3 에폭, DPO 3 에폭 | 부록 D |
| 반복 데이터 | Muennighoff 외 2023 | 2T 표본을 약 1.2 에폭 | 이 저장소 `data_constrained/`(90번)와 연결 |

**Table 5가 보여 주는 OLMo-7B만의 조합**: LLaMA 2-7B와 같은 폭·층·헤드·SwiGLU이지만 GQA 대신 full attention, RMSNorm 대신 비모수 LN, 코사인 대신 선형 감쇠, 시퀀스 2048(LLaMA 2는 4096)입니다.

## 2. 가까운 대안(공개도 기준)

| 모델 | 공개한 것 | OLMo가 더한 것 |
|---|---|---|
| LLaMA 1·2 | 가중치, 보고서(데이터 구성만) | 데이터 전체, 학습 코드, 중간 체크포인트 |
| Falcon | 가중치, 데이터 일부(RefinedWeb 부분) | 전체 데이터, 학습 코드 |
| MPT | 가중치, 데이터 분포(데이터 아님) | 데이터 자체 |
| Pythia(EleutherAI) | 가중치, 데이터(Pile), 154개 체크포인트, 코드 | 더 큰 토큰 수(2.46T 대 0.3T), 오염 제거된 평가 |
| BLOOM | 가중치, 데이터(ROOTS 일부), 코드 | 다국어 대신 영어 단일 언어, 더 큰 토큰 수 |
| RPJ-INCITE | 가중치, 데이터(RedPajama) | 같은 토큰 수 대 2.5배 |
| LLM360(Amber, CrystalCoder) | 가중치, 데이터, 체크포인트, 로그 | 논문이 가장 가까운 동시기 시도로 인정(§1) |

핵심은 "성능 우위"가 아니라 **공개 항목의 합집합**(데이터 + 코드 + 체크포인트 + 로그 + 평가 도구 + 학습 순서)입니다. 이 폭은 모델 카드가 MOF(Model Openness Framework) 1등급으로 표시하고 있습니다(HF 카드 배지, 직접 검증하지 않음).

## 3. 이 저장소와 이웃 저장소의 분석과의 관계

| 대상 | 위치 | 관계 |
|---|---|---|
| FineWeb (91번) | `fineweb/` | 350B 토큰 비교에서 **Dolma 1.6**을 기준 데이터로 씀. 공개 평가 CSV의 최종 집계에서 FineWeb 49.00 대 Dolma 1.6 48.16(SE 각 0.52, 차이 z 약 1.1, 단일 실행). 즉 FineWeb이 Dolma 대비 +0.8은 문항 표본 오차 안 |
| DCLM (92번) | `dclm/` | 7B-1x에서 기존 데이터 CORE: C4 34.2, **Dolma 35.0**, RPJ 35.3, RefinedWeb 36.9(표 2). 1B-1x와 7B-1x 사이에서 약한 데이터 4종의 순위가 바뀌고, Dolma는 1B에서 4종 중 최고 → 7B에서 3위. DCLM 표 8의 비교 대상에는 **OLMo-1.7**(2.1T 토큰, CORE 47.0, MMLU 54.0)이 있고 DCLM-Baseline 7B는 MMLU 64%. 이 논문의 OLMo-7B(2.46T, MMLU 28.3 기본 모델)와는 다른 모델 |
| Data-Constrained Scaling (90번) | `data_constrained/` | OLMo-7B의 1.23 에폭 반복(2T → 2.46T)은 해당 논문이 "최대 4 에폭은 신규 데이터와 거의 같다"고 한 영역 안. OLMo 논문이 그것을 인용해 "무시할 만하다"고 함(§3.3) |
| Curse of Recursion (93번) | `curse_of_recursion/` | OLMo는 합성 데이터를 사전학습에 넣지 않았다고 주장하지 않고 침묵. Dolma의 웹 부분은 2023-03까지 크롤링이라 LLM 생성 문서의 혼입은 상대적으로 적은 시기(추측, 검증 안 함) |

### 3.1 Dolma 분석(데이터 논문, arXiv:2402.00159 v1, 본문 64쪽)

이 저장소에 Dolma 폴더는 없어, 이번 분석에서 Dolma 논문과 HF 데이터 카드로 OLMo 논문의 데이터 수치를 맞춰 보았습니다(03 §8).

- **구성표 일치**: OLMo 표 2의 GB와 문서 수는 Dolma 표 1("v1.6 용으로 준비한 원고")과 완전히 같고, 토큰은 Llama 토크나이저(3,059B) 대신 GPT-NeoX 토크나이저(2,668B)로 바뀐 것입니다. 비는 1.147(출처별 1.11–1.23).
- **불일치 둘**: (a) 합계 GB 11,519는 행의 합 11,498.6보다 20.4 큽니다(= Project Gutenberg 크기. Dolma 표 1에도 같은 어긋남). (b) OLMo §4.2의 "Common Crawl 88.8%, 비-CC 11.2%"는 표 2에서 재계산되지 않습니다(GPT-NeoX 토큰 기준 CC 81.7%, 바이트 85.2%, 문서 85.5%). HF 파일 목록으로 센 학습 표본(`v1_5-sample`)의 CC+C4 파일 비중은 89.3%라 88.8%는 표 2가 아닌 학습 표본의 혼합비로 보입니다.
- **"Common Crawl 9,812 GB"는 CC 9,022 + C4 790**입니다(HF 카드 v1.6 표). 표의 "Common Crawl" 행이 C4를 포함합니다.
- **버전 문제**: OLMo-7B의 설정 파일 데이터 경로는 `olmo-mix/v1_5-sample`(443개 파일)이고 HF 카드는 이 표본을 "약 1.9T 토큰"이라 적습니다. 반면 표 2는 v1.6의 통계입니다. 학습 데이터가 v1.5 표본이므로 표 2가 정확히 학습 데이터를 서술하는지는 확인되지 않습니다(04 D13).
- **Dolma 논문의 OLMo-1B 결과(표 2)**: 평균 60.3(OLMo 논문 표 3은 60.4, 8개 값 평균 60.36). 같은 값이며 1B는 739,328 스텝(약 3.1T 토큰)으로 학습(Dolma 부록 D.4). OLMo 논문 표 1의 "1B 2T"와 다릅니다(04 D3).
- **Dolma의 Paloma 결과**: 1.2B 모델을 150B 토큰으로 각 데이터에서 학습했을 때 Pile, Dolma, RedPajama는 다양한 도메인에 비슷하게 잘 맞고 단일 출처 C4·mC4·RefinedWeb은 평균 퍼플렉시티가 나쁘다고 보고(Dolma §9.2, 그림 5, 읽기만 함). **OLMo 논문의 "Paloma 비교"와 다른 실험입니다.**

### 3.2 FineWeb·DCLM이 Dolma를 이긴다는 것의 의미(연결)

- FineWeb(91번): 350B 토큰, 1.8B 모델에서 Dolma 1.6과의 차이 +0.83(차이 SE 1.13, `fineweb/analysis/03` V6), 단일 실행. 
- DCLM(92번): 7B-1x에서 Dolma 35.0 대 RefinedWeb 36.9(표 2), 단 CORE는 기준선 수정 전(v1) 값(`dclm/analysis/03` §3).
- **이 분석이 보탠 것**: Dolma는 이 두 논문에서 "중간 정도의 공개 데이터"로 놓이고, OLMo-7B의 다운스트림 점수(8과제 평균 69.3, Llama 2 7B 70.5)는 학습 토큰 수가 더 많은(2.46T 대 2T) 상태에서의 결과입니다. 세 평가 묶음(OLMo의 8과제, DCLM의 CORE 22과제, FineWeb의 ablation 과제)은 과제 구성이 달라 OLMo-7B를 DCLM·FineWeb 표에 직접 올리지 못합니다. DCLM 표 8의 OLMo-1.7은 이 논문의 OLMo-7B보다 뒤 버전 모델입니다.

## 4. 이후 문헌(관계만, 초록 수준은 그렇게 표시)

| 항목 | 내용 | 상태 |
|---|---|---|
| OLMo 2(227번, arXiv:2501.00656, COLM 2025는 reading_list 표기이며 공식 목록 미확인) | 7B·13B를 최대 5T 토큰까지, RMSNorm·QK-norm·재배치 정규화·새 초기화 등 안정화, 후반 고품질 데이터 투입(Dolmino Mix), Tulu 3 후처리. OLMo와의 차이: 정규화 방식과 학습 안정화 | **초록 수준**, 앞으로 따로 분석 |
| OLMo 1.7(HF `OLMo-1.7-7B`, 2024-04) | 데이터 Dolma 1.7, MMLU 52%(논문 결론의 "24점 향상") | 모델 카드와 논문 §6 각주 |
| Pythia(Biderman 외 2023) | 가장 가까운 선행(체크포인트 공개). 오염 제거·토큰 수 규모에서 OLMo가 앞섬 | 논문 인용 |
| Dolma 업데이트(v1.7) | 퍼지 중복 제거, 새 출처 | HF 카드 |
| 이 묶음의 보충 논문 | 270(학습률 감쇠·커리큘럼), 271(A Bitter Lesson for Data Filtering), 272(멀티모달 혼합 법칙), 273(Smooth Scaling Laws Hide Stepwise Token Learning), 274(합성 데이터 검증), Data Mixing Laws, Observational Scaling Laws, Nemotron-CC | **초록 수준 관계만**: 270은 OLMo의 마지막 1000 스텝 어닐링(그림 1)과 같은 주제 |

## 5. GitHub·자료 표(2026-12-04, `gh api`와 HF API)

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `allenai/OLMo`(훈련 코드) | Apache-2.0 | 6,765 | 2025-11-24 | HEAD `090253dac6688f2532509daa7aa2eb5fae50e956`. 논문 시점 설정은 `configs/official-0724/OLMo-7B.yaml`, `OLMo-1B.yaml` |
| `allenai/dolma`(데이터 도구) | Apache-2.0 | 1,570 | 2026-08-24 | 데이터셋 자체는 ODC-BY(2024-04 변경, HF 카드) |
| `allenai/catwalk`(평가) | Apache-2.0 | 155 | 2024-05-18 | 이 논문의 표 3 평가 도구. 이 맥에서 읽기만 안 함 |
| `allenai/olmo-eval` | Apache-2.0 | 80 | 2026-12-04 | 후속 평가 도구 |
| `allenai/OLMo-core` | Apache-2.0 | 1,849 | 2026-12-03 | 후속 학습 코드 |
| `allenai/open-instruct` | Apache-2.0 | 3,959 | 2026-12-04 | 적응 학습 |
| HF `allenai/OLMo-7B`, `OLMo-1B`, `OLMo-7B-Twin-2T` | Apache-2.0 | | 2024-01-09 생성 | safetensors 6,888,095,744, 1,176,764,416, 6,888,095,744 파라미터(메타데이터) |
| HF `allenai/dolma` | ODC-BY | 1,059 좋아요 | 2024-04-17 | v1, v1.5, v1.5-sample, v1.6, v1.6-sample, v1.7 |
| W&B 학습 로그 | | | | 모델 카드 링크 `wandb.ai/ai2-llm/OLMo-7B/reports/...`. 로그인 없이 내보내기 불가라 받지 못함(04) |
