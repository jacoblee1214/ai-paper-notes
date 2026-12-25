# 02. 계보와 이후 문헌: Flamingo (arXiv:2204.14198)

이후 문헌의 판정은 **제목·초록 수준**을 기본으로 하고, 본문을 직접 열어 확인한 부분만 그렇게 표시했습니다(arXiv PDF를 `curl`로 받아 `pdftotext`로 읽음: Idefics2, NVLM, OpenFlamingo, MM1 — 임시로 받아 커밋하지 않음). 확인일 2026-12-26.

## 1. 계보: 무엇을 이어받았고 무엇이 새로운가

| 요소 | 출처 | Flamingo가 한 일 |
|---|---|---|
| 얼린 LM 위에 시각 조건 | Frozen (arXiv:2106.13884, 소프트 프롬프트로 이미지 임베딩을 LM 입력 앞에 붙임) | 입력 토큰이 아니라 LM 층 사이의 교차 어텐션으로 넣음. 영상·인터리브 입력으로 확장(§4 Related work) |
| 학습 가능한 질의로 고정 개수 토큰 | Perceiver (arXiv:2103.03206), DETR | 키·값에 잠재를 이어 붙임(부록 A.1.1에서 "slightly better"라고만 씀). 이미지·영상 공통 |
| 0 초기화 게이트 | LSTM의 게이트(논문 참고문헌 [41])와 ReZero(참고문헌 [4], 0 초기화 스칼라). LLaMA-Adapter(arXiv:2303.16199)의 zero-init gating은 이후 | §2.2가 [41]의 tanh 게이팅과 [4]의 0 초기화를 인용. 용도는 "얼린 LM을 시작 시점에 보존" |
| 대규모 LM 퓨샷 | GPT-3, Chinchilla(arXiv:2203.15556) | 70B Chinchilla를 얼린 채 시각 조건 추가 |
| 인터리브 웹 문서 학습 | CM3(§4에서 대비), 이후 OBELICS(arXiv:2306.16527) | M3W(약 4300만 웹페이지, 비공개), 이미지 ≤ 5개·256토큰 |
| 이미지별 마스킹 | (논문의 새 요소) | 텍스트 → 직전 이미지 하나. 학습 N = 5, 평가 N = 32 |

기여는 부품이 아니라 조합입니다(얼린 LM + 시각 질의 압축 + 게이트 교차 어텐션 + 이미지별 마스크 + 인터리브 웹 자료). 절제(표 3, 표 10)는 이 조합 안에서의 비교입니다.

## 2. 이후 문헌이 바꾼 것

| 갈래 | 문헌 | 확인 수준 | 내용 |
|---|---|---|---|
| 재현 | OpenFlamingo (arXiv:2308.01390) | 초록·소개 본문 | 3B–9B 오픈 재현. 7개 데이터셋 평균에서 Flamingo의 80–89%(초록), 소개는 3B 85%, 9B 89%. 같은 구조(직전 이미지 마스킹, Perceiver resampler)를 따름 |
| 데이터 | OBELICS/IDEFICS (arXiv:2306.16527) | 초록 | 공개 인터리브 데이터 1.41억 웹페이지, 9B·80B IDEFICS로 Flamingo 구조 재현 |
| 구조 비교 | Idefics2, "What matters when building vision-language models?" (arXiv:2405.02246) | **본문 §3.2, 표 3** | 얼린 백본에서는 교차 어텐션 66.7 대 완전 자기회귀 60.3(+약 6점)이지만, 백본을 풀면(LoRA) 완전 자기회귀 69.5 대 교차 어텐션 67.3으로 뒤집힘. 교차 어텐션 쪽이 학습 파라미터 1.3B 더 많고 추론 FLOPs 10% 더 씀. "Perceiver 없는 완전 자기회귀"는 51.8, 풀링 포함 60.3. Idefics2는 완전 자기회귀를 택함 |
| 구조 비교 | NVLM (arXiv:2409.11402) | **본문 소개·§4.3** | 같은 LLM·인코더·자료로 디코더 전용(NVLM-D)과 교차 어텐션(NVLM-X) 비교. X는 고해상도 연산 효율이 좋고 D는 OCR 정확도가 좋음. X는 Perceiver resampler를 쓰지 않음: 잠재 배열이 패치를 섞어 공간 관계를 해쳐 문서 OCR에 불리(자체 초기 탐색, 부록 C) |
| 연결기 | MM1 (arXiv:2403.09611) | **본문 §3, 그림 4** | "시각 토큰 수와 해상도가 가장 중요하고 연결기 종류는 영향이 작다"(Honeybee 보고와 반대 방향이라고 서술) |
| 연결기 | BLIP-2 (arXiv:2301.12597), Honeybee (arXiv:2312.06742), Qwen-VL (arXiv:2308.12966, resampler 계열), LLaVA (arXiv:2304.08485, MLP) | 이 저장소의 분석 | 아래 §3 |
| 대형 모델 | The Llama 3 Herd of Models (arXiv:2407.21783) | 제목만(Llama 3 본문 미확인) | NVLM 관련 연구 절은 "NVLM-X와 동시기 Llama 3-V는 게이트 교차 어텐션만 쓰고 Perceiver 모듈이 없다"고 서술(NVLM 쪽 서술을 인용). 게이트를 끄면 텍스트 전용 성능이 보장된다는 Flamingo 설계의 이점도 NVLM이 짚음 |
| 로봇 | RoboFlamingo (arXiv:2311.01378) | 초록 | OpenFlamingo 위에 정책 헤드를 붙여 CALVIN 모방 학습 |
| 안전한 초기화 | LLaMA-Adapter (arXiv:2303.16199) | 초록 | zero-init attention + zero gating으로 얼린 LLaMA의 사전학습 지식 보존. 같은 동기를 가진 독립 구현 |

요약: 2022년 이후 오픈 VLM의 주류는 이미지 토큰을 LM 입력 시퀀스에 직접 넣는 완전 자기회귀(LLaVA, Idefics2)로 이동했고, 교차 어텐션 방식은 Llama 3 계열과 NVLM-X에 남아 있습니다. Perceiver resampler는 OCR·밀집 과제에서 문제가 보고되었고(NVLM) 연결기 종류의 영향 자체가 작다는 보고(MM1)가 있습니다. 한편 Flamingo의 "이미지별 마스크로 샷 수 일반화" 성질은 같은 틀을 쓰는 OpenFlamingo에서 32샷까지 이어진다고 서술됩니다.

## 3. 이 저장소의 관련 분석

- `blip2/`: 질의 32개 Q-Former. Flamingo의 질의 압축을 계승해 질의 병목 + 2단계 학습으로 조합. README에서 Flamingo80B와 VQAv2 제로샷을 직접 비교(65.0 대 56.3)합니다. 압축 연결기의 공간 정보 손실을 토이로 확인한 결과가 있어(위치 과제), Flamingo Resampler에도 같은 질문이 걸립니다.
- `llava/`: MLP 투영, 모든 패치 토큰을 LM 입력으로. Flamingo와 결합 방식이 반대(교차 어텐션 대 입력 토큰).
- `honeybee/`(156): 리샘플러를 기준선으로 비교하고 국소성 보존 연결기를 제안. 공식 코드의 리샘플러는 Flamingo식으로 키·값에 [질의; 특징]을 이어 붙이는 구현(`honeybee/analysis/04` D4).
- 그 밖에 폴더가 있는 것: `prismatic_vlms/`, `cambrian1/`(SVA 대 Resampler), `paligemma/`, `qwen2_vl/`, `clip/`, `vit/`, `siglip/`. 확인하지 않은 이름은 쓰지 않았습니다.
- 분류 위치: 시각-언어 연결기와 결합 방식의 원형으로 BLIP-2·LLaVA와 나란히 둡니다.

## 4. 자료 표

| 자료 | 상태 | 라이선스·크기·마지막 갱신 |
|---|---|---|
| Flamingo 공식 코드·가중치·M3W·LTIP·VTP | **공개 없음.** 논문 체크리스트 3(a) "The code and the data are proprietary." (`gh api`로 DeepMind 저장소를 찾지 못함) | 해당 없음 |
| OpenFlamingo (`mlfoundations/open_flamingo`) | 오픈 재현 | MIT, 별 4,110, 마지막 push 2024-08-31 (2026-12-26 `gh api`) |
| `lucidrains/flamingo-pytorch` | 비공식 구현 | MIT, 별 1,262, 마지막 push 2022-10-18 |
| 코드 실행 | 하지 않음. 클론도 하지 않음(공식 코드가 없고 재현 저장소는 대조 대상이 아님) | |

공식 코드가 없으므로 04는 논문 ↔ 코드 대조가 아니라 주장 검증(C1–Cn)입니다.
