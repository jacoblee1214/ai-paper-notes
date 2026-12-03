# 02. 계보와 관련 연구: The FineWeb Datasets (arXiv:2406.17557)

## 1. 계보: 구성 요소별 출처

논문이 직접 인용하거나 코드에서 확인되는 출처입니다(§2, §3, 부록 E).

| 구성 요소 | 출처 | 이 논문에서 바뀐 점 |
|---|---|---|
| WARC에서 trafilatura 추출 | RefinedWeb(Penedo et al. 2023)과 The Pile의 jusText 계열 | 추출기 선택을 WET와 비교하는 절제로 정당화(그림 1) |
| fastText 언어 식별, 점수 0.65 | CCNet, RefinedWeb | 임계값 0.65를 그대로 사용(코드 `LanguageFilter` 기본값도 0.65) |
| 품질·반복 필터 | MassiveText(Gopher, Rae et al. 2022) | 원 임계값 그대로 |
| MinHash 중복 제거 | Broder 1997, RefinedWeb | 해시 9,000개가 아니라 112개(14×8), 5-gram. **덤프별로 따로** 적용 |
| C4 필터 | C4(Raffel et al. 2020) | terminal punctuation만 제외 |
| 휴리스틱 필터 임계값 정하기 | 보통은 데이터 눈검사(C4) | 50여 개 통계를 "좋은 데이터"와 "나쁜 데이터"에서 비교해 후보 16개를 만들고 28B 절제로 고름 |
| 교육성 분류기 | phi-3, Llama 3가 비공개로 썼다는 서술(§4); 가산식 점수 프롬프트는 Yuan et al.(§4) | 공개 구현, Llama-3-70B-Instruct 주석 46만 개, 임베딩 위 선형 회귀 |
| 작은 모델 절제로 데이터 선택 | 논문은 따로 계보를 쓰지 않음(RefinedWeb 등 이전 데이터 논문도 같은 방식을 씀) | 1.71B/28B 토큰을 기본 단위로, 350B로 확인 |

**가까운 대안(데이터 쪽)**: RefinedWeb(퍼지 MinHash와 정확 부분문자열 중복 제거 둘 다), Dolma(Bloom 필터 URL·문서·문단 중복 제거), RedPajama-V2(라벨만 붙이고 필터는 사용자에게), SlimPajama(RedPajama 위 추가 MinHash), Matrix(그림 10에서 MMLU 2위). 모두 §2에 서술이 있고 그림 10에서 350B 토큰 표본으로 비교됩니다.

## 2. 이 저장소의 다른 분석과의 관계

- 이 저장소의 `eval_error_bars/`(arXiv:2411.00640, 평가에 오차 막대 붙이기), `little_power/`(arXiv:2010.06595, 검정력), `small_scale_proxies/`(arXiv:2309.14322, 작은 모델 대리 실험), `test_set_contamination/`(arXiv:2310.17623, 벤치마크 오염 증명)가 이 논문의 평가 설계(작은 모델, 1000문항, 시드 2개, 오염 점검 없음)를 읽는 틀입니다. `03` §3은 첫 둘의 관점(표준오차, 검출력)을 이 논문에 적용한 것입니다.
- 같은 묶음 폴더(`data_constrained/`, `dclm/`, `dedup/`, `olmo/` 등)는 이 폴더가 끝난 뒤 서로 읽습니다. 현재 `dclm/`와 `dedup/`는 만들어지지 않아 아래는 reading_list와 arXiv 초록 수준입니다.

## 3. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 메모 |
|---|---|---|---|---|---|
| datatrove(처리 라이브러리, `examples/fineweb.py`) | github.com/huggingface/datatrove | Apache-2.0 | 3,446 | 2026-12-02 | HEAD 커밋 `90242a8aae5d`를 `repo/`에 얕게 clone(39 MB), 정적으로만 읽음. **논문 시점 판이 아니라 2026-12 HEAD** |
| nanotron(절제 모델 학습) | github.com/huggingface/nanotron | Apache-2.0 | 2,879 | 2026-10-08 | 읽지 않음 |
| lighteval(평가) | github.com/huggingface/lighteval | MIT | 2,594 | 2026-11-18 | 평가 설정 파일은 데이터셋 저장소의 `lighteval_tasks.py`(14.7 KB)를 받아 읽음 |
| FineWeb 데이터셋(HF) | huggingface.co/datasets/HuggingFaceFW/fineweb | ODC-By 1.0 | - | 2025-07-11(저장소) | 15T 토큰, 28,147개 파일. **`eval_results.csv`(439 KB, 350B 실행 7개의 1,000 스텝 간격 평가)를 받아 `03`에서 재계산** |
| FineWeb-Edu 분류기 | huggingface.co/HuggingFaceFW/fineweb-edu-classifier | Apache-2.0 | - | - | 모델 카드(4.9 KB)의 분류 보고서와 혼동행렬(보류 집합 46,867개)을 `03` §6에서 사용 |
| 절제 모델 컬렉션 | huggingface.co/HuggingFaceFW (모델 105개: `ablation-exp-*`, `ablation-model-*`) | - | - | - | 가중치와 체크포인트. 받지 않음 |

사전학습 데이터셋 자체는 받지 않았습니다. 별과 마지막 push는 `gh api` 결과(2026-12-03)입니다.

## 4. 이후·동시기 연구와의 관계(초록 수준)

아래는 arXiv 초록(2026-12-03 API로 받음)과 reading_list에 적힌 내용만 근거로 합니다. 본문을 읽지 않았습니다.

| 논문 | 관계 | 이 논문의 결론과 닿는 지점 |
|---|---|---|
| **DCLM**(arXiv:2406.11794, 92번) | 같은 시기(2024-06) 독립적으로 낸 데이터 선별 벤치마크. 모델 기반 필터가 핵심이라는 결론(초록) | FineWeb-Edu의 분류기 필터와 같은 계열의 결론. 차이는 설계: DCLM은 모델·학습 레시피를 고정하고 412M–7B 규모에서 53개 평가로 데이터만 바꿔 겨룸(초록). FineWeb은 1.71B 하나에 8개 벤치마크. 92번 분석이 끝나면 두 평가 설계의 잡음 크기를 비교할 수 있음 |
| **A Bitter Lesson for Data Filtering**(arXiv:2605.19407, 271번, 2026) | 계산이 충분하면 필터가 없는 편이 낫다는 스케일링 결과(초록) | FineWeb-Edu의 8.7%(1.3T/15T) 유지율과 정면으로 부딪힘. 이 논문의 350B 토큰·1.71B는 "고계산·데이터 희소" 영역이 아니라(초록이 겨냥하는 영역) 직접 반증이 아니고 규모가 다름. 두 결과의 교차점은 `04` C2 |
| **Nemotron-CC**(arXiv:2412.02595, 226번) | 초록이 FineWeb-Edu와 DCLM을 "공격적 모델 기반 필터링으로 벤치마크 이득을 얻었지만 데이터 90%를 버린다"고 서술 | FineWeb-Edu 유지율 8.7%와 일치하는 서술. 분류기 앙상블, 합성 재작성, 휴리스틱 필터 의존 축소로 장기(15T) 학습에 맞춘 대안 |
| **Deduplicating Training Data Makes Language Models Better**(Lee et al. 2022, 논문 인용 [5], 99번 `dedup/` 예정) | 중복 제거가 성능과 암기를 개선한다는 배경 문헌(§3.4 서두) | "덤프별 중복 제거가 전역보다 낫다"는 이 논문의 결론이 그 배경과 어떻게 이어지는지는 99번이 끝난 뒤 대조. `03` §7의 대안 설명(지속 문서의 암묵적 가중)을 시험할 후보 |

**2026 보충 논문 중 이 분석과 닿는 것**: 270(학습률 감쇠와 커리큘럼)은 이 논문의 1.71B 코사인 감쇠 설정과 같은 축이지만 이번에 읽지 않았습니다.
