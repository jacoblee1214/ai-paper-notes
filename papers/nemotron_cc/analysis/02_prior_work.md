# 02. 계보와 관련 자료

## 1. 계보

| 구성 요소 | 출처 | 이 논문에서의 위치 |
|---|---|---|
| 모델 기반 품질 필터 | GPT-3의 분류기 필터, CCNet, RefinedWeb, FineWeb-Edu(Penedo 외 2024), DCLM(Li 외 2024) | 비교 대상이자 출발점. 둘 다 약 90%를 버림(§1) |
| 분류기 주석 + 선형 회귀 | FineWeb-Edu 주석 46만 문서, Snowflake-arctic-embed-m 위의 회귀 | 주석자를 Mistral 8x22B와 Nemotron-340B로 바꿈(§2.2) |
| DCLM fastText 분류기 | DCLM(OpenHermes 2.5 + ELI5 상위 글) | 앙상블의 세 번째 구성원 |
| 재작성 사전학습 | WRAP(Maini 외 2024, 이 저장소 225번 `wrap_rephrase/`) | 저품질에 쓴 Wikipedia 문체 프롬프트가 WRAP의 것(프롬프트 5) |
| 반복 데이터의 수확 체감 | Muennighoff 외 2024(`../data_constrained/`) | 합성 토큰을 만드는 동기(§2.3). "4에폭 이후 수확 체감" |
| 중복 제거 | Lee 외 2022(`../dedup/`), NeMo Curator 전역 퍼지 | 99개 스냅샷 전체에 적용해 고유 토큰 4.4T를 셈(§2.1, 표 4) |
| 합성 지식 데이터 | Phi 계열, Cosmopedia 등(§4) | 새 지식을 만들지 않고 주어진 텍스트를 재서술한다는 점에서 구분(§2.3) |
| 장기 학습 커리큘럼 | Feng 외 2024(부록 E) | 15T 학습의 2단계 혼합(9T + 6T) |

- **WRAP과의 차이.** WRAP은 재작성 문체 4종(Easy, Medium, Hard, Q/A)을 전체 웹에 같은 방식으로 쓰고 원문:합성 1:1로 섞었고 기준선이 C4, RefinedWeb, Pile이었습니다(`../wrap_rephrase/analysis/01_paper_analysis.md`). Nemotron-CC는 품질 버킷마다 다른 프롬프트를 쓰고(저품질은 잡음 제거용 재작성, 고품질은 정보 밀도·신규 토큰용 4종), FineWeb-Edu와 DCLM을 기준선으로 삼습니다. 합성이 부담하는 역할이 "빠른 학습"에서 "고유 토큰 수 늘리기"로 옮겨 갑니다.
- **DCLM과의 차이.** DCLM은 "필터를 한 번 고르고 3.8T만 남기는" 선택 문제입니다(`../dclm/`). Nemotron-CC는 버리는 쪽 데이터를 살리는 방향이라 같은 분류기(DCLM의 fastText)를 구성원 하나로 씁니다.
- **FineWeb과의 관계.** FineWeb-Edu가 유지율 8.7%라는 점이 이 논문의 출발점입니다(`../fineweb/analysis/04_code_verification.md` C3).

## 2. 이후 문헌

| 문헌 | 관계 | 읽은 범위 |
|---|---|---|
| Nemotron-H(arXiv:2504.03624, `../nemotron_h/`) | 15T·20T 사전학습 데이터로 이 데이터셋(Common Crawl 이용 약관)을 사용(§2.2.1, 이 저장소 분석에서 확인) | 이 저장소의 분석(`../nemotron_h/analysis/02_prior_work.md`)을 읽음 |
| NeMo Curator의 Nemotron-CC 합성 단계 | 논문의 SDG 프롬프트와 후처리를 코드로 공개(아래 3절) | 정적으로 읽음 |
| Nemotron-CC-v2(HF `nvidia/Nemotron-CC-v2`) | 같은 계열의 후속 데이터. HF 카드 태그가 arXiv:2508.14444를 가리킴 | 카드 메타데이터 확인. 가리키는 arXiv:2508.14444(Nemotron Nano 2)의 §2.2–§2.3은 2026-12-27에 본문을 읽음(`04` §3) |
| `../dclm/`, `../fineweb/` 분석 | 이 논문의 앞선 대조. DCLM-Baseline 3.8T는 풀의 1.6%이고 FineWeb-Edu 유지율은 8.7% | 이 저장소 분석 |

- 이후 문헌의 반박·재현은 이 폴더에서 원문을 읽지 못했습니다. 읽은 범위는 위 표에 적었고, 초록 수준의 주장은 `04`에서 따로 표시합니다.

## 3. 자료 표

| 자료 | 내용 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 | ACL Anthology `2025.acl-long.123` / arXiv:2412.02595 v2(2025-05-30) | Anthology: CC BY 4.0. arXiv abs: arXiv 비독점 배포 라이선스 | PDF 313 KB / 401 KB |
| NVIDIA/NeMo-Curator | 데이터 큐레이션 라이브러리. Nemotron-CC SDG 튜토리얼 포함 | Apache-2.0 | 별 1,968, 마지막 push 2026-12-23, 저장소 약 97 MB. 이 폴더는 sparse clone(3.7 MB, 커밋 `267df41`) |
| Nemotron-CC 데이터 | `data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/` | Common Crawl 이용 약관 | 받지 않음(6.3T 토큰) |
| 분류기 `nvidia/nemocurator-fineweb-mixtral-edu-classifier`, `...nemotron-4-edu-classifier` | 논문 §1이 공개했다고 한 분류기 | HF 카드 라이선스는 `other` | 받지 않음. 모델 카드 메타데이터만 확인 |

- 데이터와 분류기는 이 맥의 범위 밖이라 받지 않았습니다.

## 4. 공식 코드 한 줄 평가

`NVIDIA/NeMo-Curator`의 `nemo_curator/stages/synthetic/nemotron_cc/`(프롬프트 5종, 단계 클래스)와 `tutorials/synthetic/nemotron_cc/`(전처리·후처리 파이프라인)를 정적으로 읽었습니다. 저품질·고품질 SDG와 후처리는 코드로 확인되지만, 앙상블 분류기의 max 결합, 0–19 버킷팅, 5등급 매핑, 어닐링 버킷 평가는 이 clone 범위(합성 단계, `text/classifiers`, `text/filters`)에서 찾지 못했습니다(`04`).
