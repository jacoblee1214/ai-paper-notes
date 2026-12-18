# 02. 계보와 관련 연구

## 1. 계보

```
의학 임상시험 등록 (Declaration of Helsinki 등)
   → 심리학 재현 위기 (Open Science Collaboration 2015)
      → Munafò 외 2017 선언, Nosek 외 2018 "preregistration revolution", Chambers 2019 등록 보고서
         → van't Veer & Giner-Sorolla 2016 템플릿, Haven & Grootel 2019 질적 연구용
            → [이 논문, NAACL 2021] NLP 적용 + 논문 유형별 질문
               → Søgaard 외 EACL 2023 (찬반 대화), van Miltenburg NEJLT 2023 (자원 논문 등록 보고서 제안)
```

### 구성 요소별 출처

| 이 논문의 요소 | 출처 | 비고 |
|---|---|---|
| 사전 등록 정의, 탐색 대 확증 | Nosek 외 2018 (PNAS) | §1 |
| garden of forking paths | Gelman & Loken 2013, 2014 | §1, §5. 연구자가 "가설을 미리 세우지 않아도" 다중 비교 문제가 생긴다는 주장 |
| 양식 (표 1) | AsPredicted, Simmons 외 2017 (Data Colada) | 8항목, 본문에 그대로 인용 |
| 질적 연구용 양식 | Haven & Grootel 2019 | 11항목 |
| 등록 보고서 | Chambers 2019 | §4 |
| 서베이는 PRISMA | Moher 외 2009, Liberati 외 2009 | §3 |
| 인간 평가 양식 | Shimorina & Belz 2021 (HEDS), Howcroft 외 2020 | 부록 A.8.1에서 발췌 |
| 보고 지침 | Dodge 외 2019 (재현성 체크리스트), Bender & Friedman 2018 (data statement), Mitchell 외 2019, Gebru 외 2018 | §1 |
| 통계 방법 교육 | Dror 외 2018, 2020 | §1 |
| 논문 유형 | COLING 2018 논문 유형 | §3 |
| 한계 세 가지 | van 't Veer & Giner-Sorolla 2016, Szollosi 외 2020 | §7 |
| 새 시험 집합으로 복제 | Recht 외 2019 | §5 |

새로 보태진 것은 (1) NLP 논문 유형별 질문 목록(부록 A), (2) NLP의 "데이터" 세 종류 구분과 A.1의 판단(공개 시험 집합이 있어도 출력과 점수가 없으면 등록 가능), (3) 등록 보고서를 NLP에 옮기자는 입장입니다. 사전 등록 자체와 양식 틀은 다른 분야에서 가져왔습니다.

## 2. 가까운 대안과 이 저장소의 관련 분석

| 대안 | 무엇을 하나 | 이 논문과의 관계 |
|---|---|---|
| 재현성 체크리스트(Dodge 외 2019) | 실험 후 **보고**할 항목 | 사후 보고. 사전 등록은 **사전** 약속. 논문이 둘을 같은 맥락에서 언급 |
| 통계 방법 | [`little_power/`](../little_power/): 검정력·최소 검출 효과를 계산해 표본 크기를 정당화 | 논문 각주 4가 "검정력 분석으로 표본 크기를 정당화하라"고만 씀. 양식 A.3에는 표본 크기 문항이 없음(`03` §1) |
| 통계 보고 | [`statistical_precipice/`](../statistical_precipice/): 소수 실행에서 점추정이 불안정, 구간·IQM 권고 | 사전 등록 양식에 시드·실행 수 문항이 없는 것과 연결(`03` §3) |
| 평가 오차 표기 | [`eval_error_bars/`](../eval_error_bars/) | 양식의 "분석 계획" 항목이 구체화해야 할 내용 |
| 보고 틀 | [`evaluation_cards/`](../evaluation_cards/): 보고 틀의 한 항목이 "사전 등록 URL", 스키마 필드 `preregistration_url`은 코드가 항상 NULL | 이 필드가 비어 있는 것은 구조적이라 채택률의 증거가 아님 |
| 벤치마크 보고 점검표 | [`agentic_benchmark_checklist/`](../agentic_benchmark_checklist/), [`construct_validity/`](../construct_validity/), [`benchmark_health_index/`](../benchmark_health_index/) | 사후 점검 도구. 사전 등록은 계획 쪽 도구 |
| 시험 집합 오염 | [`test_set_contamination/`](../test_set_contamination/) | A.1의 "데이터를 이미 봤는가" 문제와 같은 계열 |

## 3. 이후 문헌 (2021 이후)

웹 검색 4회와 arXiv API·Anthology 페이지로 확인했습니다. 아래는 확인한 범위입니다.

| 문헌 | 확인한 내용 | 확인 방법 |
|---|---|---|
| Søgaard, Hershcovich, de Lhoneux. *A Two-Sided Discussion of Preregistration of NLP Research* (arXiv:2302.10086, 2023-02-20, arXiv comment "EACL 2023") | 이 논문에 직접 답하는 찬반 대화. 이 논문의 이점 네 가지(탐색·확증 구분, 낚시·HARKing 방지, 출판 편향, flag-planting)와 대화에서 보탠 다섯째(조기 피드백)에 대해 (a) 결과를 안 뒤 가설을 가져오는 관행(r-harking) (b) 확증 연구로 쏠림 (c) 확증을 탐색으로 재분류할 수 있어야 함 (d) 출판 편향 증가 가능 (e) flag-planting 증가 (f) p-hacking 증가 (g) 위험 감수 감소를 논의. 결론: NLP는 복제 인프라가 있고 회전이 빨라 사전 등록의 이점이 상대적으로 작고, 고위험 응용에는 고려할 만하다 | PDF 본문 읽음(arXiv v1) |
| 같은 논문 각주 8 | ICCV 2019(preregister.vision)와 NeurIPS 2021(preregister.science) 사전 등록 워크숍이 "아직 출판이나 관행 변화로 이어지지 않은 듯하다", Gundersen(2021)은 사전 등록을 지원하는 AI 학회가 없다고 불평 | 같은 PDF |
| van Miltenburg. *Resource papers as registered reports: a proposal* (NEJLT 2023, 2023.nejlt-1.1) | 자원 논문을 등록 보고서로 낼 수 있게 하자는 편지 형식 **제안**. 1.3절이 이 논문과 Søgaard 외 2023을 요약하고 사전 등록의 행정 부담 증가 가능성을 각주로 인용(Sarafoglou 외 2022, Hostler 2023, 두 문헌 원문은 보지 않음) | PDF 앞부분 읽음 |
| NeurIPS 2020 워크숍 "The pre-registration experiment: an alternative publication model for machine learning research" (2020-12-11) | 워크숍 페이지의 존재와 제목·날짜만 확인. 후속 페이지(NeurIPS 2021)가 이를 파일럿으로 부름. 결과 보고서는 찾지 못함 | 검색 결과 페이지 |
| ReproHum(다기관 인간 평가 재현, HumEval 2023–2024) | 다기관 재현 프로젝트이고 공통 데이터시트(HEDS)를 씀. **이 프로젝트가 사전 등록을 쓰는지는 검색으로 확인하지 못함** | 검색 결과 요약 |

**ACL·EMNLP·NAACL에 등록 보고서 트랙이 생겼는가:** 두 번의 검색(영문 질의)에서 찾지 못했습니다. 이것은 "없다"의 확인이 아니라 "이 검색으로는 찾지 못했다"입니다. 학회 CFP 페이지를 직접 보지 않았습니다. 인용할 때는 "2021년 논문은 NLP 저널에 등록 보고서가 없다고 서술했다"로 쓰고 현재 상태를 단언하지 않는 편이 안전합니다.

## 4. 공식 자료 표

| 항목 | 값 | 확인일 |
|---|---|---|
| 논문 | [aclanthology.org/2021.naacl-main.51](https://aclanthology.org/2021.naacl-main.51/), DOI 10.18653/v1/2021.naacl-main.51 | 2026-12-18 |
| arXiv | [2103.06944](https://arxiv.org/abs/2103.06944) v1 2021-03-11, v2 2021-03-23, cs.CL, CC BY 4.0 | 2026-12-18 |
| 공식 코드 | 없음 (입장 논문, 양식은 부록의 텍스트) | |
