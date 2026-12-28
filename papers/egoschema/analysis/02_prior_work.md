# EgoSchema 계보와 자료

## 1. 이 논문이 서 있는 자리

- **원료:** Ego4D(Grauman 외 2022). 3분 클립을 자르고 사람이 단 시간 내레이션(분당 10개 이상)을 LLM의 입력으로 씁니다. 그래서 질문·정답은 "내레이션에 적힌 것"에 묶이고 영상 픽셀이 직접 라벨의 근거는 아닙니다(§3.1.1, 데이터시트). Ego4D는 1인칭 영상이라 편향도 상속합니다(결론의 Limitations).
- **가까운 선행:** 장편 영상 과제 LVU(Wu-Krähenbühl 2021, 좋아요 수·관계 예측), MAD(영화 문장 정합, 영화 영상 비공개), NExT-QA·AGQA·ActivityNet-QA·MSRVTT-QA·iVQA(짧은 클립 QA). 비교는 인증서 길이로 합니다(그림 3, §2 Related Works).
- **독자적 기여:** (1) 시간 인증서(§3.2) (2) LLM 생성 + 규칙/LLM 필터 + 사람 2회 검수 파이프라인(그림 4) (3) 3분 클립, 5지선다, 제로샷 전용.
- **구성 요소별 출처:** 질문·오답 생성은 GPT-4, Bard, Claude(부록 5, 프롬프트 두 세트 A·B), blind 필터는 LLM 추측, 평가 모델은 FrozenBiLM(Yang 외 2022), VIOLET(Fu 외 2022), mPLUG-Owl(Ye 외 2023), InternVideo(Wang 외 2022)입니다.

## 2. 이후 문헌이 어떻게 썼고 무엇이 바뀌었나

- **점수의 상승.** 논문 최고 32%(2022-12 InternVideo) → LLaVA-OneVision 72B 62.0, GPT-4o 72.2, Qwen2-VL-72B 77.9, Qwen2.5-VL-72B 76.2(해당 폴더 표). CVPR 2025 Ego4D EgoSchema 챌린지에서 HCQA-1.5가 블라인드 테스트 약 77%로 3위(웹 검색 요약, 원문 미확인). 공개된 사람 기준선 75–76%와 구별되지 않는 수준까지 올랐습니다(`03` 7절).
- **캡션 + LLM으로 풀림.** LLoVi(arXiv:2312.17235, Zhang 외)는 짧은 클립 캡션을 LLM에 넣는 틀로 전체 집합 제로샷 50.3%를 얻었고, 논문 표 6의 이전 최고 InternVideo 32.1%(v1 값)를 18.2%p 앞섰다고 적습니다(LLoVi 표 6). "장기 시간 이해가 필요하다"는 문항이 캡션 요약만으로 상당 부분 풀린다는 뜻이며, 인증서 길이가 곧 모델이 시간 모델링을 요구받는 정도가 아니라는 반례의 방향입니다(해석, 원문 표를 직접 대조한 것은 이 한 줄뿐).
- **blind 점수.** 웹 검색 요약에 따르면 이후 논문들이 영상 없이 LLM만으로 전체 집합 30.8–38.2%, 500문항 27%, 그리고 2026 논문은 EgoSchema의 blind 정확도가 우연보다 27.6%p 높다고 보고합니다(arXiv:2611.11062 등, 표는 직접 확인하지 못함). 이 폴더의 길이 규칙(`03` 3절)은 같은 문제를 모델 없이 보기 글자 수로 드러냅니다.
- **후속 벤치마크.** Video-MME(`242`), Perception Test(`241`), MLVU, LongVideoBench, LVBench 등이 EgoSchema와 나란히 인용됩니다(Qwen2.5-VL 표 8 등). 이 폴더 분석과 `video_mme/`, `perception_test/`에서 함께 읽을 수 있습니다.
- **500문항 부분집합 관행.** 공식 저장소는 정답을 500문항만 공개하고(`subset_answers.json`), 전체 5,031문항은 Kaggle 리더보드나 검증 서버(`validate.py`)로 채점합니다. 이후 논문은 부분집합과 전체를 모두 보고하는 일이 흔하고, 같은 모델이 두 집합에서 10%p 이상 다를 수 있습니다(`internvideo2/`의 표 19 해석, 미확정). 두 집합이 같은 분포가 아니라는 것을 보기 길이 분포가 뒷받침합니다(`03` 3절).
- **Ego4D 사전학습 겹침.** 이후 모델 다수가 Ego4D류 영상·내레이션을 사전·후학습에 쓰고, EgoSchema 클립은 Ego4D의 같은 원본 영상에서 옵니다. 클립이 후속 모델의 학습 분할과 겹치는지는 `uid_to_ego4d.json`의 영상 ID와 각 모델의 학습 목록을 비교해야 하고 이번에 하지 않았습니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `benchmark_health_index/` | 점수 행렬로 벤치마크의 변별력·포화를 지수화. EgoSchema는 158개 중 157위, 공개 출력에서 모델 3개로 EDR = 0 |
| `agentic_benchmark_checklist/` | 벤치마크 설계 점검표. "아무것도 안 하는 기준선이 얼마나 맞히나"의 영상판이 `03` 3절의 길이 규칙 |
| `fm4d_memory/` | 신 벤치마크의 점수 구분 가능성과 군집 효과를 닫힌 식으로 점검한 선례. 같은 틀을 `03` 5·7절에 씀 |
| `llava_onevision/`, `qwen2_vl/`, `qwen25_vl/` | EgoSchema 점수를 보고하는 모델 논문. 평가 집합(전체 대 500)이 표에 적히지 않음 |
| `internvideo2/` | 같은 모델의 전체 대 500문항 점수가 다르다는 기록이 있음(작업 중, 미확정). 읽기만 함 |
| `video_mme/`, `perception_test/` | 같은 묶음의 영상 벤치마크(분석 예정). 길이별 점수 비교는 그쪽에서 |

## 4. 자료 표

| 항목 | 값 | 확인일 |
|---|---|---|
| 논문 | arXiv:2308.09126 v1(2023-08-17), 라이선스 CC BY 4.0(abs 페이지). 카메라 레디는 proceedings.neurips.cc 33쪽 | 2026-12-28 |
| 학회 | NeurIPS 2023 Datasets and Benchmarks 트랙, 스포트라이트 포스터(Poster Session 6, #229). neurips.cc 공식 목록 JSON(`neurips-2023-orals-posters.json`)에서 제목으로 확인 | 2026-12-28 |
| 프로젝트 | egoschema.github.io | - |
| 코드·데이터 | github.com/egoschema/EgoSchema, 커밋 `505c787`(2024-12-30), 별 123, GitHub 라이선스 칸 비어 있음(데이터는 Ego4D 라이선스), `questions.json` 4.56 MB, `subset_answers.json` 21.5 KB, `uid_to_ego4d.json` 683 KB | 2026-12-28 |
| 영상 | Kaggle(`egoschema-public`, 약관 동의), Wasabi 링크(`uid_to_url.json`은 7일 만료), 구글 드라이브. 이번에 받지 않음 | - |
| 평가 코드 | `benchmarking/`의 FrozenBiLM, InternVideo, mPLUG-Owl, VIOLET(정답 필요) | - |
| 리더보드 | Kaggle(`egoschema-public`), `README`의 "공개 리더보드 곧 공개"는 현재 값과 다름 | - |
