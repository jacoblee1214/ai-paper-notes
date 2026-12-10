# 02. 선행 연구와 계보, 자료 표

## 1. 계보

BenchHub는 세 줄기가 만나는 자리에 있습니다.

1. **벤치마크 집계와 혼합.** HELM(여러 시나리오와 지표, 참고 문헌 [37])과 MixEval(실사용 질의 분포에 맞춘 벤치마크 혼합, [47])이 "여러 벤치마크를 묶는" 방식입니다. BenchHub는 이 묶음의 내부를 열어 보는 쪽입니다. 논문이 직접 쓰는 MixEval과 Chatbot Arena의 분포는 BenchHub 분류기로 다시 라벨링한 추정치입니다(그림 4).
2. **문항 수준 주석.** FLASK([83], 사람이 기술·영역·난이도를 주석)와 ADeLe([86], 자동 요구 수준 주석)가 가장 가까운 선행입니다. 논문의 차별점 서술은 "고정된 평가 모음이 아니라 계속 통합되는 통일 표현"입니다(§1). 이 차별점은 비교 실험이 아니라 서술입니다. 같은 문항 집합에서 FLASK 또는 ADeLe 라벨과 BenchHub 라벨이 얼마나 일치하는지는 보고되지 않습니다.
3. **통제 가능한 평가와 순위 민감도.** 평가 구성에 따른 순위 변화(Perlitz 외 계열 [68, 14, 41]), 사용자 조정 리더보드와 문항 가중 [41, 24, 13]. BenchHub의 새 점은 이 민감도를 공통 분류 위에서 보이는 것이지 민감도 자체의 발견이 아닙니다.

**벤치마크 감사**(§5 Related Work)로는 오염, 타당도, 변별력, 문항 품질, 문서화 연구([25, 70, 5, 85])를 들고, 이들이 "생태계 수준에서 덮인·빠진·중복 사용된 내용"을 다루지 않는다고 구분합니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 백본 분류기 | Qwen2.5-7B-Instruct 미세조정(Axolotl, DeepSpeed ZeRO-3, A6000 x4, 약 5시간, 부록 F.1) | 학습 데이터는 GPT-4o가 만든 "가상 질의 설명"(합성 근거). 실제 질의가 아님(부록 C.1.1) |
| 주제 분류 체계 | 여러 지식 분류 체계를 통합(부록 E), Global MMLU의 사람 검증 세부 범주로 다국어 분류기 학습(부록 C.3.1) | 소분류 64개 |
| 문화 특수성 | Global MMLU의 문화 민감/불가지 이진 구분을 따름([67]) | v1의 국가별 target에서 이진으로 바뀜 |
| 중복 제거 | MixEval식 임베딩 + t-SNE 균등 표집(부록 B.2.1) | 합성 중복 60개를 넣은 주입 실험으로만 검증 |
| 교차 벤치마크 중복 | all-mpnet-base-v2, paraphrase-multilingual-mpnet-base-v2 코사인(부록 D.3) | 영어 285쌍, 한국어 103쌍 |
| 평가 도구 | HRET(Haerae Evaluation Toolkit)와 연동(공식 저장소 README) | |
| 순위 안정성 지표 | Spearman, Wilcoxon, Mann-Whitney U, Benjamini-Hochberg(§4.2, 부록 C.2) | |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 | BenchHub에서 가져올 대조 |
|---|---|---|
| `construct_validity/` | 같은 문제의 거시판. 문헌 445편을 사람이 코딩해 "측정하려는 것이 정의됐는가"를 따짐 | BenchHub는 "구성(composition)"을 정의하지만 이것은 구성 타당도가 아니라 내용 분포의 기술임. 분류 라벨이 구성 개념과 맞는지는 별개 |
| `benchmark_health_index/` | 점수 분포로 벤치마크를 점수화. 입력이 모델 점수뿐 | BenchHub는 문항 내용을 입력으로 삼음. 둘 다 "벤치마크 감사"이지만 입력이 반대(점수 대 내용). BHI의 순위 구간 부재와 BenchHub의 순위 변화 판정 부재가 같은 약점(`03` §3) |
| `evaluation_cards/` | 평가 보고 틀. 카드에 구성 정보를 담자는 방향 | BenchHub의 속성 분포를 카드의 "구성" 신호로 쓸 수 있는지. 단 라벨 신뢰도 보고가 선행 조건 |
| `imagenet_reannotate/` | 라벨 오류가 순위와 정확도에 미치는 영향(원 라벨 약 12% 오류) | BenchHub 라벨(주제 정확도 0.871)이 만드는 오분류가 구성 분석에 미치는 영향의 유사 사례. 다만 BenchHub는 라벨 오류를 순위가 아니라 "광고 범위 밖 비율"에 연결해 시험함(표 4) |
| `paichecker/`, `leaderboard_hacking/` | 이웃 순위 구분 가능성과 표본 오차를 짝 부트스트랩, 순위 구간으로 점검하는 방식 | 같은 방식을 BenchHub 표 21·23에 적용(`03` §4–5). 문항별 결과 파일이 없어 해석적 근사로 대체 |
| `eval_error_bars/`, `little_power/`, `statistical_precipice/` | 점수에 오차 막대, 짝 비교 검정력, 구간 추정 | BenchHub 본문은 점수 표준오차와 순위 구간을 보고하지 않음 |
| `sycophancy/` 외 판정자 계열(`llm_as_judge/`, `rubric_judge_agentic/`) | LLM 판정자의 사람 일치도와 상수 바닥 점검 | 부록 F.4의 자유 서술 LLM 판정자는 모델 이름과 일치도가 없음. 맞춤 평가 (a) 법률 챗봇은 자유 서술 부분집합을 포함 |
| `gsm_symbolic_reeval/`, `test_set_contamination/`, `swebench_illusion/` | 벤치마크 오염 | BenchHub 부록 G.4 오염 모의 5개 모델 비교(`03` §6) |


## 4. GitHub·자료 표

| 자료 | 위치 | 크기 | 라이선스 | 비고 |
|---|---|---|---|---|
| 코드 | github.com/rladmstn1714/BenchHub | 저장소 1.6 MB(`repo/` 얕은 clone), 별 13개 | 저장소 라이선스 파일 없음(GitHub API license null) | 마지막 push 2026-09-27, 분석 커밋 `be63b4332536599312c0c6ebb0d2c75c4980f5b2`, README에 ICML 2026 CTB 워크숍과 NeurIPS 2026 E&D 포스터 채택 문구 |
| 한국어 데이터 | HF `BenchHub/BenchHub-Ko` | `data.jsonl` 173.7 MB | 카드에 라이선스 없음 | 마지막 수정 2026-05-07. 50 MB 한도 초과라 받지 않고 앞 2 MB만 범위 요청(`data/ko_head.jsonl`) |
| 영어 데이터 | HF `BenchHub/BenchHub-En` | `data.jsonl` 7,497,032,447 바이트(7.5 GB) | 카드에 라이선스 없음 | 받지 않음. 카드 제목은 v1 제목 |
| 영어 초기판 | HF `BenchHub/BenchHub_En` | 데이터 파일 없음 | cc-by-nc-nd-4.0 | 2025-05-16 |
| 분류기 | HF `BenchHub/BenchHub-Cat-7b` | 저장소 전체 259.9 GB(체크포인트와 옵티마이저 상태 포함, HF API blobs 합계). 받지 않음 | apache-2.0(카드) | 마지막 수정 2025-06-06(v1 시기). 공식 코드 `pipeline/categorize.py`가 사용 |
| 웹 데모 | HF Space `BenchHub/BenchHub` | | | 사용하지 않음 |

원천 데이터셋 라이선스(표 7·8)를 합산하면 영어·한국어 표 7의 395,271문항 중 37,394(9.5%)가 nd 계열(KMMLU·CLIcK의 cc-by-nd와 HAE-RAE의 cc-by-nc-nd), 10,047(2.5%)이 nc 계열(cc-by-nc, nc-sa), 124가 "unknown"입니다. 표 8 다국어는 문항 수가 가장 큰 Eli5-indo(245,274)의 라이선스가 "-"라 표시돼 있고 이것 하나가 다국어 합계의 55%입니다(`03` §1). 파생 평가 세트를 공개·재배포할 때 이 조합이 문제가 될 수 있다는 점은 논문도 "책임 있는 재사용" 단락(§2.3)에서 인정하고 라이선스 보고 도구를 제공한다고 적습니다. 다만 공식 저장소의 라이선스·인용 표(`dataset/dataset_info.csv`)는 38개 데이터셋(v1의 38개 벤치마크에 해당, TriviaQA 포함)만 담고 있어 v2 표 7·8의 일부(도구 사용 계열 4개, 다국어 계열 전체)는 이 도구로 보고되지 않습니다(`04` D1).
