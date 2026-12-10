# 02. 계보와 관련 연구

## 1. 계보: 이 논문이 어디에 서는가

KV 캐시를 줄이는 방법은 "무엇을 기준으로 점수를 매기는가"로 나뉩니다. ReSQue는 **미래 질문이 없는 설정에서 attention 기반 제거의 질의를 어디서 구하는가**라는 한 칸에 들어갑니다.

| 질의의 출처 | 대표 방법 | 라운드마다 추가 순전파 | ReSQue와의 차이 |
|---|---|---|---|
| 요청(프롬프트) 마지막 토큰의 관찰 창 | SnapKV, PyramidKV, Ada-KV (논문 [34], [4], [14]) | 없음(요청이 이미 있음) | 스트리밍에서는 요청이 없어 쓸 수 없음 (§2.2) |
| 최근 시각 토큰의 질의 | SnapKV식 창을 영상에 적용 (그림 5의 "recent visual tokens") | 없음 | 시각 토큰의 질의는 질문과 다르게 attention함: KL 1.21-1.82 대 텍스트 질의 0.57-0.91 (§6) |
| 텍스트 대용 질의(프롬프트) | InfiniPot, StreamMem, HERMES ("Describe the video." 또는 채팅 템플릿) | 있음(라운드마다 질의 재계산) 또는 한 번 | 대용 문장이 질문과 같은 분포인지 검증 없이 가정. ReSQue는 질문 분포에 맞춰 적합 |
| 질의 통계 | Q-Filters(주성분 방향), TriAttention(평균 질의 + 노름 항), Expected Attention(가우시안 질의 모형) | 없음(Expected Attention은 최근 청크 질의 통계 필요) | 평균 질의의 attention은 attention의 평균과 다름(softmax 비선형, §2.2). ReSQue는 attention 자체를 맞춤 |
| 캐시 통계(질의 없음) | KeyDiff, InfiniPot-V(값 노름 + 시간 중복), CoRDS(코어셋), Compactor | 없음 | 질문에 대한 정보를 안 씀 |
| 학습된 soft token | Judge Q(AAAI 2026), LookaheadKV(ICLR 2026) | 있음(모델 순전파) | 라운드마다 캐시에 붙여 모델을 통과해야 함. 요청이 있는 설정이 원래 대상 |
| 학습된 신경 채점기 | KVP(Moschella 외, 2026), Fast KVzip(2026) | 있음(채점기 순전파, Fast KVzip은 은닉 상태 보관) | 캐시를 읽는 네트워크가 필요 |
| 학습된 고정 질의 | **ReSQue** | **없음(행렬곱 한 번)** | 헤드별 질의 벡터를 목표 attention에 직접 적합 |

영상 쪽 스트리밍 계보는 슬라이딩 윈도(StreamingLLM, VideoLLM-online류), 외부 메모리·검색(ReKV, MovieChat, LiveVLM 등 논문 [11], [54], [44]), 모델 학습형 스트리밍(VideoLLM-online, VideoChat-Online)이 있고, ReSQue는 **고정 예산 아래 동결된 MLLM의 KV 제거**에 속해 검색·오프로드형과는 메모리 모형이 다릅니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | ReSQue에서의 쓰임 |
|---|---|---|
| 슬라이딩 윈도 + 시스템 프롬프트 | StreamingLLM (Xiao 외, ICLR 2024) | SWA 기준선. 시스템 프롬프트를 남기고 최근 프레임만 유지. 싱크 토큰 여러 개를 두는 원래 방식과 다름 |
| attention 점수 기반 제거 | H2O, SnapKV, Scissorhands | 점수 정의 `softmax(qK^T/√d)`의 원형 |
| RoPE 회전을 질의에 적용 | RoFormer (Su 외) | 식 8의 R_p |
| 질의/키 통계로 중요도 추정 | Q-Filters, TriAttention, Expected Attention | 최강 기준선이 TriAttention |
| 학습된 질의로 미래 attention 맞추기 | Judge Q, LookaheadKV, KVP | 매개화 실험(§4.3)의 대조군 |
| 분포 일치 목적(KL) | 지식 증류(TinyBERT, FiD 증류 등 [26], [27]) | 식 5 |
| Muon 최적화기 | Jordan 외 2024 | 적합에 사용 |
| 그룹 질의 attention(GQA) | 세 백본의 구조(논문은 GQA 원 논문을 인용하지 않음) | 층·KV 헤드별 max 집계 (Supp. A.2) |
| 영상 청크 처리 | InfiniPot-V | 6프레임 청크, 프레임 샘플링 설정을 따름 |

## 3. 자료 표 (GitHub·프로젝트, 2026-12-10 확인)

| 항목 | 값 |
|---|---|
| 공식 코드 | github.com/KAIST-Visual-AI-Group/ReSQue |
| 라이선스 | 표시 없음(`gh api` license null) |
| 별 / 마지막 push | 5개 / 2026-12-01T07:23:40Z |
| 생성 | 2026-11-30T15:52:45Z |
| 내용 | `README.md`(2.1 KB)와 `assets/teaser.png`(222 KB)뿐. README에 "## Code: Coming soon." |
| 최신 커밋 | `f1070babd2c496de39532df9a079a8fdcc69fe0c` ("README: arXiv badge") |
| 프로젝트 페이지 | resque-streaming-kv.github.io. 요약, 표, 정성 예시, BibTeX(@article, arXiv preprint). 학회 표기 없음 |
| 저자 | Daehyeon Choi, Sangwoo Youn, Chanho Park, Jaihoon Kim, Phillip Y. Lee (KAIST), Byung-Kwan Lee (NVIDIA), Minhyuk Sung (KAIST) |
| 평가 데이터 | MLVU, Video-MME, LongVideoBench, VStream-QA(RVS-Ego, RVS-Movie). 보정은 NExT-QA 검증 셋 |

코드가 없으므로 clone하지 않았습니다(README와 이미지 하나뿐이라 `repo/`를 만들지 않음). 따라서 `04`는 코드 대조가 아니라 주장 검증입니다.

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `streamingllm/` | ReSQue의 SWA 기준선의 원형. 그 분석은 윈도만 쓰면 모델마다 크게 나빠지고 싱크 토큰을 남기면 복구된다는 것을 보였습니다. ReSQue의 SWA는 시스템 프롬프트만 남기는 형태라 싱크 처리 방식이 다르고, 표 13에서 SWA가 8/9 설정에서 최하위입니다(우리 재계산 `03` §1). 기준선이 약한 편이라는 점은 SWA 대비 개선 폭(2.7-11.1점)을 읽을 때 유의 |
| `attention_sink_emerges/` | 싱크가 어떤 학습 조건에서 생기는지 다룹니다. ReSQue는 "첫 토큰/시스템 프롬프트는 점수 매기지 않고 남긴다"는 처리(Supp. A.2)로 싱크 문제를 피합니다. 영상 토큰 사이의 싱크는 다루지 않음 |
| `pagedattention/` | KV 메모리를 블록으로 관리하는 직교 기술. ReSQue의 6K 캐시 0.3-0.8 GB에서는 단편화보다 압축률이 더 지배적(`03` §6) |
| `specdec_illusion/` | 속도 주장의 측정 조건(하드웨어, 반복, 기준선 구현)을 따지는 사례. ReSQue의 지연 비교(구현 상이, 분산 미보고)에 같은 시각이 필요(`04` C5) |
| `flashattention/`, `flashattention4/` | 커널 수준 최적화. ReSQue는 점수 계산을 하나의 Triton 커널로 융합하며 148 ms에서 93 ms로 줄였다고 보고하므로, 이득의 상당 부분이 알고리즘이 아니라 구현입니다(`03` §6) |
| `construct_validity/`, `benchmark_health_index/` | 벤치마크 표본 수와 군집 점검 방식을 가져다 `03` §2의 SE 계산에 사용 |
| `ttc_scaling/` | 추론 시 계산을 줄이는 방향과 반대 축. 직접 관련 없음 |


## 6. 가까운 대안과 아직 비교되지 않은 것

- 학습형 대안(Judge Q, LookaheadKV, KVP, Fast KVzip)을 본 비교표에 넣지 않았습니다. 이들은 "요청이 있는" 설정이 원래 대상이라 제외 이유는 이해되지만, 같은 보정 데이터로 학습한 "-like" 한 설정씩만 매개화 실험에 있습니다.
- 오프로드·검색형(ReKV, LiveVLM)은 전체 KV를 CPU 메모리나 디스크에 두므로 같은 예산 비교가 되지 않습니다.
- 병합형(Dynamic Memory Compression 등, 논문 [43], [58])과 양자화형(KIVI, KVQuant, [24], [38])과의 결합은 논문이 미시험이라고 적었습니다(Supp. E).
