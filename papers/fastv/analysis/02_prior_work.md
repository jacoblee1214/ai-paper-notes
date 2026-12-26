# 02. 계보와 이후 연구: FastV가 무엇을 가져오고 후속이 무엇을 바꿨나

분류 축(7축 멀티모달, 6·7축 추론 효율)의 "토큰 압축" 단계에서 **LLM 안에서 시각 토큰을 버리는 방법의 기준선**입니다(`reading_list.md`의 토큰 압축 행: FastV, LearnPruner, Matryoshka Multimodal Models). 이 문서의 후속 문헌 판단은 표시한 곳 외에는 이 저장소의 다른 분석 문서의 서술과 arXiv 초록(2026-12-26 arXiv API로 읽음)에 근거합니다. 본문을 읽은 것이 아니므로 읽은 범위를 항목마다 적었습니다.

## 1. 구성 요소별 출처 (논문 §2, §4 기준)

| 구성 요소 | 논문이 가져온 곳 | FastV에서 바뀐 점 |
|---|---|---|
| ViT의 토큰 줄이기 | EViT(Liang 외 2022), SPViT(Kong 외 2022), Pumer(Cao 외 2023), PYRA(Xiong 외 2024) (§2 "Token Reduction for VLMs") | 비전 인코더 안이 아니라 **LLM 안**에서, 언어 신호(어텐션)로 고름. 논문은 "LVLM에서 시각 토큰 축소를 처음 탐구"라고 주장(§2). 같은 시기 LLaVA-PruMerge(arXiv:2403.15388, 2024-03-22)는 인코더 쪽 병합이라 축이 다름(초록 확인) |
| 어텐션을 중요도로 쓰기 | EViT 계열의 "분류 토큰이 받은 어텐션" | 분류 토큰이 없으니 "다른 토큰이 받은 평균 어텐션"(글) 또는 마지막 토큰 행(코드, `04` D1) |
| 얕은 층에 모으고 깊은 층에서 소비 | Wang 외 2023 "Label words are anchors"(정보 흐름, §3.4가 인용) | 이를 이미지 토큰에 적용하는 가정은 검증하지 않음 |
| 앵커·싱크 토큰 | StreamingLLM(Xiao 외 2023): 첫 토큰들이 어텐션을 모음(§5.4가 인용) | 그 패턴을 어텐션 마스크로 이식하면 LVLM에서 실패한다고 표 7(g)로 보임. 같은 현상이 FastV의 순위 기준을 어지럽히는지는 논문이 다루지 않음 |
| 연산 절감 방식 | FlashAttention·vLLM(커널·메모리, 결과 불변)과 StreamingLLM·FastGen(근사) 구분(§2) | 토큰 자체를 버려 어텐션뿐 아니라 FFN도 줄임(§1) |
| `../streamingllm/` | 싱크 + 최근 창 캐시. FastV 표 7(g)가 같은 마스크를 LVLM에 이식해 실패(Nocaps 13.2) | 그 분석은 텍스트 LM. 싱크는 "토큰의 의미가 아니라 위치"라는 결론(그 문서 인용 카드 3번)이 FastV의 "시스템 프롬프트 앞 절반을 버리면 붕괴"(표 7(e))와 같은 방향 |
| `../attention_sink_emerges/`, `../massive_activations/`, `../vit_registers/` | 싱크·거대 활성화·레지스터 토큰: 어텐션이 내용과 무관한 토큰에 몰리는 현상 | FastV의 "시스템 프롬프트 85%"(그림 3)는 이 현상의 LVLM판으로 읽을 수 있으나 논문은 이를 언급하지 않고 "정보를 모으는 앵커"로 해석 |

## 2. 후속 연구 (FastV를 기준선으로 쓰거나 비판한 것)

| 논문 | 읽은 범위 | FastV와의 관계 |
|---|---|---|
| **LearnPruner**(arXiv:2604.23950, `../learnpruner/`) | 이 저장소 분석(검증 모드) | LLM 어텐션 기반(FastV, SparseVLM)을 "어텐션에 의존"한다고 분류하고, 인코더 뒤 학습 모듈 + LLM 12번째 층의 텍스트 어텐션 선택을 조합. FastV를 영상·Qwen2.5-VL의 기준선으로 쓰고, LLaVA 128/64토큰에서 FastV 상대 정확도 82.1%, 71.4%를 보고. 그 분석은 FastV 값이 약한 기준선일 가능성(층, 어텐션 구현, 예산 방식이 미기재)과 표 4의 FastV 값 복사 의심을 지적 |
| **Matryoshka Multimodal Models**(arXiv:2405.17430, `../matryoshka_mm/`) | 이 저장소 분석 | FastV를 "이미지당 한 길이만 내놓는" 학습 없는 방법으로 관련 연구에만 언급, **직접 비교 없음** |
| **When Sinks Help or Hurt**(arXiv:2604.03316, `../lvlm_attention_sinks/`) | 이 저장소 분석의 서술 | 시각 sink를 ViT에서 온 것(V-sink)과 LLM 안에서 생긴 것(L-sink)으로 나눔. FastV의 "앵커 토큰" 해석에 대응하는 후속이지만 가지치기가 아니라 층별 키 배율 개입이고, 그 분석은 sink 구조가 이득의 원인이라는 주장이 직접 검증되지 않았다고 판정 |
| SparseVLM(arXiv:2410.04417) | 초록 | 텍스트 안내 학습 없는 시각 토큰 희소화. 초록이 "대부분의 기존 방법은 학습한다"고 쓰고, 선택된 텍스트 토큰으로 self-attention을 이용해 시각 토큰 중요도를 매김 |
| PyramidDrop(arXiv:2410.17247) | 초록 일부 | 이전 방법이 "LVLM 얕은 층 전에 또는 안에서" 토큰을 줄여 정보를 잃는다고 비판하고 층에 따라 점진적으로 줄이는 방법. 초록은 모든 시각 토큰이 얕은 층에서는 필요하다는 관찰로 시작 |
| VisionZip(arXiv:2412.04467) | 초록 | 인코더가 내놓는 시각 토큰(CLIP, SigLIP)의 중복에 주목, 정보량 큰 토큰을 인코더 뒤에서 선택 |
| "Beyond Text-Visual Attention"(arXiv:2412.01818, VisPruner) | 초록 | "대부분의 기존 연구가 LLM 안의 텍스트-시각 어텐션으로 중요도를 매기는데, 이 점수가 가지치기 지표로 이상적이지 않다"고 분석, 시각 어텐션(인코더) 기반으로 대체 |
| DART(arXiv:2502.11494) | 초록 | "중요도 기준은 가지치기 지표로 이상적이지 않다"며 종종 무작위 가지치기보다 나쁘고 효율적 어텐션 연산자와 호환되지 않는다고 주장, 토큰 중복에 기반한 방법으로 대체 |

종합하면, **후속은 대체로 FastV의 "어텐션이 낮은 토큰 = 덜 중요한 토큰"이라는 기준을 비판하는 쪽**입니다. 단 위 항목 가운데 본문까지 읽은 것은 이 저장소의 두 분석(LearnPruner, Matryoshka MM)뿐입니다.

## 3. 이 저장소와 로봇 쪽 분석과의 관계

- 같은 축의 토큰 압축 분석: `../learnpruner/`(검증), `../matryoshka_mm/`(검증). FastV는 둘의 기준선입니다.
- 싱크·위치 편향: `../streamingllm/`, `../attention_sink_emerges/`, `../massive_activations/`, `../vit_registers/`, `../lvlm_attention_sinks/`.
- 이 묶음의 KV 축출(H2O, 진행 순서 174)은 "어텐션 점수로 토큰을 버리는" 같은 계열로, FastV는 prefill 중 시각 토큰을, H2O는 디코딩 중 KV를 버립니다. H2O 폴더가 만들어지면 연결합니다.
- 기반 모델: `../llava/`(LLaVA-1.5의 576토큰, 구조), `../qwen2_vl/`·`../qwen25_vl/`(동적 해상도, 토큰 수가 가변이라 FastV의 R 정의가 달라짐).

## 4. GitHub·자료 (2026-12-26 `gh api`)

| 자료 | 라이선스 | 별 | 마지막 push | 내용 |
|---|---|---|---|---|
| `pkunlp-icler/FastV`(저자 공식, 논문 초록이 가리킴, README가 arXiv:2403.06764로 연결) | **없음**(GitHub 메타데이터 license null, 루트에 LICENSE 파일 없음) | 604 | 2025-01-04 | 커밋 `d1659729b5bf1be225e99ee15783deeea80f63b1`. 저장소 130 MB(내장된 transformers 포크와 A-OKVQA 데이터 60 MB 때문). `repo/`에는 README, `demo.py`, `demo-hf.py`, 추론·시각화 스크립트, 수정된 `modeling_llama.py` 세 벌, `modeling_llama_fastv_kvcache.py`만 `gh api`로 받아 정적으로 읽음(실행 안 함). 포함된 transformers 포크는 Apache-2.0이나 FastV 부분의 라이선스는 표기가 없어 게시본에 코드를 넣지 않음 |
| 공식 README의 lmms-eval 표 | - | - | - | LLaVA-1.5-7B, K=3, R=50%(FLOPs 57%): GQA 62.0 → 60.4, SEED 60.5 → 59.9, MME-P 1510.8 → 1511.7, Nocaps 105.5 → 105.5. 논문 표에 없는 저자 측정 |
| 공식 README의 A100 지연 표 | - | - | - | 13B K=2, 바닐라 0.203s → R=25/50/75%에서 0.181/0.155/0.124s, 7B 바닐라 0.138s (`03` §2.4) |
| 온라인 데모 fastv.work | - | - | - | README가 안내(접속하지 않음) |
