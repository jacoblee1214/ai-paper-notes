# 02. 계보와 관련 분석 (RoFormer, arXiv:2104.09864)

## 1. 구성 요소별 출처

| 요소 | 출처 (논문이 인용한 것) | RoFormer가 바꾼 것 |
|---|---|---|
| 사인 위치 인코딩 p_{i,2t} = sin(i/10000^{2t/d}) (식 4) | Vaswani et al. 2017 | 같은 주파수 사다리를 쓰되 **더하지 않고 곱한다**(§2.2 끝). 각도 열 10000^{−2i/d}는 그대로 |
| 학습형 절대 위치 | BERT, GPT-2 등 (식 3) | 학습 파라미터가 없다. 최대 길이 L이 구조에 박혀 있지 않다 |
| 상대 위치 편향 | Shaw 2018 (식 5), Transformer-XL (식 6–7), T5 (식 8), DeBERTa (식 10) | 상대 위치를 가법 항이나 학습 편향으로 넣지 않고, 회전 곱의 결과로 얻는다 |
| 복소 공간 위치 | Wang et al. 2020 (§1) | 같은 방향. RoFormer는 d/2개 2D 부분공간으로 쪼개 쓴다 |
| 선형 attention | Katharopoulos 2020 (식 18), Performer (§4.4) | 분자에만 회전을 곱해 위치를 넣는다(식 19) |
| 블록 쌍 회전의 원형 | 논문 안에 별도 출처 없음. 저자의 블로그(kexue.fm/archives/8265)가 코드 주석에 인용됨 | — |

## 2. 이후 계보 (이 폴더가 확인한 것 표시)

| 논문 | arXiv | 무엇을 했나 (읽은 범위) | 이 폴더 확인 |
|---|---|---|---|
| ALiBi | 2108.12409 | 위치 임베딩을 바꾸는 것만으로 길이 외삽이 가능하다고 보이고, 거리에 비례하는 편향을 제안(초록) | 초록만 |
| xPos / LeX | 2212.10554 | 길이 외삽을 위해 "attention resolution"을 정의하고 이를 키우는 상대 위치 인코딩과 블록 인과 attention 제안(초록) | 초록만. 지수 인자가 RoPE와 어떤 관계인지는 `03` §1.2의 수치 확인만 |
| Position Interpolation (PI) | 2306.15595 | RoPE 기반 LLaMA 컨텍스트를 최대 32768까지 1000 스텝 안쪽 미세조정으로 확장. 위치 인덱스를 선형으로 줄임. 보간 상한이 외삽보다 약 600배 작다는 이론 | 초록, 본문 일부(상한 600배 문장) |
| NTK-aware, NTK-by-parts, YaRN | 2309.00071 (YaRN) | base 변경과 파장별 보간(식 8, 10–13, 19, 22), 온도 √(1/t) = 0.1 ln s + 1 (식 15) | 본문의 식 부분 |
| Impact of PE on Length Generalization | 2305.19466 | 디코더에서 ALiBi, Rotary, APE는 하류 추론·수학 과제의 길이 일반화에 적합하지 않고 NoPE가 더 낫다(초록) | 초록만 |
| Scaling Laws of RoPE-based Extrapolation | 2310.05209 | base를 바꿔 미세조정하면 외삽이 좋아진다. 외삽 문제의 원인을 "critical dimension"으로 설명(초록) | 초록만 |
| Base of RoPE Bounds Context Length | 2405.14591 | RoPE base가 컨텍스트 길이의 하한을 정한다는 장거리 감쇠 성질을 유도(초록) | 초록만 |
| Round and Round We Go! | 2410.06205 | RoPE가 유용한 이유가 거리 감쇠라는 통념은 핵심 이유가 아닐 것이다. Gemma 7B에서 높은 주파수로 위치형 attention 패턴을 만들고 낮은 주파수는 의미 정보에 쓴다(초록) | 초록만 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [`qwen2_vl/`](../../qwen2_vl/) | M-RoPE: 쌍 j가 어느 축(시간·높이·너비)의 위치를 쓸지만 바꾸고 회전은 같다. 세 성분이 같으면 1D RoPE와 비트 단위로 같다는 것을 그쪽에서 확인. 이 폴더의 `rope_interleaved`는 그 특수 경우 |
| [`streamingllm/`](../../streamingllm/) | RoPE의 상대성 성질(`03` §1)을 롤링 캐시에서 쓴다. 캐시 안 순번으로 회전할지 원래 위치로 할지가 사전학습 길이를 넘는 구간에서 결정적이라는 결과 |
| [`attention_sink_emerges/`](../../attention_sink_emerges/), [`spike_sparse_sink/`](../../spike_sparse_sink/) | sink의 정의(작은 value norm, 큰 은닉 norm, 데이터가 정하는 위치)는 이 폴더의 `03` §3에서 보인 "RoPE는 위치 의존 점수 커널을 만들 수 있다"와 다른 층위입니다. sink 쪽 분석은 RoPE가 키를 위치별로 회전시킨다는 점을 지적(`spike_sparse_sink` `03`) |
| [`flashattention/`](../../flashattention/) | RoPE는 q, k에 원소별로 적용되므로 FlashAttention의 타일링과 충돌하지 않는다. 비용은 `03` §2 |


## 4. 자료 표 (확인 2026-12-03)

| 자료 | 링크 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| ZhuiyiTechnology/roformer | https://github.com/ZhuiyiTechnology/roformer | Apache-2.0 | 1,168 | 2022-03-21 | README 의사코드, bert4keras 학습 스크립트. 모델 구현 없음 |
| Hugging Face transformers RoFormer | https://github.com/huggingface/transformers | Apache-2.0 | — | main의 해당 파일 최근 커밋 2026-11-16 (`59cbf79`) | PyTorch 구현. `rotary_value` 옵션 있음 |
| 논문 (arXiv v5) | https://arxiv.org/abs/2104.09864 | CC BY-NC-ND 4.0 | — | 2023-11-08 | |
| 저널 판 | https://doi.org/10.1016/j.neucom.2023.127063 | Elsevier TDM 사용자 라이선스 | — | 2024-02 | Neurocomputing 568, 127063 |
