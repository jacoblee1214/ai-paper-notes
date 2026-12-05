# 02. 계보와 이웃 연구 (Attention Is All You Need, arXiv:1706.03762)

## 1. 구성 요소별 출처 (논문 참고문헌 번호는 v7 기준)

| 구성 요소 | 출처 | 논문이 한 일 |
|---|---|---|
| 인코더-디코더 구조, 자기회귀 디코딩 | Sutskever et al. 2014 [35], Cho et al. 2014 [5], Bahdanau et al. 2014 [2] (arXiv:1409.0473) | 구조는 그대로 두고 재귀·합성곱을 attention과 FFN 쌓기로 교체(§3, "most competitive models have an encoder-decoder structure") |
| attention(질의-키-값 가중합) | Bahdanau et al. [2](덧셈형), Luong et al. [24](내적형) | 내적형에 1/√d_k를 붙인 scaled dot-product(식 1). 크기 비교는 Britz et al. [3](arXiv:1703.03906)을 근거로 인용 |
| self-attention | Cheng et al. [4], Parikh et al. [27](decomposable attention), Lin et al. [22], Paulus et al. [28] (§2) | 재귀 없이 self-attention만으로 변환(transduction) 모델을 만든 "첫 사례"라고 주장(§2) |
| 다중 머리 | 직접 선행 인용 없음(저자 기여 각주: Noam이 scaled dot-product, multi-head, parameter-free position을 제안) | h개 투영 후 연결, Wᴼ |
| 잔차 연결, LayerNorm | He et al. [11](잔차), Ba et al. [1](arXiv:1607.06450) | Post-LN 배치 LayerNorm(x + Sublayer(x)) |
| 위치 인코딩 | 학습형 위치 임베딩(Gehring et al. [9], ConvS2S)과 비교 | 사인·코사인 고정 함수. 학습형과 비슷한 품질(Table 3 (E)) |
| 임베딩과 softmax 앞 변환의 가중치 공유 | Press & Wolf 2016 [30](arXiv:1608.05859) | 공유하고 임베딩에 √d_model을 곱함(§3.4) |
| 합성곱 대안 | ConvS2S [9](arXiv:1705.03122), ByteNet [18](arXiv:1610.10099), Extended Neural GPU [16] | Table 1·§4에서 경로 길이와 순차 연산으로 비교 |
| 학습 요소 | Adam [20], 학습률 일정(식 3), dropout [33], label smoothing Szegedy et al. [36](arXiv:1512.00567), BPE [31], word-piece [38] | 대부분 기존 기법. 식 (3)의 워밍업·역제곱근 일정이 이 논문의 설정 |
| 메모리 네트워크 | Sukhbaatar et al. [34] | v5부터 §2에 한 문단으로 언급 |

## 2. 가까운 대안 (논문 시점)

- **ConvS2S**(Gehring et al.): 완전 합성곱. 앙상블 BLEU 26.36(EN-DE), 41.29(EN-FR)가 Table 2의 비교 대상.
- **GNMT + RL**(Wu et al.): 깊은 LSTM + attention. Table 2에서 EN-DE 24.6, EN-FR 39.92.
- **MoE**(Shazeer et al. 2017): 조건부 계산. EN-FR 40.56이 v7 기준 단일 모델 최고(Table 2).
- **ByteNet, Neural GPU**: 완전 병렬 합성곱 계열.
- 경로 길이와 병렬성의 trade-off를 논문은 Table 1로 정리했다(우리 확인: `03` §5).

## 3. 이후 계보 (arXiv API로 번호와 제목을 확인한 것)

초록까지만 읽었다(이 폴더에서 본문은 읽지 않았다). 이 저장소에 분석이 있는 것은 링크한다.

| 갈래 | 후속 | 바뀐 것 | 이 저장소 |
|---|---|---|---|
| 층 배치·안정성 | Xiong et al. (2002.04745), Liu et al. "Understanding the Difficulty of Training Transformers" (2004.08249), DeepNet (2203.00555), RAdam (1908.03265) | Post-LN → Pre-LN, 워밍업의 이유 분석, 1000층 | [`pre_ln/`](../../pre_ln/) |
| 위치 인코딩 | Shaw et al. 상대 위치 (1803.02155), Transformer-XL (1901.02860), RoPE (2104.09864), ALiBi (2108.12409), NoPE 연구 (2203.16634, 2305.19466) | 더하는 절대 위치 → 상대 편향·회전·위치 없음 | [`roformer/`](../../roformer/) |
| attention 스케일링 | μP (2203.03466), QK-norm (2010.04245), entropy collapse (2303.06296) | 1/√d_k 대신 1/d, 질의·키 정규화, 포화 진단 | [`mup/`](../../mup/) |
| 머리 | Michel et al. (1905.10650), Voita et al. (1905.09418), Clark et al. (1906.04341), MQA (1911.02150), GQA (2305.13245) | 머리 가지치기, 역할 분석, 키·값 공유 | [`gqa/`](../../gqa/), [`induction_heads/`](../../induction_heads/) |
| 효율·긴 문맥 | Longformer (2004.05150), Reformer (2001.04451), Transformers are RNNs (2006.16236), 효율 서베이 (2009.06732), FlashAttention (2205.14135), Lost in the Middle (2307.03172) | n² 비용 완화, 정확한 attention의 IO 최적화, 긴 문맥 활용 한계 | [`flashattention/`](../../flashattention/) |
| 구조 일반화 | BERT (1810.04805, 인코더만), GPT-3 (2005.14165, 디코더만), ViT (2010.11929, 이미지 패치) | 인코더·디코더를 따로 쓰고 모달리티를 넓힘 | [`bert/`](../../bert/), [`gpt3/`](../../gpt3/), [`vit/`](../../vit/) |
| 스케일링 | Kaplan et al. (2001.08361) | 비임베딩 파라미터 수로 규모를 정의 | [`kaplan_scaling/`](../../kaplan_scaling/) |
| 표현력 이론 | Parallelism Tradeoff (2207.00729), 순위 붕괴 (2103.03404) | 상수 깊이 transformer의 계산 한계, attention만의 층 쌓기는 순위 1로 수렴 | |
| 해석 | Attention is not Explanation (1902.10186), Attention is not not Explanation (1908.04626) | attention 가중치가 설명인가 | [`attention_sink_emerges/`](../../attention_sink_emerges/) |

## 4. 이 저장소의 다른 분석과의 관계

- 이 논문은 이 저장소 모든 구조 분석의 **기준 노드**다(`reading_list.md` 축 1). 아래 분석은 이 논문의 식·구성을 전제로 한다.
- [`../../pre_ln/`](../../pre_ln/): 본 논문의 Post-LN(`03` §3.1)을 대상으로 정리 1(마지막 층 기울기)을 L = 2–48에서 검산했다. 우리는 Post-LN 출력이 토큰마다 평균 0, 분산 1임만 확인했다.
- [`../../roformer/`](../../roformer/): 본 논문의 사인 PE를 "더하는 방식"으로 정리하고(`roformer/analysis/02` §1), 같은 주파수 사다리 10000^{−2i/d}를 곱하는 방식으로 바꿨다. 한 바퀴를 못 도는 저주파 쌍의 계산(`roformer/analysis/03` §6)은 본 논문의 `03` §4.1과 같은 구조다.
- [`../../mup/`](../../mup/): SP의 attention 스케일 1/√d_k와 μP의 1/d를 비교(`mup/analysis/03` §7). 본 논문 각주 4의 가정(독립, 단위 분산)이 학습 뒤 상관된 q, k에서 깨진다는 점이 둘의 차이의 핵심이다.
- [`../../flashattention/`](../../flashattention/): 식 (1)을 정확히 같게 계산하면서 N×N 행렬을 HBM에 쓰지 않는 알고리즘. 본 논문의 n²d 복잡도(`03` §5)가 FLOPs 관점이고 FlashAttention은 접근 수 관점이다.
- [`../../gqa/`](../../gqa/): 다중 머리(`03` §2)의 키·값 머리를 그룹으로 줄여 KV 캐시를 H/G배로 줄인다.
- [`../../induction_heads/`](../../induction_heads/): 다중 머리 중 일부가 특정 역할(prefix matching, copying)을 맡는다는 기계적 증거(`04` C6).
- [`../../bert/`](../../bert/), [`../../gpt3/`](../../gpt3/), [`../../vit/`](../../vit/): 본 구조를 인코더만, 디코더만, 이미지 패치로 쓴 분석. BERT는 임베딩을 MLM 헤드와 공유(`bert/README`)해 §3.4의 공유를 이어받았다.
- [`../../kaplan_scaling/`](../../kaplan_scaling/): 파라미터 수를 임베딩을 뺀 값으로 세는 관례. 본 논문의 65M, 213M은 임베딩을 포함한 값이다(`03` §6).

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 메모 |
|---|---|---|---|
| 논문 | arxiv.org/abs/1706.03762 (v7) | arXiv 비독점 배포 라이선스(CC가 아님) + Google 표·그림 재사용 허가 문구(v6부터) | NeurIPS 2017: papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html |
| 공식 코드 | github.com/tensorflow/tensor2tensor (논문 결론이 가리킴) | 이 폴더에서 읽거나 clone하지 않았다 | 논문이 정하지 않은 초기화 등을 우리 선택으로 둔 이유 |
