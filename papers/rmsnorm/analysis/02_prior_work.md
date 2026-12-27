# 02. 계보와 관련 연구

## 1. 구성 요소별 출처 (참고문헌 번호는 논문 기준)

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| LayerNorm | Ba 외 2016 [3](arXiv:1607.06450) | 식 (2)–(3). 기준선이자 단순화 대상 |
| 재척도 불변성 표 | Ba 외 [3]의 불변성 비교 | 표 1(4.1절). [3]이 정리한 방식으로 RMSNorm·pRMSNorm 행을 더함 |
| 배치 정규화, 가중치 정규화 | Ioffe & Szegedy [12], Salimans & Kingma [22] | 표 1의 비교 행, 6.4절 CIFAR 비교, 부록 A.1(WeightNorm은 MT에서 느리게 수렴) |
| 노름 기반 정규화의 단순화 | Hoffer 외 [10], Wu 외 [33]의 l1 BatchNorm | 2절: 분산 대신 l1 노름. 평균 통계는 그대로 둠(이 논문은 평균을 뺌) |
| 그룹 정규화 | Wu & He [34] | 5절 pRMSNorm의 "일부 뉴런으로 통계 추정"의 영감 |
| 정규화의 효과 설명 | Santurkar 외 [23](손실 지형의 평활화), Bjorck 외 [5] | 4.2절 기울기 분석의 동기 |
| 정규화 없는 학습 | Zhang 외 [36](Fixup) | 2절에서 "초기화 의존이라 drop-in이 아님"으로 선을 그음 |
| 모델·학습 틀 | RNNSearch(Bahdanau 외 [4]), Nematus [25], Transformer [31], Adam [13] | 6.1절의 기준 모델. 사후 정규화 구조의 Transformer base로 읽힘 |

## 2. 이 논문이 바꾼 것

- LayerNorm에서 **평균 빼기를 없애고** RMS(제곱평균제곱근)로만 나누는 정규화를 제안했습니다(식 (4)). 그리고 평균이 0이면 LayerNorm과 같음을 밝혔습니다.
- "LayerNorm의 효과가 재중심이 아니라 재척도에서 온다"는 가설과 입력·가중치 재척도 불변성, 기울기 성질(식 (8)–(10))을 정리했습니다. 우리 검산(`03` §1, §3)은 이 대수가 맞음을 확인했고 오일러 직교성과 1/δ² 유효 학습률을 더했습니다.
- 속도 주장은 **한 방법(RMSNorm)과 다른 방법(pRMSNorm)의 구현별 시간**이라 일반 법칙이 아닙니다(`03` §6).
- 이 논문은 "정규화 층을 정의하는 가장 작은 부분 집합이 무엇인가"를 열었습니다. 이후 평균·분산의 선택과 정규화 자체의 필요를 묻는 연구가 이어졌습니다(`04`).

## 3. 이후 계보 (arXiv API로 제목·날짜·초록 확인, 2026-12-27; 본문은 읽지 않음)

| arXiv | 논문 | 이 논문과의 관계 |
|---|---|---|
| 1910.10683 | T5 (Raffel 외, 2019-10-23) | RMSNorm 제출(2019-10-16) 일주일 뒤에 나온 논문. HF transformers의 `LlamaRMSNorm` docstring은 "T5LayerNorm과 같다"고 명시(정적 읽기). 본문 확인(2026-12-27): §2.1이 "재척도만, 덧셈 편향 없음"의 단순화된 층 정규화를 서술하고 그 영향의 절제는 future work로 남김. RMSNorm 인용은 없음 |
| 1911.07013 | Understanding and Improving Layer Normalization (Xu 외) | LayerNorm의 효과가 순전파 정규화보다 **평균·분산의 도함수**(기울기의 재중심·재척도)에서 온다고 보고하고 bias·gain 없는 LayerNorm-simple이 4개 데이터에서 LayerNorm보다 낫다고 보고(초록). 4.2절의 기울기 논의와 직접 연결. 본문 확인(2026-12-27): 표 3에서 평균 도함수를 끊는 쪽은 손실이 작고 분산 도함수를 끊으면 12층 En-De가 발산 |
| 2102.11972 | Do Transformer Modifications Transfer Across Implementations and Applications? (Narang 외) | Transformer 수정을 한 환경에서 비교해 대부분이 의미 있게 개선하지 않는다고 보고(초록). RMSNorm 항목은 초록에 없음. 본문 확인(2026-12-27): 표 1·2에서 RMS Norm이 사전학습 손실과 속도에서 앞서고 하류 지표는 한 설정에서 혼재 |
| 2302.13971 | LLaMA (Touvron 외) | 이 저장소 분석에서 Llama-2 구조(RMSNorm, SwiGLU, RoPE)로 확인된 계열의 출발점(`../chameleon/` 01). 초록에는 정규화 언급이 없음 |
| 2305.02582 | On the Expressivity Role of LayerNorm in Transformers' Attention (Brody 외) | LayerNorm을 "1 벡터에 직교하는 부분공간으로의 사영 + √d 노름으로의 재척도"로 분해하고, 사영이 attention이 모든 키를 같게 보는 질의를 만들게 하고 재척도가 키가 "선택 불가"가 되는 것을 막는다고 보고(초록). 재중심의 역할을 직접 다룸. 본문 확인(2026-12-27): 사영의 효과는 "majority" 합성 과제와 d = 8 소형 모델에서 보였고 저자가 큰 모델에서는 덜 뚜렷하다고 밝힘 |
| 2410.10989 | Liger Kernel (Hsu 외) | 커널 융합으로 HF 구현 대비 평균 20% 처리량 증가·60% 메모리 감소를 보고(초록). 정규화 커널이 융합 대상에 들어가는 이유를 보여 주는 배경이나 RMSNorm만의 수치는 초록에 없음 |
| 2503.10622 | Transformers without Normalization (Zhu 외, DyT) | tanh(αx) 원소별 연산이 Transformer의 정규화 층을 같거나 낫게 대체한다고 보고(초록). "정규화가 필수"라는 전제 자체를 반박 |

## 4. 이 저장소의 다른 분석과의 관계

- `../pre_ln/`: 정규화 **위치**(사전·사후) 분석. 02 §3 표에서 RMSNorm을 "초록만"으로 연결했고 05 A1이 RMSNorm 층 함수를 추가하자고 제안합니다. 우리 `03` §3의 야코비안 식(RMSNorm의 J·a = 0, 1 방향 비소거)과 pre_ln `03`의 LN 야코비안(‖J_LN‖ = √d/‖x − mean(x)‖)은 같은 구조의 두 사례입니다. RMSNorm의 J = (1/RMS)(I − aaᵀ/‖a‖²)는 사영의 상수배라 스펙트럼 노름이 정확히 1/RMS = √n/‖a‖이고(pre_ln `04` C8도 "RMSNorm에서는 √d/‖x‖가 정확"이라 씀), LN은 여기에 1 방향 사영이 더해져 중심화 노름이 분모에 옵니다.
- `../massive_activations/`, `../spike_sparse_sink/`: 두 분석이 RMSNorm의 분모가 거대 활성 몇 개로 정해지면 나머지가 0으로 눌린다고 설명합니다(각각 부록 B.2, 정리 B.3). 우리 `03` §8이 같은 대수를 토이로 확인했습니다(spike 1000에서 나머지 노름 0.87%).
- `../deepseek_v2_mla/`: 논문이 말하는 "잠재 벡터 뒤 RMSNorm"이 식에는 없고 공식 코드에만 있습니다(I3). RMSNorm이 이미 "표준 부품"이라 식에서 빠지기도 하는 사례입니다.
- `../mixture_of_transformers/`: 논문 식은 LayerNorm인데 공식 코드는 `SimpleRMSNorm`입니다(D4). 같은 방식으로 `../qwen25_vl/`(ViT에도 RMSNorm), `../nemotron_h/`(블록마다 사전 RMSNorm), `../mamba/`(Transformer++ 기준선), `../chameleon/`(Llama-2 구조), `../sd3_rectified_flow/`(Q·K에 RMSNorm)가 RMSNorm을 씁니다. 반대 사례로 `../olmo/`의 OLMo-7B는 RMSNorm 대신 **비모수 LayerNorm**(이득·편향 없음)을 택합니다(olmo 02).
- `../adam/`: 4.2절의 "암묵적 학습률 조정"은 SGD 가정이고 논문 실험은 모두 Adam입니다. Adam은 기울기 크기에 불변이라 이 효과가 전달되지 않을 수 있습니다(`03` §3, `04` C3).

## 5. 자료 표 (2026-12-27 확인)

| 자료 | 내용 | 라이선스 | 비고 |
|---|---|---|---|
| `bzhangGo/rmsnorm` | 공식 코드: Theano `layers.py`(RNN 층), TensorFlow·PyTorch 단일 함수 | BSD-3-Clause | 별 291, 마지막 push 2023-03-28, 얕은 clone HEAD `2e726f1a3f106bb719056422f4f9b6aca03d3ce6`, `repo/`(336 KB, 커밋하지 않음). 정적으로만 읽음, 실행하지 않음 |
| 논문 PDF | arXiv v1(유일한 판), 약 0.5 MB | arXiv 비독점 배포 라이선스 | 커밋 |
| NeurIPS 2019 proceedings | `papers.nips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html` | | 제목·학회 확인 |
