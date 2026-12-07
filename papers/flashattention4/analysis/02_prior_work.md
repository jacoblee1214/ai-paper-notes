# 02. 계보와 이웃 연구 (FlashAttention-4, arXiv:2603.05451)

## 1. FA1 → FA2 → FA3 → FA4: 무엇이 바뀌었나

병목이 바뀔 때마다 한 세대씩 나왔다. 각 세대의 초록이 스스로 진단한 병목은 다음과 같다(초록은 arXiv API로 이번에 확인, 본문은 FA4만 읽음).

| 세대 | 진단한 병목 (초록) | 바꾼 것 | 보고한 성능 (초록) | FA4와의 관계 |
|---|---|---|---|---|
| FA1 (arXiv:2205.14135, `../flashattention/`) | HBM 읽기·쓰기 | 타일링 + online softmax + 역전파 재계산으로 N×N을 HBM에 안 씀 | 표준 대비 2-4× | FA4의 점화식 m, ℓ, O의 출발점(`03` §2.1) |
| FA2 (arXiv:2307.08691) | FA1이 이론 최대 FLOPs/s의 25-40%. 스레드 블록·워프 분할이 나빠 점유율이 낮고 SMEM 읽기·쓰기가 불필요하게 많음 | non-matmul FLOPs 감소, 한 헤드도 여러 스레드 블록으로 병렬화(Q 블록을 병렬 축으로), 블록 안 워프 분배 | FA1의 약 2×, 이론 최대의 50-73% | FA4가 "O 곱셈을 건너뛰는" 재스케일 완화(식 (6))는 FA2의 non-matmul 줄이기의 연장선(FA2 본문은 읽지 않았고 초록 수준) |
| FA3 (arXiv:2407.08608) | FA2가 H100에서 35% 활용 | TMA·텐서 코어 비동기(워프 특수화로 계산과 데이터 이동 겹침, matmul과 softmax를 번갈아), FP8(블록 양자화, incoherent processing) | H100 1.5-2.0×, FP16 최대 740 TFLOPs/s(75%), FP8 약 1.2 PFLOPs/s | FA4의 핑퐁 스케줄(§3.1.2)이 FA3의 것을 이어받음. 논문이 직접 "FA-3와 유사"라고 씀 |
| **FA4** (arXiv:2603.05451) | Blackwell에서 텐서 코어만 2배, MUFU·SMEM은 SM당 그대로 → MMA 외 자원이 병목 | ① MMA 완전 비동기 + TMEM 누산(레지스터 압박 해소, 128×128 타일) ② softmax 재스케일을 correction 워프그룹으로 분리 ③ 소프트웨어 지수(FMA) ④ 조건부 재스케일 ⑤ 2-CTA 역전파(SMEM 트래픽·dQ atomic 절반) ⑥ LPT/SPT 스케줄 ⑦ CuTe-DSL | B200 BF16 최대 1613 TFLOPs/s(71%) | |

핵심 변화 한 줄: FA1은 **메모리 이동**, FA2는 **병렬화와 non-matmul FLOPs**, FA3는 **비동기와 겹침**, FA4는 **비-MMA 유닛 자체의 처리량(지수 연산, SMEM 대역폭)** 을 줄이는 쪽이다. FA4에서 "알고리즘이 바뀐" 곳은 사실상 둘(다항식 지수, 조건부 재스케일)이고 나머지는 커널·스케줄 설계다.

## 2. 구성 요소별 출처 (논문 본문과 참고문헌 기준)

| 구성 요소 | 출처 | 논문이 한 일 |
|---|---|---|
| online softmax 점화식 | Milakov & Gimelshein 2018, FA1 (논문 §3.1.4는 FA1을 인용) | 재스케일 조건 완화(식 (6)) |
| 다항식 exp2, Cody-Waite 범위 축소 | Muller 외, *Handbook of Floating-Point Arithmetic* [16], Sollya [4] | 이를 attention softmax의 일부 원소에만 적용(10-25%) |
| 워프 특수화 | CudaDMA (Bauer 외 2011) [1] | FA3에서 이어 TMEM 위의 correction 워프그룹 추가 |
| LPT 스케줄 | Graham 1969 [9] | attention 작업 길이 불균형에 적용, SPT를 결정적 역전파에 적용 |
| 저정밀 attention 이웃 | SageAttention 1-3 [12-14] | 서론에서 소비자용 GPU 대상이라고 구분. FP4/INT8과 달리 FA4는 BF16 |
| CuTe-DSL | NVIDIA CUTLASS [21] | FA 전체를 파이썬 DSL로 구현 |

## 3. 이후 문헌 (이 폴더에서 확인한 것, arXiv API로 초록까지만 읽음)

| 후속 | 관계 | 판단에 쓴 곳 |
|---|---|---|
| **Approximating Softmax in Pretrained LLMs** (arXiv:2609.33586) | 같은 병목(B200에서 텐서 코어가 특수 함수 유닛보다 "두 자릿수 넘게" 빠름)을 지수 함수의 정밀도를 줄여 푼다. 모델 10개(0.5B-72B)에서 근사 softmax를 시험하고 FA4에 패치(Rowmax-H15)해 FP8 순전파 12.4-25.8%(8K), BF16 경로 퍼플렉시티 +0.09-0.49% | `04` C2, C5 |
| **Fast Polynomial Transcendentals for LLMs** (arXiv:2610.00049) | FA4가 보인 비대칭을 sigmoid·tanh·SiLU로 확장. 차수 3-4 BF16 다항식으로 GB200에서 전체 학습 스텝 처리량 +2.7%, +2.9%, +8.0% | `04` C5 |
| **VC-Attention** (arXiv:2609.15810) | 저비트 attention에서 지수가 병목이 되면 ExpCast(곱셈-덧셈 하나로 FP8/NVFP4 코드 근사)로 대체. BF16 FA4 대비 8비트 1.59×(B200) | 저비트로 갈수록 지수 병목이 더 커진다는 방증 |
| **AVO** (arXiv:2603.24517) | 에이전트 진화 탐색이 B200 MHA에서 cuDNN +3.5%, FA4 +10.5%까지 앞서는 커널을 7일 만에 찾았다고 보고(초록) | `04` C4 |
| **Demystifying the Impact of Physical Non-Idealities on Kernel Performance** (arXiv:2610.37466) | "FlashAttention 4의 Hopper 버전"에서 wave-aware clustering이 처리량 +5.3%. FA4가 Hopper에서도 돈다는 증거 | `04` D6 |
| **cuDNN 9.14+** (논문 부록) | 논문 저자가 cuDNN 팀과 기법 일부를 cuDNN에 넣었다고 직접 밝힘(cuDNN 릴리스 노트 [20]) | `04` C3 |

(위 arXiv 초록 외 본문은 읽지 않았다. FA4를 인용하는 논문은 arXiv API 한 번(초록 검색)으로만 찾았고 전수 조사가 아니다.)

## 4. 이 저장소의 다른 분석과의 관계

- [`../flashattention/`](../../flashattention/): 같은 구현 모드, 같은 점화식(Alg. 1)을 PyTorch로 짠 FA1 분석. 이 폴더의 `minimal_impl.py`는 그 점화식의 **log2 영역·낡은 최댓값 판**이다. 거기서 센 HBM 접근 수는 FA4에서 병목이 아니다(FA4는 SMEM·MUFU·MMA가 기준). FA1 `04` D1이 지적한 "논문 모형 ≠ 현재 커널"은 여기서도 반복된다(`04` D 절).
- [`../pagedattention/`](../../pagedattention/), [`../streamingllm/`](../../streamingllm/): 추론 시 KV 캐시 관리와 캐시 유지. FA4는 프리필·학습 attention 커널이라 디코딩(질의 1개)은 다루지 않는다. FA4 논문에 디코딩 벤치마크는 없다(가변 길이 LPT 정렬은 §3.3에 서술만).
- [`../speculative_decoding/`](../../speculative_decoding/): 디코딩 효율은 다른 축의 문제다. FA4와 직접 겹치지 않는다.

## 5. 자료 표

| 항목 | 값 (2026-12-07 확인) |
|---|---|
| arXiv | 2603.05451, v1 2026-03-05(유일한 판), cs.CL, 저자 6명(Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao). v1 제목과 MLSys 제목 동일 |
| **proceedings (분석한 판)** | Proceedings of Machine Learning and Systems 8, 쪽 912-926, 2026-05-18, 15쪽, 저자 5명(Timmy Liu 빠짐), `proceedings.mlsys.org/paper_files/paper/2026/hash/ae8b0b5838ba510daff1198474e7b984-Abstract-Conference.html`. arXiv v1에 없는 부록 B 소거 표(Tables 5-12) 포함. 쪽 표지 각주에 "Copyright 2025 by the author(s)" |
| 라이선스 (arXiv) | CC BY-NC-SA 4.0 (abs 페이지 링크 `creativecommons.org/licenses/by-nc-sa/4.0/`) |
| 학회 | MLSys 2026. 공식 JSON에 poster/3536(Poster Session 3, decision "Conditional Accept", OpenReview `mN5RtvuYl3`)과 oral/3759(Research Track Oral: Efficient Computation, 2026-05-22 09:00-09:15 PT)가 둘 다 있음 |
| 공식 코드 | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) `flash_attn/cute`, BSD-3-Clause, 별 25,388, 마지막 push 2026-12-07 |
| 본 폴더가 읽은 코드 | HEAD `002acd59d1157adabcbee674b6fb7a08fe0cb449`(2026-12-07). `flash_attn/cute`의 `softmax.py`, `utils.py`, `config.py`, `flash_fwd_sm100.py`, `flash_bwd_sm100.py`, `README.md`만 `gh api`로 받아 정적으로 읽음. 실행하지 않음 |
| 저자 소속 | Princeton, Meta, Colfax Research, NVIDIA, Georgia Tech, Together AI (논문 1쪽). MLSys JSON은 Zadouri를 UCLA로 표기 |
