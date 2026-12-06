# 02. 계보와 주변 연구

이웃 폴더 서술은 `../minitron/`, `../flextron/`, `../star_elastic/`, `../slm_agentic_future/`의 분석과 이 논문(v1) 본문을 읽고 정리했습니다. 선행 연구 중 arXiv abs 제목과 초록은 2026-12-06 arXiv API로 확인했습니다(OFA, HAT, FBNet, ProxylessNAS, ZipLM, SPRINT, Puzzle, Minitron, Nemotron Elastic). 그 외 세부는 이 논문의 관련 연구 절(7절) 서술에 따르고, 원문을 이 폴더에서 읽지 않은 것은 그렇게 표시했습니다. GitHub·HF 정보는 `gh api`와 HF 공개 API로 확인했고 가중치는 받지 않았습니다.

## 1. 위치

6축(학습·추론 효율)에서 **"배포 하드웨어의 지연·처리량·메모리 제약을 구조 탐색에 직접 넣는 압축"** 입니다. NVIDIA LFI 계열의 압축 갈래(`../minitron/` 고정 크기 가지치기 → `../flextron/` 중첩 탄력 → `../star_elastic/` 하이브리드 탄력 + 증류)에서, 탄력(여러 크기를 한 번에)이 아니라 **목표 하나에 맞춘 이질 구조 하나**를 얻는 방향으로 돌아온 갈래입니다. 이 논문의 라우터·Gumbel-Softmax·소프트 마스크·재배열은 Star Elastic과 같은 계열이고, 저자(Liang, Taghibakhshi, Muralidharan, Turuvekere Sreenivas, Aithal, Molchanov, Tajbakhsh)가 Star Elastic과 상당히 겹칩니다(`../star_elastic/` 저자 목록과 비교).

## 2. 계보

```
[하드웨어 인지 NAS]  FBNet (1812.03443, 지연이 FLOPs와 다르다, 미분 가능 NAS), ProxylessNAS (1812.00332),
                      Once-for-All (1908.09791, 학습과 탐색 분리), HAT (2005.14187, 지연 제약 + 진화 탐색, 이질 층)
[가지치기 + 증류]     Sheared-LLaMA, SliceGPT, LLM-Pruner, ShortGPT ... → Minitron (2407.14679)
[하드웨어 인지 LLM 가지치기] ZipLM (2302.04089, 손실-실행시간 교환), latency-saliency knapsack (Shen 2022),
                      SPRINT (2506.03510, 지연 + tunability), Puzzle (2411.19146, 블록 증류 + 혼합정수계획)
[NVIDIA 탄력]         Flextron (2406.10260) → Nemotron Elastic (2511.16664) → Star Elastic (2605.07182)
                                    ↓
   AutoCompress (2611.08290): 서빙 엔진 지연 LUT·메모리 규칙 + 전역/층별 이질 탐색 + 증류, 목표 하나
   (사례 연구는 Nemotron 3.5 Bolt 74B-A9B와 같은 구조, 2610.33039)
```

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | AutoCompress에서의 쓰임 |
|---|---|---|
| 활성 기반 중요도 정렬과 슈퍼넷 가중치 공유 | Minitron(Muralidharan 2024), 이 논문 2.2절이 직접 인용 | 슈퍼넷 초기화, 회복 학습은 정렬된 부모에서 잘라서 시작 |
| Gumbel-Softmax 구조 선택 | Jang 2017, Maddison 2017(이 논문 인용). 하드웨어 제약과 결합한 미분 가능 NAS는 FBNet(제목과 초록으로 확인, 층별 지연 표를 쓰는 세부는 원문 미확인) | 식 1, κ와 τ 스케줄 |
| 소프트 마스크, 라우터 구성, 부모 증류 | Star Elastic(`../star_elastic/`), 이 논문에서 직접 인용되지는 않음 | 같은 계통. 예산 원핫 입력과 중첩 다중 예산은 빠지고 목표 하나 |
| 자원 벌점 | Star Elastic의 예산 손실(파라미터 추정이 목표에서 5% 이상 벗어날 때 벌점)과 같은 모양의 이중 대역 | 식 2는 지연·메모리 비용 추정 사용, 하한 대역(δ 0.02) |
| 층별 지연 룩업 표 + 합 | FBNet류 LUT와 같은 발상. 이 논문은 Nsight Systems로 서빙 엔진 안에서 층 경계를 잘라 읽음 | 식 3, 그림 4 |
| 메모리 모델 | Puzzle·Puzzle 하이브리드 압축(Bercovich 2024, 2026)의 W + KV + 상태 구성요소를 "흔한 식"으로 두고 작업 공간·버퍼·ε를 더함 | 식 4, 그림 12 |
| 증류 회복 | Hinton 2015 로짓 KL, Minitron | 4.5절 |
| 균질 탐색 기준선 | Minitron의 가지치기·선별 절차 + 이 논문의 비용 모델 = Minitron++(새 이름) | 4.3절 |

## 4. 비교 표: Minitron, Flextron, Star Elastic, AutoCompress

앞의 세 열은 `../minitron/`, `../flextron/`, `../star_elastic/`의 분석 결과입니다.

| 축 | Minitron (2407.14679) | Flextron (2406.10260) | Star Elastic (2605.07182) | AutoCompress (2611.08290) |
|---|---|---|---|---|
| 목표 | 크기(파라미터)마다 따로 | 여러 지연 목표 | 여러 파라미터 예산 3개 | **배포 하나(하드웨어, 작업량, 지연·처리량·메모리)** |
| 구조 | 고정 크기, 균질, 폭과 깊이 | 중첩 탄력, 층마다 이질(옵션), 폭만 | 중첩 탄력, 균질, 임베딩·MoE FFN | 고정, **이질(층별 전문가 수·폭·FFN)**, 층 제거 가능(RTX 5070), 은닉·Mamba 헤드 전역 |
| 선택 방법 | 열거 후 선별(약 18–15개 후보) | 라우터 + 대리 모델 | 라우터(예산 원핫) + Gumbel-Softmax | **라우터 + Gumbel-Softmax, 목표 하나** |
| 제약 단위 | 파라미터 수 | 지연(LUT, 식 8) | 파라미터 예산 | **서빙 엔진에서 잰 지연 LUT, 처리량, 메모리 규칙(W+C+P+R+ε)** |
| 학습 신호 | 로짓 KL 증류 | LM 손실만 | 증류 + 자원 손실 | 증류 + 자원 손실(식 2) |
| 하드웨어 인지 | 없음 | A100 LUT(식 8) | 없음 | **RTX 5070, RTX 5080, H100, vLLM 0.27.1** |
| 토큰 비용(명시) | 94B(8B) | CT 89.9B | 160B | 탐색 2.85–4.18B + 복구 10–30B(표 3), 사례 120B |
| 비교 기준 | 원 모델과 이웃 모델 | Sheared 등 | 부모와 Qwen3-30B-A3B | **자기 변형 Minitron++ 하나** |
| 공개물 | HF 체크포인트, Model-Optimizer 재구현 | 논문 구현 없음 | 체크포인트와 슬라이싱 스크립트 | 없음(사례 연구 구조는 Bolt 체크포인트와 일치) |

**Star Elastic에서 바뀐 것(표 읽기):**
1. 여러 예산을 한 번에 얻는 중첩 탄력을 버리고 목표 하나(`../star_elastic/`의 "한 체크포인트로 세 모델" 이득이 없음).
2. 파라미터 예산을 서빙 엔진 측정 기반 지연·메모리 비용 모델로 바꿈.
3. 층마다 같은 값(균질)을 층마다 다른 값(이질)으로 넓혔고 일부 목표에서 층 제거를 허용(RTX 5070에서 MoE·Mamba 층 제거).
4. 평가를 추론 벤치마크 8개와 하드웨어 실측으로 함.

**Flextron과의 차이:** Flextron의 LUT(식 8)와 같은 발상(지연을 층별로 합산)이지만 Flextron은 중첩 탄력 하위 모델 선택, AutoCompress는 목표 하나에 맞춘 압축이고 비용 측정이 서빙 엔진(vLLM)과 하드웨어별입니다. 둘 다 이질 구조를 선택지로 갖지만 Flextron 후속 공개 코드는 이질 구조를 옵션으로만 둡니다(`../flextron/analysis/04_code_verification.md` D7).

## 5. 하드웨어 인지 NAS 계열과의 관계(짧게)

| 연구 | 하는 일(초록 기준) | AutoCompress와의 관계 |
|---|---|---|
| Once-for-All (1908.09791) | 학습과 탐색을 분리해 슈퍼넷에서 하위망을 꺼냄 | 탄력 쪽 조상. AutoCompress는 슈퍼넷을 탐색에만 쓰고 최종 학생은 부모에서 다시 자름 |
| HAT (2005.14187) | 이질 층 설계 공간의 SuperTransformer, 하드웨어 지연 제약 아래 진화 탐색 | 이질 트랜스포머 탐색의 직계 선례. 탐색 알고리즘이 진화(비미분)이고 이 논문은 미분 가능 |
| FBNet (1812.03443) | 지연이 FLOPs와 다르다는 동기, 미분 가능 NAS | 동기와 방법(Gumbel + 지연 표)이 가장 가까운 고전. 대상이 ConvNet이라 LLM의 MoE·Mamba와 서빙 엔진은 새 기여 |
| ProxylessNAS (1812.00332) | 대상 작업·하드웨어에서 직접 탐색 | 같은 방향의 선례(원문 미확인) |
| ZipLM (2302.04089), SPRINT (2506.03510) | 지연·손실 교환으로 구성요소를 반복 제거 | LLM 구조적 가지치기 + 추론 환경 인지. 층 단위 제거와 목표 속도 중심 |
| Puzzle (2411.19146) | 블록 증류와 혼합정수계획으로 이질 블록 선택 | **가장 가까운 비교 대상**. 이 논문은 Puzzle이 은닉 크기 가지치기를 못 하고 공개 하이브리드 구현이 Mamba 헤드·전문가 폭 가지치기를 지원하지 않아 직접 비교하지 않았다고 설명(7절). 따라서 이질 구조 탐색의 대안(MIP)과는 비교가 없음 |

이 저장소에는 위 NAS·가지치기 논문의 폴더가 없습니다(`ls`로 확인: puzzle, ofa, hat, fbnet, ziplm 없음). `../minitron/`, `../flextron/`, `../star_elastic/`만 있습니다.

## 6. GitHub·자료 표

| 자료 | 내용 | 라이선스 | 크기·상태 |
|---|---|---|---|
| arXiv:2611.08290 | 논문 v1(2026-11-05), 학회 표기 없음 | CC BY 4.0(abs), PDF에 "© 2026 NVIDIA. All rights reserved." | PDF 0.68 MB, 21쪽 |
| 공식 코드 | **없음.** GitHub 저장소 검색 `AutoCompress`와 `hardware-guided` 결과 무관, NVIDIA·NVlabs·NVIDIA-NeMo의 코드 검색 `autocompress` 0건, HF 검색 `autocompress`·`2611.08290` 무관(2026-12-06) | | |
| `NVIDIA/Model-Optimizer` | 공개 Minitron 가지치기(`modelopt/torch/prune/plugins/mcore_minitron.py`), Puzzle 이질 NAS(`examples/puzzletron`) | Apache-2.0 | 별 5,736, 마지막 push 2026-12-06, 읽은 커밋 `d63def42`(2026-12-05). 2개 파일만 `repo/`에 둠(gitignore) |
| `NVIDIA/Megatron-LM` `megatron/elastification/` | Flextron·Star Elastic 후속 틀. 예산 손실과 `get_memory_footprint`(파라미터 + KV + MoE 버퍼 + SSM 캐시), 이질 옵션 `--flex-hetero-*` | GitHub NOASSERTION, 파일 머리말 NVIDIA 저작권 | `../flextron/`에서 읽은 커밋 `7f4f86c2`, 이 폴더는 `flex_budget_utils.py`, `flextron_utils.py`, `flextron_elasticity_hooks.py`를 정적으로만 읽음(`repo/`) |
| HF `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` | 74B-A9B, `block_configs`에 층별 전문가 수·MoE 폭, 모델 카드가 "Star Elastic으로 압축"이라 적음, 라이선스 OpenMDW-1.1 | OpenMDW-1.1 | config.json과 README만 읽음, 가중치는 받지 않음 |
| HF `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | RTX 5080·H100 실험의 부모, config로 파라미터 계산(`03` §10) | 모델 카드 참조 | config만 읽음 |

## 7. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../minitron/` | 비교 대상 기준선의 원형. Minitron은 균질 가지치기와 증류이고 94B토큰으로 8B, 4B를 얻음. AutoCompress의 Minitron++는 그 절차에 비용 모델을 얹은 새 기준선이라 `../minitron/`의 수치(NeurIPS 2024)와 직접 비교되지 않음 |
| `../flextron/` | 같은 LFI 묶음의 이전 논문. 지연 LUT(식 8)와 이질 구조 선택지가 AutoCompress의 직접 조상. 같은 코드 저장소(`megatron/elastification`)의 `get_memory_footprint`가 이 논문 그림 12의 "흔한 식"과 같은 구성 |
| `../star_elastic/` | 방법의 직접 조상(라우터, Gumbel-Softmax, 소프트 마스크, 증류), 사례 연구가 같은 압축 결과로 보임(`03` §10) |
| `../slm_agentic_future/` | LFI 묶음의 입장 논문. "작은 모델이면 충분하다"의 압축 수단 중 하나. AutoCompress는 에이전트 평가가 없고 코딩 에이전트는 작업량(TraceLab 기반)을 정하는 데만 씀 |
| `../pagedattention/` | 이 논문의 서빙 엔진(vLLM)과 메모리 규칙의 "페이지 반올림", 캐시 할당 항목의 배경 |
| `../gqa/` | 사례 연구의 어텐션은 KV헤드 2(32 쿼리 헤드), KV 계산에 쓰임(`03` §10) |
| `../mamba2/`, `../mamba/` | 부모 모델의 Mamba-2 층. 상태 크기(SSM 상태와 합성곱 상태)가 메모리 규칙의 C에 들어감 |
| `../gptq/`, `../awq/` | 정밀도 압축은 직교. 이 논문은 정밀도(NVFP4, FP8)를 고정해 놓고 구조만 탐색 |
