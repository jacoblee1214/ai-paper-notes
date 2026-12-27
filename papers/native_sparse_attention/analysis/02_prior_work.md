# 02. 계보, 가까운 대안, 자료 (Native Sparse Attention)

이 문서의 "읽은 범위"는 각 줄에 적었습니다. 이후 문헌은 대부분 **arXiv 초록이나 공식 README까지만** 읽었습니다(`04`에서 판정에 쓰는 범위도 같습니다). 웹 검색은 0회이고, arXiv API·abs 페이지(curl), ACL Anthology·ACL 2025 공식 페이지(curl), `gh api`로 확인했습니다.

## 1. 계보

- 고정 패턴 희소 attention: Longformer(지역 윈도 + 전역 토큰), BigBird 계열 → StreamingLLM(싱크 + 지역 윈도, `streamingllm/`), MoA, DuoAttention (논문 §7.1에서 분류).
- KV 축출: FastGen, H2O(`h2o_kv/`), SnapKV, BUZZ, SepLLM, HeadKV (§7.2). 추론 전용이고 주로 디코딩 쪽입니다.
- 질의 인식 선택: Quest(블록 min-max 점수), InfLLM(대표 키로 청크 점수), SeerAttention(학습한 블록 게이트), MInference(prefill 동적 희소), HashAttention, ClusterKV, MagicPIG, TokenSelect (§7.3).
- 효율 커널: FlashAttention(`flashattention/`의 블록 희소판 Alg. 5와 같은 계열), FlashAttention-2(NSA의 기준선과 압축·윈도 가지의 구현).
- KV 공유: MQA, GQA(`gqa/`). NSA의 설계 제약("그룹 안 head가 같은 KV 블록을 읽어야 한다")이 여기서 나옵니다(식 10).
- **NSA**(2025-02-16): 위 선택 방식을 학습 가능한 구조(압축 + 선택 + 윈도, gate 합산)로 묶고, GQA 그룹 중심 Triton 커널을 붙여 prefill·학습·디코딩에 모두 적용합니다.
- 이후: DeepSeek Sparse Attention(DSA, DeepSeek-V3.2-Exp의 README, 읽은 범위는 README 소개 문단), 학습 가능한 블록 희소 attention MoBA(2502.13189, NSA와 이틀 차이로 공개된 동시기 연구, 초록 수준) 등. DSA는 기술 보고서(`DeepSeek_V3_2.pdf`, 6쪽)까지 읽었고 NSA와 다른 구조입니다: 압축·윈도 가지 없이 "lightning indexer"(ReLU 점수의 헤드 합, 식 1)가 토큰 단위로 상위 k = 2048을 고르고, MLA의 MQA 모드 위에서 KV를 질의 헤드 사이에 공유하며(NSA를 "커널에서 KV 공유" 근거로만 인용), 인덱서는 주 attention 분포에 대한 KL 손실로 학습합니다(식 3, 4). 이미 학습된 Terminus 체크포인트에서 2.1B 토큰 인덱서 워밍업 후 943.7B 토큰 희소 이어 학습(§2.1)이라 처음부터 학습이 아닙니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | NSA의 변경 |
|---|---|---|
| 블록 단위 KV 선택 | Quest, InfLLM, SeerAttention | 점수를 별도 보조 모델·휴리스틱이 아니라 압축 attention의 softmax 점수로 얻음(식 8). 그림 7에서 보조 손실·휴리스틱과 비교 |
| 슬라이딩 윈도 + 앞쪽 토큰 | StreamingLLM, Longformer, MoA | 윈도를 별도 가지로 독립 K, V와 함께 둠(§3.3.3) |
| 압축 토큰 | 대표 키 요약(InfLLM), 풀링 계열 | 학습 MLP φ와 블록 안 위치 인코딩으로 압축, stride d < l로 겹침(식 7) |
| GQA 그룹 공유 선택 | GQA, Quest의 비호환 지적 | 그룹 안 head 점수를 합산해 같은 블록을 읽게 함(식 10) |
| 블록 연속 접근과 타일링 | FlashAttention의 블록 설계 | 질의를 시간 방향 블록이 아니라 GQA 그룹 단위로 묶어 SRAM에 올림(§3.4) |
| gate 합산 | MoE·gating 일반 | sigmoid gate로 세 가지 출력을 가중 합산(식 5) |
| 백본 | GQA + DeepSeekMoE(2401.06066), DeepSeek-V2 | 27B(활성 3B) 설정, 첫 층만 밀집 MLP(§4.1) |
| 길이 확장 | YaRN | 8k 사전학습 뒤 32k YaRN 계속 학습(§4.1) |

## 3. 가까운 대안과 이후 문헌 (초록·README 수준)

| 문헌 | 관계 | 읽은 범위 |
|---|---|---|
| MoBA (arXiv:2502.13189 v1, 2025-02-18, 본문 정독) | 블록 단위로 선택하는 학습 가능한 희소 attention(MoE식 게이트, 압축·윈도 가지 없음). NSA와 이틀 차이로 공개되어 NSA를 인용·비교하지 않음 | 본문 정독. 라이선스는 CC BY-NC-ND 4.0으로 표시. 8K 학습 5개 크기(568M–2.1B, 표 1)에서 81.25% 희소여도 Full과 검증 손실 차 1e-3 안(그림 3a), 32K에서 95.31% 희소는 꼬리 손실이 약간 높고 격차가 줄어듦(그림 3b). Llama-3.1-8B에서 1M까지 이어 학습한 모델이 Full과 16개 벤치마크에서 거의 같음(표 2), 단 **MoBA는 prefill에만 쓰고 생성은 Full로 전환**(§3.3). SFT에서는 마지막 몇 층을 Full로 바꾸는 층별 혼합이 필요(§3.2). 선택 블록 크기가 거칠수록 손실이 나쁨(그림 4) |
| DeepSeek-V3.2-Exp의 DeepSeek Sparse Attention (기술 보고서 본문) | NSA와 다른 구조의 후속(토큰 단위 인덱서 선택, 이어 학습). 커널은 FlashMLA·DeepGEMM에 공개 | 보고서 6쪽 정독. 14개 벤치마크에서 부모(V3.1-Terminus)와 크게 다르지 않다고 보고(표 1: GPQA 80.7→79.9, HMMT 86.1→83.6, Codeforces 2046→2121). 비용은 H800 서비스의 달러 곡선(그림 3, 수치 표 없음). "실제 환경 검증은 진행 중"(Future Validation)이라 한계를 스스로 적음 |
| Quest, InfLLM, H2O, MInference, SeerAttention | 표 2·그림 7의 비교 대상이거나 선택 방식의 원형 | NSA 논문 내 서술만 |
| CompactAttention (2605.16839, 이 저장소 reading_list 라인 906) | 청크 prefill용 블록 합집합 KV 선택. NSA의 "그룹 안 합집합" 문제와 같은 계열의 후속 | 목록의 초록 요약만 |

- 이후 문헌 본문(2026-12-27 정독): 독립 재학습 Hu 외(arXiv:2511.00819, 340M·1.3B, NSA 대 GQA 대 변형 ASA, 한 번 실행), InfLLM-V2(arXiv:2509.24663, NSA를 이어 학습으로 개조해 비교, 경쟁 방법의 논문), Zhang·Chen(arXiv:2611.21917, NSA·MoBA 등 선택기에서 소수 헤드가 다중 키 검색 손실을 담당). 상식 추론·LongBench 평균은 Hu 외에서 NSA가 GQA 이상(`04` C1, C2), 검색 일부는 낮고, NSA 구조는 짧은 모델에서 이어 학습하는 개조에서 약하다는 보고가 있습니다(`04` C9). 이 논문의 압축 MLP를 평균 풀링으로 바꿔도 되는지를 직접 시험한 문헌은 찾지 못했습니다(Hu 외는 압축 가지만 남기고 블록 8 대 16을 비교해 차이 거의 없음, 표 1).

## 4. 이 저장소의 다른 분석과의 관계

- `h2o_kv/`: 같은 문제의 학습 없는 해법(누적 점수 기반 축출). NSA 표 2의 기준선(H2O)이 이 논문의 H2O이고, 그쪽 결과(점수 정의와 예산)와 NSA 저자의 H2O 설정이 같은지는 확인하지 못했습니다.
- `streamingllm/`: 싱크 + 윈도의 원전. NSA 표 2의 예산 2560에 앞 128 + 지역 512가 포함된다는 서술(§4.3)이 이 방식의 계승입니다.
- `gqa/`: NSA가 GQA 4그룹 위에서만 동작하는 이유(그룹 공유 KV)의 바탕. `gqa/`의 KV 캐시 산술과 같은 방식으로 `03` §2가 세었습니다.
- `flashattention/`: 블록 희소 attention(Alg. 5)이 HBM 접근을 희소 비율 s배로 줄인다는 이론이 이 논문의 "접근량 상한" 논증의 기반입니다. 이 논문의 압축·윈도 가지는 FlashAttention-2 커널을 그대로 씁니다. `flashattention4/`(Blackwell)은 이 논문(A100)과 하드웨어가 달라 직접 비교하지 않았습니다.
- `pagedattention/`: 서빙 쪽 KV 관리. NSA는 KV를 줄이지 않으므로(`03` §2) 캐시 메모리 문제는 그대로이고, 접근량만 줄입니다.
- `gated_attention/`: 같은 gate 개념이 쓰이지만 위치와 목적이 다릅니다(그쪽은 SDPA 출력 뒤 head별 sigmoid, NSA는 세 가지 출력의 가중 합).
- 203(DeepSeek-V2 MLA, `deepseek_v2_mla/`, 같은 묶음, 아직 만들어지지 않음): KV 캐시 메모리를 압축하는 반대 방향(저랭크). MLA는 캐시 크기를, NSA는 접근량을 줄이므로 이론상 결합 가능하지만 논문은 결합을 다루지 않습니다.

## 5. 자료 표

| 자료 | 라이선스 | 규모·시점 | 비고 |
|---|---|---|---|
| 논문 arXiv:2502.11089 | **arXiv 비독점 배포 라이선스**(abs 페이지 확인, 2026-12-27) | v1 2025-02-16, v2 2025-02-27, 25쪽 | 그림은 이 판에서 쓰지 않음(README) |
| ACL Anthology `2025.acl-long.1126` | Anthology 사이트가 2016년 이후 자료에 CC BY 4.0 표시. PDF에 "©2025 Association for Computational Linguistics" | 20쪽, 23078–23097 | 그림은 이 판에서 잘라 출처와 CC BY 4.0을 적어 게시(README, 2026-12-27 저장소 규칙) |
| ACL 2025 공식 수상 페이지 | | Best Paper 4편 중 하나 | `2025.aclweb.org/program/awards/` |
| 공식 코드 | **없음** | `gh api repos/deepseek-ai/NSA` 404 | 논문 본문에 코드 주소 없음 |
| fla-org/native-sparse-attention (제3자, 공식 아님) | MIT | 별 1,036, 마지막 push 2026-02-05, 저장소 99 KB, 최종 커밋 `bd67af5`(2025-03-19) | Triton 커널과 PyTorch 참조 구현. `04`가 정적으로 읽음. `repo/fla_nsa/`(gitignore) |
| XunhaoLai/native-sparse-attention-triton (제3자) | Apache-2.0 | 별 287, 마지막 push 2025-05-23 | 읽지 않음 |
| lucidrains/native-sparse-attention-pytorch (제3자) | MIT | 별 815, 마지막 push 2025-08-15, 저장소 36 MB | 읽지 않음 |
| tilde-research/nsa-release (제3자) | 라이선스 표시 없음 | 별 136, 마지막 push 2025-06-24 | 읽지 않음 |
| deepseek-ai/DeepSeek-V3.2-Exp (DSA 공개) | MIT | 별 1,688, 마지막 push 2025-11-18 | README 소개 문단만 읽음 |

## 6. 이 저장소에 MoE·희소 attention 원전 폴더가 없음

- DeepSeekMoE(2401.06066), DeepSeek-V2(2405.04434, 같은 묶음의 203이 다룰 예정), Quest, InfLLM, SeerAttention, MInference, Longformer 폴더가 없습니다. NSA 분석은 이들을 비교 대상으로만 다루고 설정은 NSA 논문의 서술에만 의존합니다.
