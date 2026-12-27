# 01. 논문 분석: Jamba (arXiv:2403.19887)

분석 판은 arXiv v2(2024-07-03, 17쪽)입니다. v1은 2024-03-28입니다. 학회 판은 ICLR 2025 포스터로, 공식 목록에는 제목이 "Jamba: Hybrid Transformer-Mamba Language Models"(arXiv v2는 "Jamba: A Hybrid Transformer-Mamba Language Model")이고 저자가 61명입니다(arXiv v2는 22명). OpenReview(`openreview.net/forum?id=JFPaD7lpBD`)는 본문 PDF에 접근하지 못해 학회 판 본문과 arXiv v2의 차이는 확인하지 못했습니다. 이 분석의 쪽·표 번호는 모두 arXiv v2 기준입니다. 논문에는 번호 붙은 수식이 없고, 구조는 문장과 그림 1, 표로 정의됩니다.

## 1. 문제

- **Transformer의 두 약점**(§1): 긴 문맥에서 KV 캐시가 메모리를 지배하고, 요약 상태가 없어 토큰마다 전체 문맥을 읽으므로 느립니다.
- **RNN/SSM의 약점**(§1): 학습 병렬화(RNN), 장거리 관계(SSM이 Transformer에 뒤처짐).
- **목표**: 두 계열을 섞어 품질·처리량·메모리의 균형을 잡는 구조를 대형으로 처음 공개합니다("production-grade Attention-SSM hybrid", §1). 선행 하이브리드는 소규모(1.3B 이하, 또는 7B StripedHyena가 Mistral-7B에 뒤짐)라는 서술입니다.

## 2. 방법: Jamba 블록 (§2, 그림 1, §3.1)

- **구성 요소**: Transformer 층(attention + MLP), Mamba 층(Mamba + MLP), 일부 MLP를 MoE로 바꾼 변형. 층마다 "mixer(attention 또는 Mamba) 다음에 MLP 또는 MoE"입니다(그림 1b).
- **자유도 다섯 개**(§2): `l`(블록당 층 수), `a:m`(attention 대 Mamba 층 비), `e`(MoE를 몇 층마다), `n`(전문가 수), `K`(토큰당 활성 전문가).
- **출시 구성**(§3.1): 블록 4개, 블록당 `l = 8`, `a:m = 1:7`, `e = 2`, `n = 16`, `K = 2`. 총 32층 중 attention 4층, Mamba 28층, MoE 16층, 총 52B·활성 12B, 컨텍스트 256K, 80 GB GPU 하나(int8 가중치)입니다.
- **논문이 적은 세부**(§2): Mamba 층에 RMSNorm을 넣어 대형 학습을 안정시킵니다(§6.4). Mamba 앞에서 위치 정보가 생기므로 RoPE 같은 명시적 위치 정보를 쓰지 않습니다(§6.5). GQA, SwiGLU, MoE 부하 균형, 어휘 64K, 숫자 한 자리씩 토큰화, Llama·Mistral의 더미 공백 제거입니다.
- **논문이 적지 않은 세부**: attention head 수와 KV head 수, 은닉 크기, MLP 크기, Mamba의 상태 크기·확장 비·dt rank, 블록 안에서 attention의 위치, 부하 균형 손실 계수, 절제 모델(1.3B, 7B)의 폭과 깊이. 이 값은 공개 `config.json`(HF `ai21labs/Jamba-v0.1`)에서 읽어 `03`의 산술에 썼습니다(32 head·8 KV head·head 128, 은닉 4096, MLP 14336, Mamba 상태 16·확장 2·dt rank 256, attention은 층 4, 12, 20, 28, MoE는 홀수 층).

## 3. 실험과 주장 (표·그림 번호)

| 번호 | 내용 | 설정 | 논문의 결론 |
|---|---|---|---|
| 표 1 | 총·활성 파라미터, 256K KV 캐시(16비트) | Llama-2 6.7B 128GB, Mistral 32GB, Mixtral 32GB, Jamba 4GB | KV 캐시 8배 작음(§2) |
| 그림 2 | 80GB A100 하나에 들어가는 최대 문맥 | Llama-2 70B, Mixtral, Jamba | Jamba는 Mixtral의 2배, Llama-2 70B의 7배(§3.1) |
| 그림 3a | 처리량 대 배치 | A100 1장, int8, 문맥 8K, 출력 512 | Mixtral 대비 3배(§3.2) |
| 그림 3b | 처리량 대 문맥 | A100 4장, 양자화 없음, 배치 1 | 128K에서 Mixtral의 3배(§3.2) |
| 표 2 | 학술 벤치마크 13개 | Llama-2 13B·70B, Gemma, Mixtral 대 Jamba | "Mixtral과 Llama-2 70B에 견줄 만하다"(§5.1) |
| 그림 4 | 건초더미 속 바늘 | 2K–256K, 깊이 0–100% | "256K까지 훌륭하다"(§5.2.1) |
| 그림 5 | few-shot 분류 4종 | 최대 128K 문맥, Mixtral 비교 | Trec-Fine·Banking77은 우세, 나머지는 비슷(§5.2.2) |
| 표 3 | 장문 QA 5종(F1), 3-shot | L-Eval 기반 | 평균 0.44 대 0.43(§5.2.2) |
| 표 4, 그림 6 | 1.3B, 250B 토큰: Attention, Mamba, Jamba 1:3, 1:7 | HellaSwag, WinoGrande, NQ, OLLM, 로그확률(C4, Books, Code) | 하이브리드가 둘보다 낫고 1:3과 1:7은 차이 없음(§6.1) |
| 표 5, 그림 7 | 7B, 50B 토큰: Attention, Mamba, Jamba 1:7(MoE 없음) | 같음 | 하이브리드가 낫고 Mamba는 약간 뒤처짐(§6.1) |
| 표 6 | 1.3B, 250B 토큰: IMDB, QuAC, NarrativeQA | | Mamba는 형식을 못 지켜 크게 뒤처지고 하이브리드는 Attention과 같음(§6.2) |
| 그림 8 | 하이브리드 head 하나의 attention 지도 | IMDB 예 하나 | 유도 head 유사, 12개 발견(§6.2) |
| 표 7 | 7B, 50B 토큰: MoE 유무 | | MoE가 개선(§6.3) |
| 그림 9 | RMSNorm 유무 | 7B 기반 최대 모델 | 손실 급등 방지(§6.4) |
| 표 8 | 1.3B, 250B 토큰: 위치 정보 없음 대 RoPE | | 비슷하므로 필요 없음(§6.5) |

## 4. 한계 (논문 자신의 서술과 읽다가 보이는 빈칸)

- **논문 자신**(§1, §3.2, §5): 사전학습 기반 모델이며 정렬·조정이 없고 검열이 없습니다("should not be used in production"). 벤치마크는 실제 응용과 일부만 상관한다고 스스로 적습니다. 처리량은 "상대적으로만 읽으라"고 적었고 최적화를 거치지 않았다는 단서가 있습니다(§3.2 주석 3).
- **빈칸**(이 분석이 `03`·`04`에서 확인한 것):
  - 절제 표(표 4–8)에는 시드 반복, 신뢰구간, 모델 파라미터 수·폭·깊이가 없습니다.
  - 표 2의 기준선 값이 AI21이 다시 평가한 것인지 원 논문에서 옮긴 것인지, 각 칸의 shot 설정이 모델마다 같은지 적혀 있지 않습니다.
  - 그림 2, 3의 값은 막대와 선뿐이고 숫자 표가 없으며 그림 2의 양자화·정밀도가 적혀 있지 않습니다.
  - 그림 4(바늘)는 칸별 시행 수가 없고 단일 바늘 과제입니다.
  - 학습 데이터("web, books, code")와 토큰 수, 최종 모델의 학습 문맥 길이·곡선은 공개되지 않았고 훈련 코드는 사내 프레임워크(§4)로 공개되지 않았습니다.

## 5. 주장 위치 색인

| 주장 | 위치 |
|---|---|
| 총 52B, 활성 12B | §1, 표 1, §3.1 |
| KV 캐시가 같은 크기 Transformer의 1/8 | §2, 표 1 |
| 80GB GPU 하나에 최대 문맥 140K, int8 가중치 | §3.1, 그림 2, §7 |
| 256K 지원, 학습은 1M까지 성공 | §3.1, §5.2 |
| Mixtral 대비 처리량 3배 | §1, §3.2, 그림 3 |
| Mixtral과 Llama-2 70B에 견줌 | §5.1, 표 2 |
| 순수 Mamba는 문맥 내 학습(ICL)에서 약함 | §6.2, 표 6 |
| 1:3과 1:7이 거의 같고 1:7이 계산 효율적 | §6.1, 표 4 |
| MoE가 하이브리드에 이득 | §6.3, 표 7 |
| 위치 정보 불필요 | §6.5, 표 8 |
| Mamba 대형 학습에 RMSNorm 필요 | §6.4, 그림 9 |
