# 02. 계보와 관련 분석: BERT (arXiv:1810.04805)

## 1. 구성 요소별 출처 (논문이 직접 밝힌 것)

| 요소 | 출처 | 위치 | 비고 |
|---|---|---|---|
| Transformer 인코더 | Vaswani 외 2017 | §3, 각주 1 | tensor2tensor 구현과 "거의 동일". Post-LN 배치는 논문에 적히지 않고 코드로 확인(`04` D3) |
| 미세조정 접근 | Dai & Le 2015, Howard & Ruder 2018 (ULMFiT), Radford 외 2018 (GPT) | §1, §2.2 | BERT의 직접 비교 대상은 GPT, 구조가 attention 마스크만 다르다고 서술(§3) |
| 마스크 목적 | Taylor 1953 (cloze), Fedus 외 2018 (MaskGAN의 cloze) | §1, §2.1 | "denoising autoencoder와 달리 마스크된 단어만 예측"(§3.1) |
| 양방향 문맥 | ELMo (Peters 외 2018a): 독립 학습한 좌우 LSTM의 연결 | §2.1, 그림 3 | BERT는 "모든 층에서 좌우를 함께 조건화"하는 점이 다르다고 주장 |
| 문장 관계 목적 | Jernite 외 2017, Logeswaran & Lee 2018 | §3.1 NSP | 선행은 문장 임베딩만 전이, BERT는 전 파라미터 전이 |
| GELU | Hendrycks & Gimpel 2016 | 부록 A.2 | 근사식 세부는 코드(`04` D4) |
| WordPiece | Wu 외 2016 (GNMT) | §3 | 어휘 30,000 (공개 모델 30,522) |
| 전이 학습 일반 | 지도 데이터 전이(Conneau 2017 NLI, McCann 2017 번역), ImageNet 미세조정 | §2.3 | |
| 벤치마크 | GLUE (Wang 외 2018a, arXiv:1804.07461), SQuAD 1.1/2.0, SWAG, CoNLL-2003 | §4 | GLUE 평가 세트 크기는 GLUE 논문과 `nyu-mll/glue` 메타데이터에서 확인(`03` §2) |

새 기여로 볼 수 있는 부분(논문의 주장): (1) 양방향 사전학습을 MLM으로 가능하게 한 것, (2) 단일 구조로 문장·토큰 수준 11개 과제를 최소한의 출력층 추가로 푼 것, (3) 모델 크기를 340M까지 키워 작은 과제에서도 이득을 보인 것(§5.2). 이 중 (1)의 "양방향이 필수"는 이후 문헌에서 ELECTRA(MLM 없이도), 디코더 단독 모델(GPT 계열의 규모 확대)이 다른 길을 보였다는 점에서 한정해서 읽어야 합니다(`04` C7).

## 2. 이후 계보: 이후 논문이 BERT의 무엇을 바꿨나

(초록 수준은 "초록"이라 표시. 본문까지 읽은 곳은 해당 절을 적음. 모든 학회 표기는 이 표에서는 확인하지 않음.)

| 논문 | 바꾼 것 | 근거 수준 |
|---|---|---|
| RoBERTa (Liu 외, arXiv:1907.11692) | 정적 마스크 대신 **동적 마스킹**, **NSP 제거**와 문서 안 문장 채우기(FULL-SENTENCES), 큰 배치, 더 많은 데이터, 더 긴 학습. "BERT는 심하게 덜 학습됐다" | 초록 + §4.1(정적 대 동적 마스킹), §4.2(NSP) 본문 |
| SpanBERT (arXiv:1907.10529) | 무작위 토큰 대신 **연속 스팬** 마스킹, 스팬 경계 표현으로 스팬 전체를 예측하는 목적(SBO) 추가 | 초록 |
| ALBERT (arXiv:1909.11942) | 파라미터 감축 두 기법(초록은 기법 이름을 적지 않음), NSP 대신 문장 간 일관성 목적(초록: "inter-sentence coherence") | 초록 |
| ELECTRA (arXiv:2003.10555) | MLM(재구성)을 **치환 토큰 탐지**(판별)로 대체, 모든 토큰에서 학습 신호를 얻어 계산 효율이 높다고 주장 | 초록 |
| "Should You Mask 15% in MLM?" (Wettig 외, arXiv:2202.08005) | 15%는 최적이 아니다. BERT-large 구조에서 40%가 15%보다 낫고, 80/10/10에서 [MASK] 외 치환은 도움이 안 된다 | 초록 + 표 1, §5의 해당 문단 본문 |
| 정규화 위치 | Post-LN은 warm-up이 필요: `../pre_ln/` (Xiong 외 2020). BERT 학습 곡선 비교(그림 5(a))를 포함 | 이 저장소 분석 |
| 옵티마이저 | BERT의 사전학습은 편향 보정 없는 Adam + 분리된 weight decay: `../adam/`, `../adamw/` | 공개 코드 정적 확인(`04` D1) |
| 위치 인코딩 | BERT는 학습되는 절대 위치 임베딩(512). RoPE 비교 표 2의 BERT 행은 BERT의 GLUE test 서버 수치: `../roformer/` | 이 저장소 분석(README만 읽음) |

## 3. 이 저장소의 다른 분석과의 관계

- `../pre_ln/` (Pre-LN): 그 논문 §4의 BERT 가속 실험(Post-LN 대 Pre-LN, 그림 5(a))의 대상이 BERT-Base입니다. 이 저장소의 `minimal_impl.py`는 Post-LN 인코더라 그 분석의 "Post-LN" 층과 같은 형태이고, 초기화 시점 기울기 성질(깊이에 따른 마지막 층 기울기)을 BERT 크기에 그대로 적용해 볼 수 있습니다.
- `../adam/`, `../adamw/`: BERT의 사전학습 옵티마이저는 논문에 "Adam, L2 weight decay 0.01"로 적혀 있으나 공개 코드는 편향 보정이 없고 weight decay가 갱신에 직접 더해지는 분리형입니다(`04` D1). 그 폴더들의 "L2 대 분리" 분석이 이 구현을 어떻게 분류하는지 확인할 가치가 있습니다.
- `../roformer/` (73번): RoFormer 표 2의 BERT 행이 이 논문 표 1의 BERT-Base 테스트 서버 값과 여섯 칸 모두 같다는 결과를 그 폴더 README에서 읽었고, 이 분석의 표 1 입력값(`03` §2)과 대조해 같은 값임을 재확인했습니다(`04` C8).

## 4. 자료 표

| 자료 | 종류 | 라이선스 | 비고 |
|---|---|---|---|
| arXiv 1810.04805 | 논문 | arXiv 비독점 배포 라이선스(CC 아님) | v2, 2019-05-24. 분석 판 |
| `google-research/bert` | 공식 코드 | Apache-2.0 | 커밋 eedf5716, 마지막 push 2024-07-23, 별 약 40,000(gh api, 2026-12-03). TensorFlow 1.x. `repo/`에 얕게 clone, 실행하지 않음 |
| 공개 `config.json` (bert-base-uncased, bert-large-uncased) | 설정 | 모델 카드 라이선스는 확인하지 않음 | 파라미터 수 교차 검산에만 사용(가중치는 받지 않음) |
| ACL Anthology N19-1423 | 학회판 서지 | | BibTeX를 README에 인용 |
| `nyu-mll/glue`, `rajpurkar/squad` 메타데이터 | 평가 세트 크기 | | datasets-server의 크기 정보만 조회(데이터 다운로드 없음) |
