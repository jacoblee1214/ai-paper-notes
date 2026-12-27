# 02. 계보, 구성 요소의 출처, 이후 논문이 바꾼 것, 자료

이후 문헌과 자료 표의 수치는 2026-12-27에 확인했습니다. 이후 문헌은 arXiv API로 받은 **초록까지만** 읽었습니다. 인용 목록은 Semantic Scholar 그래프 API(`/paper/arXiv:2602.01763/citations`)로 받았고 웹 검색은 쓰지 않았습니다. 아래 폴더 이름은 이 저장소에 `ls`로 있는지 확인한 것만 적었습니다.

## 1. 계보

```
Hahn 2020(경성 attention의 한계) ─ Sanford 외 2023(1층 attention의 통신 복잡도, 희소 평균)
        │                                    │
Jelassi 외 2024(복사: Transformer 대 GSSM)    Bhattamishra 외 2024(검색 과제에서 RNN 분리)
Wen 외 2025(RNN + CoT도 검색 병목을 못 넘음; RNN + 검색 보강 = 하이브리드를 시사)
        │
Chen·Peng·Wu 외 2025(2412.02975): 다층 decoder-only의 최초의 무조건 하한,
   L-순차 함수 합성에 L층은 poly(n) 차원, (L+1)층은 polylog. "구별 불가 분해"와 자기회귀 통신 모델
        │
201(이 논문, 2026-02, ICML 2026): 같은 통신 모델에 선형 라운드를 끼워 하이브리드로 확장.
   L−1개의 full 층 + 층마다 2^{3L²}개의 선형 층도 L-합성을 못 풂
        │
   ┌────┴─────────────────────────────────────────────────────┐
이후: 2610.25250 MuRA(하이브리드 블록의 Ω(√n) 하한과           2608.11427(커널 attention의 특성 rank,
      다중 도약 검색 블록 제안)                                   선형화 쪽의 별도 하한)
```

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문이 한 일 |
|---|---|---|
| 자기회귀 다자 통신 모델, 구별 불가 분해, L-순차 함수 합성, (L+1)층 상한 | Chen·Peng·Wu 2025 (arXiv:2412.02975) | 선형 라운드(linear transcript)를 에폭 사이에 끼워 하이브리드 모델로 확장. 보조정리 B.8, B.9의 핵심은 그대로 인용 |
| 선형 attention = RNN, 은닉 차원 d² + d | Katharopoulos 외 2020, Schlag 외 2021 | 보조정리 2.2로 정리하고 정밀도 p를 붙임 |
| 함수 평가의 통신 하한(n log n 비트) | Sanford 외 2023, Bhattamishra 외 2024, Wen 외 2025의 같은 계열 논거 | 정리 A.3–A.9로 선형·log-linear·희소로 확장 |
| 검색 head 구성(키 log²(n)·(a, 1−a)) | Chen 외 2025 | 부록 C에서 함수 평가·순열 합성에 적용 |
| 2-Sum의 full 한 층 구성 | Sanford 외 2023 정리 6 | 인용 |
| log-linear attention | Guo 외 2025 | 정리 A.5, A.8 |
| 블록 압축·선택 희소 attention | Yuan 외 2025(NSA) | 정의 2.4와 정리 1.2. 슬라이딩 윈도는 "RNN 층과 기능적으로 같다"며 제외 |

## 3. 이후 논문이 바꾼 것

2026-12-27 Semantic Scholar의 인용 목록은 세 건입니다. 하나(Research Square의 물리계 논문)는 주제가 다릅니다.

- **2610.25250 "Improving the Expressive Power of Hybrid Sequence Models via Multi-Hop Retrieval"**(Eitan, Yehudai, Maron, 2026-10-18). 초록: 하이브리드 블록(전통 블록과 KV 캐시 top-κ 접근 블록)이 **2-함수 합성조차 Ω(√n) 용량**을 요구하고, 공유 KV 캐시에서 다중 도약 검색을 하는 MuRA 블록은 m도약 블록 하나로 m-합성을 풀되 같은 깊이로 (m+1)-합성은 다항 크기가 든다고 증명합니다. 합성 실험으로 검색 깊이가 늘수록 더 깊은 합성을 학습한다고 보입니다. 201의 결과를 인용하는지, 설정이 같은지는 초록으로 판단할 수 없습니다. **방향은 같고(하이브리드 한 블록의 용량 한계) 해법이 다릅니다(선형 층이 KV 캐시를 읽게 함).**
- **2608.11427 "Three Tokens Force Exponential Feature Rank in Nonnegative Kernel Attention"**(2026-08-11). 길이 3 비교 과제에 비음수 커널 attention head 하나가 특성 rank 2^{Θ(m)}을 요구한다는 별도 하한입니다. 선형화(커널) 쪽 표현력을 다루며 하이브리드를 다루지는 않습니다(초록).
- **Chen 외 2025의 확장 여부:** 초록에는 하이브리드가 없습니다. 201이 같은 기법을 하이브리드로 옮깁니다.

## 4. 이 저장소와 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `jamba/`(194) | 선택적 SSM(Mamba-1) 층 : attention 층 = 7 : 1, 총 32층에 attention 4층. 201의 정리는 비율이 아니라 **full 층의 개수**를 셉니다(`04` C9) |
| `nemotron_h/`(195) | 8B는 52층에 attention 4층, 56B는 118층에 10층(위치 0부터 7, 18, 29, ...). 첫 attention 앞에 Mamba-2 층이 있어 정의 2.3(첫 full 층 앞 선형 층 없음)에 그대로 들지 않습니다(`03` §6) |
| `gated_deltanet2/`(196) | 재귀형 층의 상태가 층당 H·d_k·d_v = 262,144원소. 이 값을 정리 A.3의 상태 비트 수에 넣어 손익분기 길이를 냅니다(`03` §4) |
| `gated_deltanet/`(200) | 선형 attention의 갱신 규칙 기준 노드. 200의 `04` C9가 201을 "full attention 대체가 아님"의 근거로 인용(초록 수준)했고, 이 분석이 본문 수준으로 맞춥니다(`04` C3) |
| `mamba/`, `mamba2/`, `mamba_first_token/` | 선형 층의 구체 예. 입력 의존 감쇠가 있어도 정의 2.1의 RNN(g, f 임의)에 포함됩니다 |
| `native_sparse_attention/`(197) | 정리 1.2는 압축·선택 희소 attention(NSA의 두 가지)을 다루고 세 번째인 윈도는 제외합니다. NSA 자체(세 가지 합침, 다층)에는 해당하지 않습니다(`04` C7) |
| `flashattention/`, `gqa/` | full attention 층의 비용·KV 쪽. 201은 비용이 아니라 표현력만 다룹니다 |

## 5. 자료 표

| 자료 | 주소 | 확인 |
|---|---|---|
| arXiv | `arxiv.org/abs/2602.01763` | v1 하나(2026-02-02), 라이선스 CC BY 4.0, 범주 cs.LG·cs.AI·cs.CC |
| OpenReview | `openreview.net/forum?id=JPnA2BI6U5` | ICML 2026 공식 목록의 `paper_url` |
| ICML 2026 | `icml.cc/virtual/2026/poster/64821` | Accept (regular), Poster |
| 공식 코드 | 없음 | 논문에 링크 없음, `gh search repos`로 제목 검색 결과 없음 |
| 상한의 출처 | `arxiv.org/abs/2412.02975` (Chen·Peng·Wu) | 초록만 읽음 |
