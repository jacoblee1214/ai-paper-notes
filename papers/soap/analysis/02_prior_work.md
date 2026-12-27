# 02. 계보와 관련 분석: SOAP

## 계보

| 단계 | 연구 | SOAP와의 관계 |
|---|---|---|
| 대각 적응 | Adagrad(Duchi 외 2011), Adam(Kingma·Ba 2015), AdamW(Loshchilov·Hutter 2019) | SOAP는 회전한 좌표에서 AdamW를 그대로 돌립니다. Q = I이면 Adam과 같습니다(`03` §3) |
| 행렬 전처리 | KFAC(Martens·Grosse 2015), Shampoo(Gupta 외 2018), Anil 외 2020(규모화, 지수 1/2 권고) | 전처리 L, R은 Shampoo와 같은 Kronecker 인자. 갱신 규칙이 다릅니다 |
| 고유기저에서 대각 | E-KFAC(George 외 2018) | 같은 발상. 단 E-KFAC의 대각 전처리는 Adam이 아닙니다(§3). Anil 외 2020 부록 B가 2차원 층에서 SOAP와 사실상 같은 알고리즘을 서술하나 실험은 없고 "개선 없음"이라고 주장(§3) |
| 저메모리 | Adafactor(Shazeer·Stern 2018; Zhai 외 2022의 모멘텀 판) | 주장 1에서 Shampoo와 동치로 연결 |
| 저랭크 투영 | GaLore(Zhao 외 2024a) | 기울기 SVD로 한쪽 부분공간. SOAP는 L, R의 EMA, 모멘텀을 원래 공간에 두고 회전. 부록 B: 210m에서 GaLore 최적 3.12, Shampoo 3.10 |
| 이론 | Morwani 외 2024(2406.17748) | 지수 1/2 Shampoo가 Adagrad의 최적 Kronecker 근사에 가깝다. 주장 1과 합치면 고유기저가 "최적에 가깝다"는 해석(각주 1) |
| 구현 | Wang 외 2024(4-bit Shampoo), 거듭제곱 반복 + QR | 알고리즘 4 |
| 후속 | `04`의 후속 문헌 표 | |

## 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 회전 + 대각 적응 | E-KFAC, Anil 외 2020 부록 B |
| 지수 1/2, 스칼라 보정 Tr(L) | Anil 외 2020, Ren·Goldfarb 2021, Morwani 외 2024 |
| 1차원 층은 AdamW | GaLore |
| QR 거듭제곱 반복 | Wang 외 2024 |
| 학습 설정 (β₁ = 0.95, z-loss, 비임베딩 크기 정의) | Zhao 외 2024c(`2407.07972`), Wortsman 외 2024 |

## 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `fantastic_optimizers/` | 같은 계열을 10종 비교한 논문. **Soap**의 속도 향상을 조정된 AdamW 대비 1.2–1.4배(1.2B에서 약 1.1배)로 재계산했습니다. SOAP 논문의 "반복 40% 감소"(= 1.67–2배)보다 작고, 두 연구의 기준선 조정 방식이 다릅니다(`04` C13) |
| `muon_scalable/` | Muon 쪽 규모화(Moonlight). 그 논문은 SOAP를 참고문헌에 열거만 하고 비교하지 않습니다 |
| `muon_heavy_tail/` | Muon(직교화) 수렴 이론. SOAP(대각 적응 + 회전)와 대비되는 갈래. 같은 "행렬 구조 활용" 문제의 다른 해법 |
| `adam/`, `adamw/` | SOAP의 대각 부분 규칙. 편향 보정, ε 위치, decoupled weight decay의 정의(`adamw/`: λ = lr·weight_decay)가 `04` D4, D7의 배경 |

## GitHub·자료

| 항목 | 값 | 확인 |
|---|---|---|
| 공식 코드 | github.com/nikhilvyas/SOAP | `gh api`, 2026-12-27 |
| 라이선스 | MIT | `gh api` |
| 별 | 292 | `gh api` |
| 마지막 push | 2024-12-02 | `gh api` |
| 분석 커밋 | `a1e553530fde97d0e6b307d7c82ac6d38b072340` (2024-12-02) | `git rev-parse` |
| 구성 | `soap.py` 431줄(논문 변형인 Adafactor·한쪽 회전 옵션 없음), README는 "preliminary" | 정적 읽기 |
| 논문 | arXiv v2, 라이선스 arXiv 비독점 배포(그림 게시 불가) | abs 페이지 |
| 학회 | ICLR 2025 포스터, OpenReview `IDxZhXrpNf` | `iclr.cc` 공식 목록 JSON, 2026-12-27 |
| JAX 이식 | haydn-jones/SOAP_JAX (README가 "검증하지 않았다"고 명시) | README |
