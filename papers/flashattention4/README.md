# FlashAttention-4 (arXiv:2603.05451) 분석 노트

Zadouri et al.(MLSys 2026)의 FlashAttention-4를 구현 모드로 분석한 노트입니다. 알고리즘 부분(블록 online softmax, 다항식 exp2와 MUFU 혼용, 조건부 softmax 재스케일, roofline 식, 2-CTA dQ 분해)을 numpy로 짜서(CPU, pytest 61개) 검산했습니다. 분석한 판은 arXiv v1보다 늦은 MLSys proceedings 판입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY-NC-SA라서). 공식 코드(`Dao-AILab/flash-attention`, BSD-3-Clause)는 읽기만 했고 이 폴더에 넣지 않았습니다. GPU 속도는 재현하지 않았습니다.

## 결과 요약

- 논문의 roofline 표 1, 3을 식에서 사이클 단위까지 재현했습니다. 지수/MMA 시간비는 F/(4dm)이라 B200에서 d=128이면 1.0, d=64면 2.0입니다. 서론의 "25-60%"는 어느 표에서도 나오지 않습니다.
- 공식 저장소의 다항식 계수가 논문 Table 2(8.77e-5, 3.05e-6, 1.44e-7)와 유효숫자 3자리까지 같은 오차를 냅니다. BF16에서는 차수 3의 정확 일치 99.0%, FP16에서는 차수 4가 필요합니다.
- 조건부 재스케일은 불변식 M-tau <= m <= M으로 p <= 2^tau이고 O/l이 정확합니다(float64 1e-12, tau=0은 FA2식과 비트 동일). FP16 P에서 tau > 15.99면 포화합니다. 건너뛰기의 이득은 입력 로짓에 크게 달립니다.
- proceedings 판의 소거 표(arXiv v1에 없음)에서 핑퐁 1.4-1.56배, 재스케일 건너뛰기 +7-21%, 소프트웨어 지수 +1-15%(d=128)입니다.
- 헤드라인 "cuDNN 9.13 대비 최대 1.3배"는 순전파 그림 숫자로는 최대 1.25배이고 최신 cuDNN 9.19.1.2와는 동률입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석(arXiv v1과 proceedings 차이 포함), 계보, 식 유도·검산 결과, 주장 검증 C1-C11과 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현(numpy)과 pytest 61개 |
| `analysis/run_checks.py`, `results.json` | roofline, 다항식 격자, 재스케일 무작위 텐서, 논문 그림·표 숫자 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pytest
cd analysis
python3 -m pytest . -q
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2603.05451v1(CC BY-NC-SA 4.0)과 MLSys 2026 proceedings 판. 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 BSD-3-Clause이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다. 다항식 계수는 공식 저장소의 공개 값을 확인용으로 옮겼습니다.
