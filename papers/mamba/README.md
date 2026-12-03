# Mamba (arXiv:2312.00752) 분석 노트

Gu & Dao(COLM 2024)의 Mamba를 구현 모드로 분석한 노트입니다. 선택적 SSM(S6)을 순차 재귀, 결합 스캔, 청크 스캔으로, LTI(S4)를 합성곱으로 PyTorch에 짜고(CPU, pytest 34개) Mamba 블록과 작은 LM의 순전파 성질을 무작위 초기화로 확인했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다. 공식 코드(`state-spaces/mamba`, Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 순차 재귀 = 결합 스캔 = 청크 스캔: float64에서 1e-12 이내(L = 512, D = 64, N = 16에서 1e-15, float32 5-6e-7).
- LTI에서는 재귀 = 합성곱(직접 1e-12, FFT 1e-10)이지만 선택적이면 시점별 행렬 M[t, s]의 대각이 시점마다 달라 단일 커널이 없습니다(합성곱이 성립하지 않음).
- sympy: ZOH는 상수 입력의 정확한 이산화이고 Theorem 1(N = 1, A = -1, B = 1 → 게이트 RNN)이 ZOH에서 성립합니다. **공식 코드는 B̄ = Δ·B(Euler)를 써서 Theorem 1이 정확히는 성립하지 않습니다**(s = 0에서 0.693 대 0.5).
- 블록 파라미터의 93.8-95.3%가 3ED²(논문 §3.4), 토큰당 FLOPs는 2 × 파라미터, 스캔은 블록 FLOPs의 1-3%.
- 1.4B 추론 상태 7.5 MB(bf16)는 문맥과 무관하고 Transformer 1.3B의 KV(2K에서 384 MB)의 1/51. 디코딩 FLOPs는 2K에서 1.10배로 거의 같으므로 처리량 이득은 FLOPs가 아니라 KV 읽기·배치 제약에서 옵니다(바이트 모형은 배치 32-64에서 4.9-7.8배).
- 논문 Table 3의 Average 열 24행 중 Mamba-370M(50.0, 행 평균 51.67)과 Mamba-790M(57.1, 56.12)은 행과 맞지 않습니다.
- 이후 문헌(초록 수준): 고정 상태의 복사·연상 회상 한계, 큰 규모에서 순수 SSM의 in-context 한계와 하이브리드의 우위, SSM의 TC⁰ 한계.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·시험·산술, 이후 문헌 C1-C10과 공식 코드 정적 대조 D1-D6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 34개 |
| `analysis/run_checks.py`, `results.json` | sympy 검산, 스캔 오차, 파라미터·FLOPs·메모리 산술 |
| `analysis/table3_recompute.py`, `table3_results.json` | 논문 Table 3 재계산 |

## 재실행

```bash
pip install torch numpy sympy pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
python3 table3_recompute.py
```

## 출처와 라이선스

- 논문: arXiv 2312.00752v2, CC BY 4.0. 이 노트에는 논문 그림을 넣지 않았습니다.
- 공식 코드는 Apache-2.0이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명과 구조 읽기로 직접 짰습니다.
