# Mamba-2 / SSD (arXiv:2405.21060) 분석 노트

Dao & Gu(ICML 2024)의 *Transformers are SSMs*를 구현 모드로 분석한 노트입니다. 구조적 상태 공간 쌍대성(SSD)을 선형 재귀, 2차 형태(1-반분리 마스크 × C·Bᵀ), 청크 분해 세 가지로 PyTorch에 짜고(CPU, pytest 88개), 6가지 머리 패턴과 Mamba-2 블록·작은 LM의 순전파를 무작위 초기화로 확인했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다. 공식 코드(`state-spaces/mamba`, Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 선형 = 2차 = 청크: float64에서 1e-14 – 1.4e-13(T = 512, 출력 크기 51), 머리 패턴 6 × 청크 크기 6가지에서 1e-11 이내. float32 1e-5 수준.
- 스칼라×단위 A의 SSD는 Mamba-1 대각 A 스캔의 특수한 경우이고 1e-12로 일치합니다. 대각 A의 원소가 다르거나 델타 규칙 전이이면 M은 N-반분리지만 SSD 꼴(L ∘ C·Bᵀ)이 아닙니다.
- 반분리 순서가 정확히 N(1, 2, 3, 4, 5, 16)이고 마스크 L은 1입니다. 상태를 넘겨 시퀀스를 쪼개도 전체와 같습니다. 원문 Listing 1의 로그 누적합 꼴은 a = 0이면 NaN입니다.
- SSD는 FLOPs로는 순수 재귀의 약 1–4배(Q = 16–256)이고 2차 형태와의 FLOPs 교차는 130–340 토큰입니다. 이득은 FLOPs가 아니라 행렬곱 유닛 사용에서 옵니다.
- 2.7B 형태에서 Mamba-2(N = 128)의 추론 상태는 86.6 MB(bf16), Mamba-1(N = 16)의 6.6배이고 디코딩 배치 31부터 상태 트래픽이 가중치 트래픽을 넘습니다.
- 원문 Table 10·3의 Average 열 34행이 모두 맞습니다(최대 0.07). Mamba-2 대 Mamba의 평균 정확도 차는 표본 오차 안이고 Pile ppl이 일관되게 약간 낮습니다. Table 5 아래 블록의 MHS·MSS 행 이름이 뒤바뀐 것으로 보입니다(파라미터 재계산).
- 공식 코드는 B̄를 Δ·B(Euler)로 계산합니다(Mamba-1과 같음).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석과 불일치 I1–I9, 계보, 식 검산·시험·산술·표 재계산, 이후 문헌 C1–C10과 공식 코드 정적 대조 D1–D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 88개(Mamba-1 함수 일부는 이전 분석 노트에서 복사) |
| `analysis/run_checks.py`, `results.json` | 오차, 구간합 안정성, 반분리 랭크, 파라미터·FLOPs·상태 메모리·디코딩 바이트 산술 |
| `analysis/table_recompute.py`, `table_results.json` | 원문 Table 1·2·3·4·5·10 재계산과 z 검정 |

## 재실행

```bash
pip install torch numpy pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
python3 table_recompute.py
```

## 출처와 라이선스

- 논문: arXiv 2405.21060v1, CC BY 4.0, ICML 2024(PMLR v235). 이 노트에는 논문 그림을 넣지 않았습니다.
- 공식 코드는 Apache-2.0이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명과 구조 읽기로 직접 짰습니다.
