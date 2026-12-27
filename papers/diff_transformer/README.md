# Differential Transformer (arXiv:2410.05258) 분석 노트

Ye, Dong, Xia, Sun, Zhu, Huang, Wei(ICLR 2025 구두)의 *Differential Transformer*를 구현 모드로 분석한 노트입니다. 두 softmax 지도의 차로 attention을 만드는 차분 attention을 순수 PyTorch로 짜고(CPU, pytest 75개), 무작위 초기화한 작은 모듈에서 순전파 성질만 확인했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 공식 코드(`microsoft/unilm`의 `Diff-Transformer/`, MIT)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 차분 지도의 행 합은 1 - lambda입니다(인과 마스크 포함, 1e-12). lambda = 0이면 QK 차원 d, V 차원 2d인 표준 attention, 두 지도가 같고 lambda = 1이면 출력 0입니다. head별 RMSNorm은 전체 배율을 지우므로 (1 - lambda_init) 곱은 층별 출력 크기 스케줄(0.8 -> 0.2)이고 초기화 기울기 노름 비(28층 대 1층)가 0.251입니다.
- 파라미터는 같은 크기 Transformer와 층당 6d개(lambda 4d, 정규화 2d)만 다르고 KV 캐시는 같습니다. FlashAttention 호환 분해는 직접 계산과 float64에서 1.3e-15 안으로 같지만 attention 행렬곱이 1.5배(FlashDiff_1) 또는 2배(FlashDiff_2)입니다.
- 공통 잡음 모형의 닫힌 식: lambda = r이면 잡음 위치의 차분 가중치가 정확히 0이지만, 잡음이 독립이면 1 + lambda^2배로 커집니다. 즉 "잡음 상쇄"는 두 지도의 잡음이 비례할 때만 성립합니다.
- 논문 3.1절의 "총 파라미터 약 2.8B"는 구성으로 계산하면 비임베딩 3.17B(임베딩 포함 3.48B)입니다. Table 7의 4K 행 감소율은 다시 계산하면 -10.3%, -8.7%(인쇄 -12%, -10%)입니다. Table 8의 0-shot BoolQ는 Diff가 2.8점 낮습니다.
- 이후 문헌에서 이득 요인의 관찰 분석(DEX, 인과 개입 없음), 독립 통제 연구의 부정적 결과(1.2B, Diff 시드 1개, 구현이 공식 구성인지 미확인), 저자 자신의 DIFF V2(head 정규화 제거, lambda를 sigmoid로, attention 모듈의 파라미터 일치 포기)를 정리했습니다. DEX, 통제 연구, V2 블로그는 본문을 읽었고 나머지는 초록 수준입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석과 불일치 I1-I6, 계보와 후속 변형, 식 검산·산술·표 재계산, 이후 문헌 C1-C10과 공식 코드 정적 대조 D1-D6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 75개 |
| `analysis/run_checks.py`, `results.json` | 표 재계산, 산술, 통계, 분해 오차, 초기화 기울기 |

## 재실행

```bash
pip install torch scipy pytest
python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2410.05258v2, arXiv 비독점 배포 라이선스, ICLR 2025 구두. 이 노트에는 논문 그림을 넣지 않았습니다.
- 공식 코드는 MIT 라이선스(Copyright Microsoft Corporation)이며 복사하거나 실행하지 않았습니다. 이 폴더의 구현은 논문 식을 보고 직접 짰습니다.
