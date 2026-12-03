# Pre-LN (On Layer Normalization in the Transformer Architecture, arXiv:2002.04745) 분석 노트

Xiong 외(ICML 2020)의 Post-LN 대 Pre-LN 분석을 구현 모드로 검토한 노트입니다. 표 1의 두 Transformer 층을 PyTorch로 짜서(CPU, 학습 없음, pytest 27개) 무작위 초기화 상태에서 순전파·역전파 한 번으로 정리 1, 보조정리 1-3, 층별 기울기를 시드 10개로 재 보았습니다(가중치 갱신 없음). 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아니라 비독점 배포 라이선스라서). 공식 코드는 없습니다.

## 결과 요약

- 정리 1의 깊이 의존은 확인됩니다. 마지막 FFN 가중치 기울기 노름의 L에 대한 로그-로그 기울기는 Post-LN L >= 8에서 -0.001(95% 구간 -0.044, 0.038), Pre-LN에서 -0.500(-0.520, -0.476)입니다. 기울기 x 마지막 LN 직전 노름은 L = 2-48에서 변동계수 3.5%로 일정하고, 마지막 LN을 빼면 감소가 사라집니다.
- 폭 의존은 상한 d sqrt(ln d)보다 훨씬 약합니다(측정 d^0.55 대 상한의 국소 기울기 1.11).
- 보조정리 2: Post-LN E||x||^2 = 1.493 d(논문 1.5 d), Pre-LN의 상하한은 모든 층에서 성립하고 층당 증가는 1.14 d입니다.
- 보조정리 3: 층 정규화 야코비안의 스펙트럼 노름은 정확히 sqrt(d)/||x - mean||입니다. 평균이 크면 논문의 sqrt(d)/||x||와 다릅니다. RMSNorm에서는 sqrt(d)/||x||가 정확합니다.
- 층별 기울기: Post-LN의 W1은 위층일수록 크지만(2.34배, L = 12) W2는 평평하고, Pre-LN은 "고르다"가 아니라 위층일수록 줄어듭니다. 무작위 데이터 토이라 원문 그림 3(a,b)과 설정이 다릅니다.
- 본문 BERT 가속 문장의 500k/700k가 뒤바뀐 것으로 보입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C13 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 27개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |

## 재실행

```bash
pip install torch pytest numpy
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2002.04745v2, arXiv 비독점 배포 라이선스. 논문 그림은 넣지 않았습니다.
- 이 폴더의 구현은 논문의 식으로 직접 짰습니다.
