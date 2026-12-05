# Attention Is All You Need (arXiv:1706.03762) 분석 노트

Vaswani et al.(NeurIPS 2017)의 Transformer를 구현 모드로 분석한 노트입니다. 인코더-디코더를 PyTorch로 짜서(CPU, 학습 없음, pytest 37개) 식 (1), 각주 4, 다중 머리, 사인 PE의 선형 이동, Table 1-3의 산수를 무작위 초기화의 순전파 성질로 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아니고 PDF에 Google의 재사용 허가 조건 문구가 있어서). 공식 코드(tensor2tensor)는 읽지 않았습니다.

## 결과 요약

- Var(q·k) = d_k를 유도하고 세 분포, d_k = 1-1024에서 Var/d_k = 1.0 +- 0.03으로 확인했습니다. 스케일 없는 softmax는 d_k = 64에서 행의 19%가 max p > 0.99이지만 로짓 기울기 소실은 d_k >= 256에서만 보이고 W^Q 기울기는 오히려 커집니다.
- 다중 머리는 머리별 투영의 합과 같고 h * d_k = d_model이면 파라미터(4 d_model^2)와 곱셈 수가 h와 무관하지만 머리당 랭크는 d_k, 점수 행렬 항목은 h * n^2입니다.
- 사인 PE의 선형 이동 행렬 M_k를 유도했고(오차 1e-13) 이것만으로는 상대 위치 attention이 되지 않습니다(쌍선형 형식이 쌍별 aI + bJ 꼴이어야 p 무관).
- 파라미터 65M(base)은 V = 37000의 식으로 63.05M이고 약 2M 차이는 설명하지 못했습니다. Table 2의 FLOPs 3.3e18, 2.3e19는 시간 x GPU x 9.5 TFLOPS로 재현되지만 센 연산 수가 아니라 시간 환산입니다.
- EN-FR big BLEU는 v1 41.0, v5-v7의 초록과 Table 2는 41.8, v7 6.1절 본문은 41.0입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 유도 검산과 수치, 판 차이, 이후 문헌 C1-C13 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 37개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
python3 -m pytest analysis -q
python3 analysis/run_checks.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 1706.03762v7, arXiv 비독점 배포 라이선스. 그래프는 모두 우리가 그렸습니다.
- 이 폴더의 구현은 논문의 식으로 직접 짰고 공식 코드를 복사하거나 실행하지 않았습니다.
