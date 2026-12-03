# Distilling the Knowledge in a Neural Network (arXiv:1503.02531) 분석 노트

Hinton, Vinyals, Dean(2015, NIPS 2014 딥러닝 워크숍)의 증류를 구현 모드로 검토한 노트입니다. 온도 softmax 증류의 식(soft target 기울기, 높은 T 근사, T 제곱 배율, KL과 교차 엔트로피, 전문가 dustbin 손실)을 PyTorch로 짜서(CPU, 학습 없음, 무작위 로짓과 작은 MLP의 순전파, pytest 27개) 검산하고 원문의 MNIST, 음성, JFT 숫자를 공개 표에서 다시 계산했습니다. 논문 원문 PDF와 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 공식 코드는 없습니다.

## 결과 요약

- 식 (3)과 (4)는 로짓이 중심화되면 같고 식 (2)에 대한 상대 오차는 1/T로 줄어듭니다. 5% 아래가 되려면 T가 로짓 표준편차의 약 13-21배여야 하고 T = 1에서는 상대 오차가 0.97이라 T = 1 증류는 로짓 맞추기가 아닙니다. 로짓 평균이 다르면 중심화가 필요합니다.
- soft 항 기울기 크기의 1/T 제곱 감소는 T >= 4-8에서만 맞고, T 제곱을 곱한 크기가 극한에 붙는 것도 T >= 4-8부터입니다.
- KL과 교차 엔트로피는 값이 교사 엔트로피만큼 다르고 기울기는 같습니다. PyTorch kl_div는 input이 log 확률이어야 하고 reduction=mean은 batchmean의 1/클래스 수입니다.
- 전문가 dustbin 보정(log 과표집 비율)과 식 (5)의 산술·기하평균 해를 수치로 확인했습니다.
- MNIST 146 대 74는 매우 유의하나 74 대 67은 구분되지 않습니다(z = 0.59). 음성 WER 10.9 대 10.7은 표본 오차 수준, JFT 표 3(개발 집합)과 표 4(시험 집합)는 같은 표본이 아닙니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C9 |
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

- 논문: arXiv 1503.02531v1, arXiv 비독점 배포 라이선스. 논문 그림은 넣지 않았습니다.
- 이 폴더의 구현은 논문의 식을 읽고 직접 짰습니다.
