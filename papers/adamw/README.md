# AdamW (Decoupled Weight Decay Regularization, arXiv:1711.05101) 분석 노트

Loshchilov & Hutter(ICLR 2019)의 AdamW를 구현 모드로 분석한 노트입니다. 알고리즘 1·2(L2 판과 decoupled 판)를 갱신 한 스텝 함수로 PyTorch에 짜서(CPU, 학습 없음, pytest 31개) 명제 1-3, 정규화된 weight decay, warm restart 일정을 무작위 텐서와 닫힌 식 수열로 검산했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아니라 비독점 배포 라이선스라서). 공식 코드(`loshchil/AdamW-and-SGDW`, BSD-3-Clause, Lua)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- `torch.optim.AdamW`와 `Adam(weight_decay)`가 알고리즘 2의 두 판과 10스텝에서 1e-16으로 일치합니다. 단위는 다릅니다: 논문의 λ는 스텝당 감쇠율이라 **λ = lr x weight_decay**이고, 변환 없이 같은 숫자를 넘기면 감쇠가 lr배 약해집니다(차이 2.65).
- 명제 1은 모멘텀 없는 SGD에서만 정확합니다(2.2e-16). 모멘텀 0.9에서 같은 λ' = λ/α는 최대 0.403 어긋납니다.
- 명제 2는 실제 Adam 규칙으로도 성립합니다. 첫 스텝은 alpha x sign(g)이고, 잡음 지배 기울기에서 L2의 감쇠 기여는 alpha lambda' theta / sigma(측정/예측 0.99-1.00)입니다.
- 본문 식 (2)에는 α가 하나 더 있습니다(한 스텝 0.7355 어긋남). 부록 식 (9)가 맞습니다.
- λ_norm = 0.025, CIFAR-10 100 epoch이면 λ = 1.265e-4(시간 상수 7,906 스텝). ImageNet32x32 보정은 sqrt(24) = 4.90과 맞고, AdamW의 가중치는 갱신의 지수이동평균입니다(1e-13).
- 공식 Lua 코드는 모멘텀 순서와 ε 위치가 알고리즘의 줄과 다릅니다(정적 대조, 실행 안 함).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C11과 공개 코드 정적 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 31개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |

## 재실행

```bash
pip install torch pytest
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 1711.05101v3, arXiv 비독점 배포 라이선스. 논문 그림은 넣지 않았습니다.
- 공식 코드는 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문의 식으로 직접 짰습니다.
