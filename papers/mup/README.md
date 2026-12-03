# Tensor Programs V (muP, arXiv:2203.03466) 분석 노트

Yang 외(NeurIPS 2021)의 Maximal Update Parametrization(muP)을 구현 모드로 분석한 노트입니다. 표 3, 8, 9의 규칙을 abc 매개변수화(곱셈 계수 A, 초기 분산 B^2, 학습률 배율 C)로 PyTorch에 구현하고(CPU, 학습 없음, pytest 48개), 폭 64-1024의 MLP와 폭 64-384의 pre-LN Transformer 블록에서 초기화 시점의 활성·기울기 크기와 갱신 한 스텝(많아야 4스텝) 뒤의 활성 변화를 쟀습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아닌 비독점 배포 라이선스라서). 공식 코드(microsoft/mup)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 표 3, 8, 9는 보조정리 J.1로 같은 함수를 줍니다(표 3 대 표 8 활성 최대 절대차 4.4e-16). 단 표 9의 입력 가중치 초기 분산(1/fan_out)은 정확한 유도(1/(fan_in fan_out))와 상수 fan_in배 다릅니다.
- 초기 출력은 SP에서 폭에 무관하고 muP에서 n^(-1/2)로 줄어듭니다(측정 기울기 0.00 대 -0.50).
- Adam 한 스텝 뒤 변화(폭 64에서 1024, 16배): SP 은닉 12.5배, 출력 42.5배. muP는 0.92배, 0.85배. SGD는 SP 2.9배, 13.1배, muP 0.63배, 0.57배.
- Transformer 블록(Adam): SP에서 어텐션 logits 8.2배(폭 6배), logits 2.5배, 임베딩 변화 폭 무관. muP는 모두 커지지 않음(어텐션 logits는 완만히 줄어듦).
- Adam의 epsilon을 고정하면 muP 은닉 갱신이 폭 16배에서 0.40배로 줄고, epsilon을 1/fan_in로 줄이면 일정합니다(공식 MuAdam은 epsilon을 스케일하지 않음).
- 논문의 학습률 전이 곡선, BLEU, BERT, GPT-3 결과는 학습이 필요해 재현하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C9와 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 48개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch sympy numpy matplotlib pytest
python3 -m pytest analysis -q            # 48개, 약 2초
cd analysis
python3 run_checks.py                    # results.json (수십 초, 메모리 약 0.7 GB)
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2203.03466v2, arXiv 비독점 배포 라이선스. 그래프는 모두 우리가 그렸습니다.
- 이 폴더의 구현은 논문의 표로 직접 짰습니다.
