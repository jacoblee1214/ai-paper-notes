# RoFormer (arXiv:2104.09864) 분석 노트

Su et al.(Neurocomputing 2024)의 RoPE를 구현 모드로 분석한 노트입니다. 실수 interleaved, 복소수, 앞뒤 절반 split 세 배치를 PyTorch로 짜서(CPU, 학습 없음, pytest 33개) 논문 식 (11)-(16), (19), (34)-(37)을 무작위 입력의 순전파 성질로 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아니라 BY-NC-ND 4.0이라서). 공식 코드(`ZhuiyiTechnology/roformer`, Apache-2.0)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 세 배치: complex와 interleaved는 8.9e-16, split은 차원 순열만 다른 같은 함수(순열하면 차이 0.0, 안 하면 8.57).
- 식 (34)는 밀집 회전보다 d = 128에서 85배 적은 FLOPs(384 대 32,640), QK^T 대비 비용 3/N.
- 식 (27)은 선택입니다: 반지름 인자 e^{cm}, e^{-cn} 계열도 식 (24)를 만족하고 RoPE는 노름을 보존하는 c = 0.
- Fig. 2의 장거리 감쇠는 d = 128로 재현되지만 한 상한의 평균 크기이고 단조롭지 않으며, 무작위 q, k의 실제 점수는 거리 0-250에서 줄지 않습니다. 점수는 sum |h_i| cos(r theta_i + arg h_i)이고 포락선 |q||k|는 거리와 무관합니다.
- Table 2의 BERT 행은 BERT 논문의 GLUE 테스트 서버 수치와 같고 RoFormer는 검증 집합 수치입니다.
- d = 128, 사전학습 4096, 목표 32768에서 처음 보는 위상 차원 수: 외삽 18, PI 0, NTK-aware 17, NTK-by-parts 0(각도 수준 계산이며 성능이 아님).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C10과 공개 코드 정적 대조 D1-D4 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 33개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch sympy numpy matplotlib pytest
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2104.09864v5, CC BY-NC-ND 4.0. 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문의 식으로 직접 짰습니다.
