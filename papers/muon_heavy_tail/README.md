# Free Heavy-Tailed Lunch for Muon (arXiv:2606.14560) 분석 노트

Hübler, Pethick, Sra, *Free Heavy-Tailed Lunch for Muon: A Theoretical Justification of Empirical Success* (NeurIPS 2026 스포트라이트)를 구현 모드로 분석한 노트입니다. 두꺼운 꼬리 잡음에서 Muon(NSSD-M)의 핵 노름 수렴률(정리 3.5), 유클리드 환산(식 (5)), 1차 하한(정리 3.7, 3.8)을 sympy 정확 산술, 고정 행렬의 결정적 수치, 하한 구성의 전수 열거로 검산하고 numpy 최소 구현(LMO, Newton–Schulz, NSSD-M 한 스텝, 정리 3.5 식)을 pytest 63개로 확인했습니다. 학습, 모델 추론, 무작위 표집은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다 (원문은 arXiv:2606.14560, 공식 코드는 github.com/fhueb/ht-schatten-experiments).

## 검증 결과 (요약)

- 정리 3.5의 세 항이 β 선택에서 같은 비율로 균형하고 식 (5)의 환산 `min^{(3p-2)/(2(p-1))}`가 sympy로 정확히 일치합니다.
- "6자리 이점"은 σ_{S1} = σ_F로 둔 값이고, 그림 1에서 읽은 측정 비율(초기 약 7.5, 최종 약 13)을 넣으면 70M 모델에서 약 27배와 5배입니다.
- 따름정리 3.2의 보정 인자 "약 10⁴, 10⁷"은 d^{5/6}로 환산하면 d = 10⁴에서 약 2.2×10³입니다.
- 표 1은 r = ∞만 5회 Newton–Schulz(bf16)이고 나머지는 정확 SVD라 기하와 근사가 분리되지 않으며, 학습률 선택과 보고가 같은 검증 분할입니다.
- 상한과 하한의 상수 비는 p = 1.5에서 약 1.3×10¹⁸이라 "최적"은 지수와 차원에 한합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식·정리 번호), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 식 유도, NS와 하한 구성 확인, 표 1 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C12, 코드 대조 D1–D7 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy) |
| `analysis/test_minimal_impl.py` | pytest 63개 (0.1초) |
| `analysis/derivation_checks.py`, `derivation_results.json` | sympy 검산과 결정적 수치 |

## 재실행

```bash
pip install numpy scipy sympy pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis && python3 derivation_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2606.14560, arXiv 비독점 배포 라이선스(CC BY가 아님). 이 게시본은 논문 그림을 싣지 않습니다.
- 논문의 정리·예제 수치는 인용 범위에서 옮긴 것입니다.
