# Calibration without Ground Truth (arXiv:2601.19862) 분석 노트

Kong, Song, Wang, Wu, *Calibration without Ground Truth* (NeurIPS 2026 스포트라이트)를 구현 모드로 분석한 노트입니다. 상호 보정 불가능 ⇔ 엄격한 최악 개선(정리 3.3), 무차익 연결(정리 E.2, 명제 E.5), Bregman 사영의 최악 이득 보장, 불완전한 기준(정리 C.1), (답, 확신) 보고(정리 D.3)를 유도해 검산하고, 이산 보고값과 고정된 결합 분포에서 상호 보정 판정(선형계획)과 Bregman 사영을 numpy·scipy로 구현해 pytest 56개로 결정적 성질을 확인했습니다. 논문 표 1, 3, 4–9는 원문 텍스트에서 다시 계산했습니다. 학습, 모델 추론, 합성 자료의 반복 표집은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다 (원문은 arXiv:2601.19862v2, 공식 코드는 github.com/smyft/calibration-without-ground-truth).

## 검증 결과 (요약)

- 정리 3.3은 맞습니다. 사영(QP)과 "모든 기준 보정 확장에서의 최소 이득"(LP)을 따로 풀면 4개 예에서 10⁻⁶ 안에서 일치합니다. 이득이 확장에 선형이라는 관찰이 독립 검산입니다.
- 상호 보정 판정 세 가지(항등 변환의 포함, MinECE = 0, Arb = 0)가 8개 예(결과 셋 포함)에서 일치합니다. 예제 1.1에서 MinECE 0.1, Arb 1/9입니다.
- 정리 C.1의 충분조건(Brier에서 ε_ref < A/4)은 예제 1.1에서 정확한 허용 오차의 1/20입니다.
- 표 재계산: ECE 감소 45–87%, BS 9–18%는 일치하지만, 감소율은 이산화 격자 s에 따라 19–92%로 변합니다. Ministral의 두 "정확도 향상"은 정답 수가 같고 분모만 다른 값과 일치합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표 번호), 주장, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 식 유도, 최소 구현과 테스트, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C10, 논문 내부·코드 대조 D1–D5 |
| `analysis/minimal_impl.py` | 최소 구현 (numpy, scipy) |
| `analysis/test_minimal_impl.py` | pytest 56개 (0.5초) |
| `analysis/derivation_checks.py`, `derivation_results.json` | sympy 유도 검산 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (원문 텍스트 필요) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그림 두 장 |

## 재실행

```bash
pip install numpy scipy sympy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
python3 analysis/minimal_impl.py
python3 analysis/derivation_checks.py
# recompute.py는 원문 텍스트가 필요합니다
mkdir -p paper && curl -L https://arxiv.org/pdf/2601.19862v2 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 analysis/recompute.py
python3 analysis/plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2601.19862, CC BY 4.0(arXiv abs 페이지 확인). 이 게시본은 논문 그림을 싣지 않고 그림 두 장은 모두 우리가 그렸습니다.
- 표 1, 3, 4–9의 값은 논문에서 옮긴 것(인용 범위)이고 문항별 원자료는 다루지 않았습니다.
