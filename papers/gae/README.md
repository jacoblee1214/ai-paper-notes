# GAE (arXiv:1506.02438) 분석 노트

Schulman et al.(ICLR 2016 포스터)의 Generalized Advantage Estimation을 구현 모드로 분석한 노트입니다. 역방향 재귀, 할인된 TD 잔차 합, k단계 혼합, TD(λ) 반환, 종단·시간 제한 처리를 PyTorch로 짜서(CPU, float64, pytest 38개) 학습 없이 확인했고, 깊이 3 이진 트리를 모두 열거해 편향과 분산을 정확히 계산했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 저자의 이후 저장소 `joschu/modular_rl`(MIT)은 정적으로만 읽었고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 재귀, 명시 합, k단계 혼합 세 구현이 1e-12로 같습니다. 유한 구간에서는 꼬리 가중이 남은 스텝 수의 k단계 추정에 몰리는 규칙이 필요합니다. GAE = λ-반환 − V도 확인했습니다.
- 시간 제한을 종단으로 오인하면 잘린 스텝의 이점이 정확히 γV(s_final)만큼 달라집니다. 논문은 2000 스텝 제한의 처리를 설명하지 않습니다.
- GAE(γ,1)은 V가 틀려도 편향이 없습니다(γ-just). 결정적 수열에서 편향은 미래 가치 오차에 총 가중 γ(1−λ)/(1−γλ)로 걸리며, 논문의 권장 구간(γ≈0.99–0.995, λ≈0.96)에서 0.8–0.9입니다.
- 분산이 λ와 함께 커지는 것은 V가 정확할 때만 단조입니다(무작위 트리 40개 중 40개). V에 오차가 있으면 λ = 0이 λ = 1보다 분산이 작은 트리가 28/40입니다(결정적 장난감 한정).
- 식 (6)은 바깥 γ^t 가중이 없어 할인 목적의 기울기가 아닙니다. 가치 함수 신뢰 영역의 정규화(식 29, 30, 본문)는 σ²와 ½ 인수가 서로 다릅니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 유도·열거 결과, 이후 문헌 C1-C11과 공개 코드 정적 대조 D1-D6 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 38개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 트리 열거 편향·분산 스윕, 40개 트리 통계 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 1506.02438v6, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
