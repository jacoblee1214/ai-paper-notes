# DINO (arXiv:2104.14294) 분석 노트

Caron et al.의 Emerging Properties in Self-Supervised Vision Transformers(ICCV 2021)를 구현 모드로 분석한 노트입니다. 센터링, 샤프닝, 센터 EMA, 교사 EMA, 멀티 크롭 손실을 **무작위 초기화한 작은 머리와 고정 텐서**로 한 스텝 산술로 확인했습니다(PyTorch, CPU, float64, pytest 32개). 학습은 하지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다.

## 결과 요약

- 센터링만이면 교사 엔트로피가 log K(4.158 대 4.159), 샤프닝만이면 원-핫(2.7e-6)이고, 둘을 함께 쓸 때만 샘플별 목표가 갈라집니다(엔트로피 3.47). 그 정도는 센터링한 로짓 퍼짐과 교사 온도의 비 s/τ가 정합니다(h ≈ log K − Var/(2τ²)).
- 손실의 하한은 0이 아니라 교사 엔트로피 h(P_t)입니다(식 5). 붕괴는 엔트로피와 KL을 따로 봐야 합니다.
- 센터 EMA가 95%에 닿는 데 m = 0.999에서 약 2.4 에폭이 걸립니다. 300 에폭 교사의 71%는 마지막 10% 학생에서 옵니다.
- 공식 코드는 식 (3)의 합이 아니라 항 수 평균이고, 기본 교사 온도 0.04에 워밍업이 없으며 클리핑·마지막 층 동결·드롭 패스가 본문에 없습니다. 표 8의 300 에폭 시간은 100 에폭의 정확히 3배입니다.
- 정확도 표(표 2, 7, 8, 9)는 학습이 필요해 재현하지 않았고 모두 단일 실행입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 유도·표 산술, 이후 문헌 C1-C10, 코드 대조 D1-D9, 서술 소견 E1-E4 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 32개 |
| `analysis/run_checks.py`, `results.json` | 2×2 표, 센터 지연, EMA 가중치, 크롭 비용, 표 재계산 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch numpy matplotlib pytest
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
cd analysis
python3 run_checks.py       # results.json (수 초)
python3 plot_figures.py     # figures/own_*.png
```

## 출처와 라이선스

- 논문: arXiv 2104.14294v2, CC BY 4.0. 이 노트의 그래프는 모두 우리가 계산해 그렸습니다.
- 공식 코드 `facebookresearch/dino`(Apache-2.0)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다. 구현은 논문 식과 Algorithm 1로 직접 짰습니다.
