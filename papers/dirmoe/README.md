# DirMoE: Dirichlet-routed Mixture of Experts (arXiv:2602.09001) 분석 노트

Vahidi 외(ICLR 2026 포스터)를 검증 모드로 분석한 노트입니다. 공식 코드를 찾지 못해 논문의 식·표·그림과 ReMoE(arXiv:2412.14711)의 표 2를 대조했습니다. 기댓값은 표본 평균이 아니라 **닫힌 식과 정확한 구적(Gauss-Jacobi)**으로 계산했습니다. **모델 학습, 추론, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트인 논문 그림 1, 5를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2602.09001).

## 검증 결과 (요약)

- 보조정리 1(E[H] = (λS2/B + 1)/(λB + 1)), 식 11-12, 16은 정확한 구적으로 오차 2.3e-15 안에서 맞고 정리 1의 도함수와 극한도 sympy로 확인했습니다. 정리 1은 Dirichlet 표본 θ의 성질이며 라우팅 출력 r의 희소성이 아닙니다. 식 15는 대칭 기저 전용이라 DirMoE 기저(m = 0.9, k=1, E=8)에서는 Simpson 지수 하한 0.811이 있고 h = 0.5 목표가 실제 0.826입니다.
- k=1에서 z̃가 이진이면 r은 one-hot이라 Dirichlet 가중이 출력에 들어가지 않습니다. 선택 경로 그래디언트는 -θ_j/θ_a(평균 1.6%)이고 그림에서 읽은 평균 활성 전문가는 약 1.08입니다.
- 표 4의 설정 수치가 서로 맞지 않습니다(m 0.85와 0.9, α_hi 10배, λ^(q) 20 대 22.9). 표 1의 반복 시간은 +1.34%로 서술(1% 미만)과 어긋납니다.
- 표 2의 기준선 다섯 행은 ReMoE 논문 표 2와 같고 Switch† 행도 3칸이 같습니다. DirMoE 행은 표준 평가셋 크기에서 네 칸이 불가능한 값입니다. 평균 +1.1-1.7%p는 시드 1개이고 BoolQ가 이득의 32%이며 모든 행이 BoolQ 다수 클래스(62.2%) 아래입니다.
- 부하 균형 지표가 없고 그림 5에서 읽은 영역 동일 가중 전문가 부하의 최대/평균은 1.16-1.37(Vanilla MoE 1.01)입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, ReMoE와의 비교, 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15, 불일치 D1-D12 |
| `analysis/dirmoe_checks.py`, `dirmoe_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/read_fig5.py`, `fig5_reads.json` | 그림 5 래스터에서 막대를 읽는 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 5와 직접 그린 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/dirmoe_checks.py && python3 -I analysis/plot_figs.py
```

검산은 CPU에서 1초 안팎이고 메모리는 약 12 MB입니다(numpy, scipy, sympy, matplotlib 필요). `analysis/read_fig5.py`는 원문 PDF(`paper/paper.pdf`, arXiv v1)가 있어야 돕니다(pymupdf, pillow).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 인용한 외부 값(ReMoE의 표 2, 8, 11)은 해당 논문의 수치입니다. 표준 평가셋 크기(ARC-c 1,172 등)는 논문에 적혀 있지 않아 가정한 값입니다.
