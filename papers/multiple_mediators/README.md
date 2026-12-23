# The Curse of Multiple Mediators (arXiv:2606.27510) 분석 노트

Vaidyanathan, Arbour, Mueller, Niekum, Jensen, *The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching* (NeurIPS 2026 스포트라이트)를 구현 모드로 분석한 노트입니다. 활성 패칭의 추정 대상이 NIE = PIE + INT로 갈린다는 식 (1)(명제 3.1), 곡률 표현과 상한(명제 3.2), 다중 성분 분해(정리 4.1)를 유도해 검산하고, 정확 분수 산술의 구조 인과 모형(AND, OR, 3중 AND, 노크아웃)과 고정 시드 6헤드 잔차 신경망(PyTorch, CPU, 학습 없음)으로 NIE, PIE, INT, xINT를 정확히 계산했으며 pytest 41개로 결정적 성질을 확인했습니다. 논문 원문 PDF와 논문 그림, 저자 코드는 넣지 않았습니다 (원문은 arXiv:2606.27510, 저자 코드는 github.com/sankaranv/mech-interp-mediation-analysis).

## 검증 결과 (요약)

- 식 (1), 명제 3.1, 정리 4.1은 맞습니다(분수 산술, 신경망 64개 부분집합 전부 잔차 2.4e-15). 정리 4.1은 임의의 집합 함수에 대한 뫼비우스 항등식입니다.
- 명제 3.2의 평균 헤시안 표현은 구적과 꼭짓점 차분이 2e-10 안에서 같고, 상한은 성립하지만 실제 |INT|보다 2.7–62배 큽니다. "거리에 선형"은 1차 근사입니다.
- AND는 PIE에서(0), OR는 NIE에서(0) 사라집니다. 성분을 묶어 패치해도 AND와 OR의 묶음 효과는 같습니다(1).
- 고정(clamped) 모형에서 INT_i = −Σ_{T∋i} xINT(T)이지만 하류를 다시 계산하는 활성 패칭에서는 성립하지 않습니다. 완전 아핀 모형에서도 층이 다른 두 성분의 xINT는 0이 아닙니다(경로 겹침).
- 표 1의 NIE = PIE + INT는 26개 헤드 전부 반올림 안이고 순위 주장도 표와 맞습니다. v1과 v2는 xINT 표의 부호가 모두 반대입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험(표·그림 번호), 한계, 판본 차이 v1–v2 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 게이트, 인쇄 수치 재계산, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C15, 공식 코드 대조 D1–D5 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 41개 (약 2초) |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄 수치 재계산과 토이 결과 (약 1.4초) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 한 장 |

## 재실행

```bash
pip install torch numpy scipy matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 41 passed
python3 recompute.py                           # recompute_results.json
python3 plot_figures.py                        # ../figures/own_interaction_and_gates.png
```

## 출처와 라이선스

- 논문: arXiv 2606.27510, CC BY 4.0(arXiv abs 페이지 확인). 이번 게시본의 그래프는 모두 우리가 그렸습니다.
- 학회: NeurIPS 2026 스포트라이트(neurips.cc/virtual/2026/poster/154497).
