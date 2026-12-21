# The Dead Salmons of AI Interpretability (arXiv:2512.18792, NeurIPS 2026 구두, 포지션 트랙) 분석 노트

Méloux, Dirupo, Portet, Peyrard의 포지션 논문(arXiv v2, 2026-11-23)이 말하는 "무작위로 초기화한 네트워크에서도 해석 방법이 그럴듯한 설명을 낸다"와 "해석을 통계·인과 추론으로 다루자"를 주장별로 검증한 자료입니다. 표와 코드가 없는 논문이라 (1) 논문의 식과 명제를 결정적으로 검산하고(몬테카를로 p값의 크기와 해상도, 다중 비교와 널 추출 수의 관계, 부록 B 두 경로 예시의 sympy 전수 계산, 회전 널), (2) 인용한 무작위 네트워크 사례가 인용 논문 본문에 있는지 대조하고, (3) 제안 절차의 구체성을 정리했습니다. **모델 실행, 학습, 합성 몬테카를로, 가중치·데이터 다운로드, API 호출은 하지 않았습니다.** 논문 PDF와 그림은 넣지 않았습니다(arxiv.org/abs/2512.18792에서 받을 수 있습니다).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제와 입장, 방법, 실험, 주장 C1-C12, v1과 v2의 차이 |
| `analysis/02_prior_work.md` | 계보, 이 논문이 새로 한 것과 아닌 것, 이웃 분석과의 관계 |
| `analysis/03_analysis.md` | 식 (2) 검산, 다중 비교와 B, 그림 1 산술, 인용 사례 대조, 회전 널, 부록 B 전수 계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 재현 제안 |
| `analysis/recompute.py`, `recompute_results.json` | 결정적 검산 S1-S6 (numpy, scipy, sympy, 수 초) |
| `analysis/digitize_fig1.py`, `fig1_cells.json` | 그림 1(A) 래스터에서 칠해진 셀 수 세기 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 두 장 |

## 재실행

```bash
pip install numpy scipy sympy matplotlib pillow
curl -L https://arxiv.org/pdf/2512.18792v2 -o paper/paper.pdf
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

`digitize_fig1.py`는 논문 PDF에서 그림 1을 잘라 낸 이미지(`report/figures/paper_fig1.png`)가 있어야 하는데 이 저장소에는 논문 그림을 넣지 않았으므로, 같은 결과(240셀 중 35셀, 격자 12 x 20 가정)는 `fig1_cells.json`에 들어 있습니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있고(arXiv 라이선스 페이지 확인) 분석 판 PDF에 저작권 고지가 없습니다. 이 저장소에는 논문 그림을 넣지 않았습니다.
- 공식 코드와 데이터는 없습니다. 인용 논문(Adebayo 외, Heap 외, Sutter 외 등)은 arXiv 초록과 본문을 읽어 대조했을 뿐 코드를 실행하지 않았습니다.
