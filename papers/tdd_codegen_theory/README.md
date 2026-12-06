# A Theoretical Analysis of Test-Driven Code Generation (arXiv:2602.06098, NeurIPS 2026 스포트라이트) 분석 노트

arXiv v4(2026-10-16)를 모델 호출 없이 검증한 자료입니다. 선택(MBR-Exec, CodeT, MaxPass)과 역프롬프트(Thompson 표집) 정리의 검산, 인쇄된 표 재계산, 그리고 합성 분포에서 닫힌 식과 시뮬레이션을 대조하는 최소 구현을 담았습니다.

## 구현 가능성 (요약)

- **공식 코드는 Apache-2.0으로 공개되어 있으나(github.com/IBM/theory-of-coding-agents) 결과 파일이 없습니다.** 코드는 정적으로만 읽었고 실행하지 않았습니다.
- **최소 구현과 시험은 CPU에서 수 초에 돕니다** (numpy, pytest 178개).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 판 비교, 모형과 정리, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 정리 검산, 표 재계산, 최소 구현 결과 |
| `analysis/04_claim_verification.md` | 주장 검증 (C1-C10) |
| `analysis/minimal_impl.py` | 유사도·SNR·편향, MaxPass 선택의 정확식, 합의 선택, Thompson 장난감 |
| `analysis/test_minimal_impl.py` | pytest 178개 |
| `analysis/recompute_results.py`, `recompute_results.json` | 표 재계산 |
| `analysis/plot_figures.py`, `crop_figures.py` | 그래프, 논문 그림 자르기 |
| `report/figures/` | 우리 그래프 3장과 논문 그림 2장(© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pytest
mkdir -p paper
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2602.06098v4
python3 -I analysis/minimal_impl.py
python3 -I analysis/recompute_results.py
python3 -I analysis/plot_figures.py
python3 -I analysis/crop_figures.py
python3 -m pytest analysis -q
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(arXiv abs 페이지 확인). 원문 PDF에 회사 저작권 고지는 없습니다.
- 논문 그림 두 장(그림 3, 5)은 저작자 표기와 함께 실었습니다("© 저자, CC BY 4.0, 출처 arXiv:2602.06098").
- 모델 가중치와 데이터는 받지 않았습니다.
