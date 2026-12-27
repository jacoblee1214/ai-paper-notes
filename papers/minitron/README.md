# Minitron (arXiv:2407.14679, NeurIPS 2024 포스터) 분석 노트

*Compact Language Models via Pruning and Knowledge Distillation* (arXiv v2, 2024-11-04)를 설정표 재계산, "40배"·"16%"·"1.8배" 검산, 표본 오차 검정, 공개 구현 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2407.14679에서 받을 수 있습니다). 논문 그림은 네 장(도식과 그래프)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **학습·가지치기 재현은 이 분석에서 하지 않았습니다.** 15B 교사, 수십~백여 장의 A100급 GPU, 8T 규모 데이터가 필요합니다.
- **공식 저장소 `NVlabs/Minitron`에는 가지치기 코드가 없습니다.** 구현은 NVIDIA Model-Optimizer의 재구현이고 논문과 다른 점이 있습니다 (`analysis/04`).
- **통계 재분석은 문항별 결과가 공개되면 CPU로 수 초입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 네 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 주장 위치, 버전 차이, 한계 |
| `analysis/02_prior_work.md` | 선행 계보, 구성 요소의 출처, GitHub·자료 표 |
| `analysis/03_analysis.md` | 재계산, 비용 검산, 표본 오차 검정, 일관성 |
| `analysis/04_code_verification.md` | 논문 대 공개 구현 대조, 주장 검증 |
| `analysis/param_flops.py`, `analysis/table_check.py` | 설정표 재계산과 통계 검정 (numpy, scipy, 수 초) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 네 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 그림 네 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
cd analysis && python3 param_flops.py && python3 table_check.py && python3 plot_figures.py && cd ..
python3 report/crop_figures.py   # paper/paper.pdf가 있어야 함 (arXiv에서 받기)
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 확인). 원문 PDF에 저작권 표시는 없습니다.
- 논문 그림 네 장 (그림 2, 3, 4, 6)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2407.14679").
- 공식 저장소 `github.com/NVlabs/Minitron`에는 LICENSE가 없습니다. 읽은 구현 `NVIDIA/Model-Optimizer` (커밋 d6b941ee)는 Apache-2.0이며 이 저장소에는 코드를 넣지 않았고, 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
