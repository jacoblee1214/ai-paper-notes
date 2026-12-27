# Fantastic Pretraining Optimizers (arXiv:2509.02046, ICLR 2026 포스터) 분석 노트

*Fantastic Pretraining Optimizers and Where to Find Them* (arXiv v3, 2026-10-25)을 부록 표 재계산, 손실 잡음 전파, 스케일링 법칙 재적합, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2509.02046에서 받을 수 있습니다). 논문 그림은 세 장(그림 1, 3, 5)만 넣었고 출처를 적었습니다.

## 요약

- 크기가 커질수록 행렬 기반 옵티마이저의 속도 향상이 줄어드는 추세는 재현됩니다 (8x, Muon 1.41, 1.26, 1.24, 1.10: 130M, 300M, 520M, 1.2B).
- 시드 반복이 없어서 1.2B의 1.1배는 손실 잡음 0.002에서 0.98–1.25이고, 8x 이상의 Soap·Kron 역전(1위와의 차이 0.001)과 7B 외삽은 잡음 안입니다.
- 코드는 Muon·Scion만 선형 일정을 쓰고, 1.2B는 단일 외삽 설정이며, 표 28·29에 부록 표·코드와 맞지 않는 값이 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 세 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장 C1–C13과 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 부록 G의 주장별 원인, Muon 보고서와의 비교, 관련 논문 |
| `analysis/03_analysis.md` | 표 재계산 V1–V13 |
| `analysis/04_code_verification.md` | 공식 코드 대조 D1–D11 |
| `analysis/parse_tables.py`, `export_repo_results.py` | 논문 부록 표와 공식 코드 결과 파일을 JSON으로 |
| `analysis/recompute.py` | 속도 향상, 잡음 전파, 크기 추세, 순위, 스케일링 법칙, 튜닝 예산 (numpy, scipy, 수 초) |
| `analysis/noise_proxy.py`, `table5_check.py` | 손실 잡음 근사, 표 5 평균 재계산 |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 세 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 그림 세 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf
# parse_tables.py는 paper/paper.txt(arXiv PDF의 pdftotext -layout 결과)가 필요하고,
# export_repo_results.py와 noise_proxy.py는 marin 저장소의 sparse checkout(experiments/optimizer_sweep/)이 필요합니다.
python3 analysis/recompute.py      # 같은 폴더의 parsed_tables.json, repo_results.json을 읽습니다
python3 analysis/plot_figures.py
python3 analysis/table5_check.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 페이지 확인). 원문 PDF에 저작권 표시는 찾지 못했습니다.
- 논문 그림 세 장 (그림 1, 3, 5)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2509.02046"). 모두 저작자가 그린 그래프입니다.
- 공식 코드는 `github.com/marin-community/marin` PR #1293의 병합 커밋 `f464fee2b6b8`(`experiments/optimizer_sweep/`)과 `github.com/stanford-crfm/levanter` PR #955이며 둘 다 Apache-2.0입니다. 이 저장소에는 코드를 넣지 않았고, 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
