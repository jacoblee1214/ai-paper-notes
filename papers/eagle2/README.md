# Eagle 2 (arXiv:2501.14818) 분석 노트

*Eagle 2: Building Post-Training Data Strategies from Scratch for Frontier Vision-Language Models* (arXiv v1, 2025-01-20)를 절제 표 5·6·7·N의 재계산과 표본 오차 점검, 토큰·파라미터·계산량 산술, 부록 데이터 표 합계 대조, 공식 코드와 HF 모델링 파일의 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다 (arXiv:2501.14818에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **학습과 대규모 벤치마크 평가의 재현은 하지 않았습니다.** GPU 규모(약 9,000 H100시간)이고 가중치와 데이터가 필요합니다.
- **표 재계산, 정규 근사 검정, 산술, 데이터 합계 대조는 CPU에서 수 초입니다.**
- 공식 코드는 정적으로만 읽었고 실행하지 않았으며 가중치와 데이터셋은 받지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험, 주장 표 |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 토큰·파라미터·계산량, 절제 단계 통계, 표 7 점검, 오염, 데이터 산술 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 (차이 D1–D9)와 주장 판정 (C1–C8) |
| `analysis/table_stats.py`, `table_results.json` | 표 5·6·7·N 재계산, 단계별 검정, 승·무·패 (표준 라이브러리) |
| `analysis/arith.py`, `arith_results.json` | 파라미터, 타일 토큰, 프리필 FLOPs, GPU 시간, 패킹 예 (표준 라이브러리) |
| `analysis/data_arith.py`, `data_results.json`, `data_rows.json` | 부록 표 B–J 합계 대조와 읽어 둔 157개 행 |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install matplotlib
python3 analysis/table_stats.py
python3 analysis/arith.py
python3 analysis/data_arith.py   # paper/paper.pdf가 없으면 data_rows.json을 읽음
python3 analysis/plot_figures.py
```

문항 수 일부는 Hugging Face datasets-server `size` API로 확인한 값(이 노트의 다른 분석에서 옮김)이고 TextVQA, MMBench v1.1, HallusionBench는 가정으로 표시했습니다. 정답 상관 ρ=0.6은 가정한 민감도 값입니다. 표의 수치는 논문 v1에서 옮긴 것입니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY-SA 4.0으로 올라 있으나 PDF에 NVIDIA 저작권 고지가 있어 논문 그림을 싣지 않았습니다.
- 공식 코드 `NVlabs/EAGLE`는 Apache-2.0이고 모델 가중치는 CC BY-NC 4.0 또는 NVIDIA 라이선스(비상업)입니다. 이 저장소에는 코드와 가중치를 넣지 않았고 설정 값과 함수 이름만 인용했습니다.
- `data_rows.json`은 논문 부록 표의 출처 이름과 표본 수를 옮긴 것입니다.
- 이 노트의 문서와 스크립트는 직접 작성한 것입니다.
