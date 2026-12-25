# LLaVA-OneVision (arXiv:2408.03326, TMLR 2025) 분석 노트

*LLaVA-OneVision: Easy Visual Task Transfer* (arXiv v3, 2024-10-26)를 시각 토큰·파라미터·계산량 산술, 데이터 수량 정합, 표 2–5 재계산과 통계 점검, 공식 코드(LLaVA-NeXT)와 평가 도구(lmms-eval)의 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다 (arXiv:2408.03326에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **학습과 대규모 벤치마크 평가의 재현은 하지 않았습니다.** GPU 규모이고 가중치가 필요합니다.
- **토큰 수, 파라미터, 계산량, 표 재계산, 통계 산술은 CPU에서 수 초입니다.**
- 공식 코드는 정적으로만 읽었고 실행하지 않았으며 가중치와 데이터셋은 받지 않았습니다. 구조 설정(`config.json`)과 공개 데이터의 구성별 행 수(datasets-server `size` API)만 조회했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 방법, 실험, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 토큰·파라미터·계산량, SI 대 OV 통계, 표 정합, 평가 설정, 데이터 산술 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 (차이 D1–D9)와 주장 판정 (C1–C7) |
| `analysis/token_arith.py`, `token_results.json` | AnyRes 코드 규칙, 영상 토큰, 파라미터, FLOPs (표준 라이브러리) |
| `analysis/data_arith.py`, `data_results.json` | 표 16, 그림 5, 공개 yaml 표본 수 추정 |
| `analysis/bench_stats.py`, `bench_results.json` | 표 2–5 재계산, SI 대 OV, MDE |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install numpy matplotlib
python3 analysis/token_arith.py
python3 analysis/data_arith.py   # 공식 저장소의 yaml이 없으면 그 부분만 건너뜀
python3 analysis/bench_stats.py
python3 analysis/plot_figures.py
```

`bench_stats.py`의 문항 수 일부는 Hugging Face datasets-server `size` API(2026-12-25)로 확인했고 나머지는 가정으로 표시했습니다. 표의 수치는 논문 v3에서 옮긴 것입니다. lmms-eval 과제 설정은 2026-12-16 시점 기본값이며 논문 시점과 같다는 보장이 없습니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY-NC-ND 4.0으로 올라 있어 논문 그림을 싣지 않았습니다.
- 공식 코드 `LLaVA-VL/LLaVA-NeXT`는 Apache-2.0이고 이 저장소에는 코드를 넣지 않았습니다. lmms-eval은 별도 고지 라이선스이며 설정 값만 인용했습니다.
- 이 노트의 문서와 스크립트는 직접 작성한 것입니다.
