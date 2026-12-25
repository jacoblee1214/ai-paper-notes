# Qwen3-VL Technical Report (arXiv:2511.21631, 기술 보고서) 분석 노트

*Qwen3-VL Technical Report* (Qwen Team, arXiv v2, 2025-11-27)를 구조·토큰·파라미터·계산량 산술, 표 2–12 재계산과 표본 오차 점검, Qwen2.5-VL 보고서와의 교차 비교, 공식 저장소와 transformers 구현의 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다 (arXiv:2511.21631에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **학습과 대규모 벤치마크 평가의 재현은 하지 않았습니다.** GPU 규모이고 가중치가 필요합니다.
- **산술, 표 재계산, 통계는 CPU에서 수 초입니다.** 코드는 정적으로만 읽었고 실행하지 않았으며 가중치와 데이터셋은 받지 않았습니다. 구조 설정(`config.json`)과 전처리 설정 값만 조회했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 판본, 방법, Qwen2.5-VL 대비 바뀐 요소와 절제 표, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 위치 인코딩 검산, 토큰·계산량, 파라미터, 표 11·12·2–10 점검, 주장 판정 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 (차이 D1–D12) |
| `analysis/arith.py`, `arith_results.json` | 주파수 배정, 토큰 규칙, 파라미터, FLOPs (numpy) |
| `analysis/parse_tables.py`, `tables_parsed.json` | 논문 텍스트에서 표 2–12 파싱 (`paper.txt` 필요) |
| `analysis/bench_stats.py`, `bench_results.json` | 표 재계산, 표본 오차, 교차 비교 (numpy, scipy) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 세 장 |

## 재실행

```bash
pip install numpy scipy matplotlib
curl -L -o paper.pdf https://arxiv.org/pdf/2511.21631v2 && pdftotext -layout paper.pdf paper.txt   # parse_tables.py용
python3 analysis/parse_tables.py paper.txt
python3 analysis/arith.py
python3 analysis/bench_stats.py
python3 analysis/plot_figures.py
```

`bench_stats.py`의 문항 수는 공개 벤치마크의 일반적으로 알려진 크기를 기억에 의존해 적은 가정이며 데이터셋을 받아 확인하지 않았습니다. Qwen2.5-VL의 값은 그 보고서(arXiv:2502.13923)의 표 3·5·8·9에서 옮겼습니다. 구조 값은 2026-12-25에 조회한 Hugging Face `config.json`이고 코드 규칙은 transformers main(2026-12-24)과 `QwenLM/Qwen3-VL`의 `qwen-vl-utils`를 읽어 다시 쓴 것입니다.

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스(nonexclusive-distrib/1.0)로 올라 있어 CC BY가 아닙니다. 그래서 논문 그림을 싣지 않았습니다. 원문 PDF에는 회사 저작권 문구가 없습니다.
- 공식 코드 `QwenLM/Qwen3-VL`과 transformers는 Apache-2.0이고 이 저장소에는 그 코드를 넣지 않았습니다. `arith.py`의 `smart_resize`와 영상 토큰 규칙은 `qwen-vl-utils`(Apache-2.0)를 읽고 직접 다시 쓴 것입니다.
- 이 노트의 문서와 스크립트는 직접 작성한 것입니다.
