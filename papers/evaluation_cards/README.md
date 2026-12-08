# Evaluation Cards (arXiv:2606.09809, NeurIPS 2026 E&D 스포트라이트) 분석 노트

*Evaluation Cards: An Interpretive Layer for AI Evaluation Reporting* (arXiv v2, 2026-06-09)을 논문 산술 검사, 저자가 공개한 카메라레디 데이터 스냅샷(2026-10-26)에서의 신호 재계산, 벤치마크 카드 한 건(MMLU-Pro)의 원 논문 대조, 공개 백엔드 코드 정적 대조로 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2606.09809에서 받을 수 있습니다). 모델 호출, 시뮬레이션, 코드 실행은 하지 않았습니다.

## 검증 결과 (요약)

- 헤드라인은 스냅샷과 정의에 따라 움직입니다. 재현성 공백 96.5% → 84.8%, 교차 출처 발산 51.9% → 20.5%, 한 기관만 보고 98.2% → 92.7% (본문 2026-06-04 대 카메라레디 2026-10-26). 본문 수치는 재현하지 못했습니다.
- 완결성 점수는 사실상 이진입니다(3/28 895개, 26/28 388개). 값이 null이 아니면 "Not specified"도 채움으로 셉니다.
- MMLU-Pro 카드는 26/28로 표시되지만 원 논문과 대조하면 필드 26개 중 3개가 틀립니다.
- 비교 묶음이 모델 변형을 접어 1B와 90B를 비교하고, 5% 문턱이 문항 수를 무시해 표시 묶음의 약 15%가 표집 오차 안입니다.
- 논문 본문에 오기와 불일치가 있습니다(인터뷰 10명 대 12명, 결과 수 101,843 대 101,955, 이름 해석 정확도가 n=200의 k/n이 아님 등).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 우리가 그린 그래프 세 장 포함) |
| `analysis/01_paper_analysis.md` | 논문 구조, 카드 세 층과 항목, 신호, 실증 근거의 규모, 판본 |
| `analysis/02_prior_work.md` | 계보, 선행 보고 틀과의 대조표, 공식 자료 표 |
| `analysis/03_analysis.md` | 산술 검사, 카메라레디 재계산, 완결성, 5% 문턱, 1자 대 3자, 모델 묶음, 적용 사례 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C11, 논문 식 대 공개 코드 차이 D1–D7 |
| `analysis/recompute_paper_arith.py`, `recompute_signals.py`, `*_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |

## 재실행

```bash
mkdir -p data/camera_ready
B=https://huggingface.co/datasets/evaleval/card_backend/resolve/main/paper/camera-ready-2026-10-26
for f in README.md manifest.json snapshot_meta.json headline.json fact_results.parquet benchmarks.parquet; do
  curl -sL -o data/camera_ready/$f $B/$f; done
python3 analysis/recompute_paper_arith.py     # numpy, scipy
python3 analysis/recompute_signals.py          # pandas, pyarrow
python3 analysis/plot_figures.py               # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY-SA 4.0으로 공개되어 있습니다(arXiv 라이선스 페이지 확인). 논문 그림은 넣지 않았고 우리가 그린 그래프 세 장만 있습니다.
- 데이터 `evaleval/card_backend`는 CC BY 4.0입니다. 이 폴더에는 데이터를 넣지 않았습니다.
- 백엔드 저장소(`github.com/evaleval/eval_cards_backend_pipeline`)에는 라이선스 파일이 없습니다. 코드를 복사하지 않았고 정적으로만 읽었습니다.
