# TRAIL: Trace Reasoning and Agentic Issue Localization (arXiv:2505.08638) 분석 노트

*TRAIL* (arXiv v3, 2025-06-23)을 공개 정답 주석 재집계, 공식 채점식 재구현과 자명한 예측기 채점, 표본 오차 상한과 Holm 검정, 공식 저장소 정적 대조로 분석한 자료입니다. 원문 PDF, 공식 코드, trace 원본은 넣지 않았고 논문 그림은 분류 도식(그림 1)과 차트(그림 3)만 넣었습니다(논문은 arXiv CC BY 4.0이고 원문에 회사 저작권 고지가 없음). 그래프 세 장은 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 호출은 하지 않았고 모델 출력이 공개되어 있지 않아 표 1은 재현할 수 없습니다.** 재계산은 공개 주석과 trace 크기·구조로 numpy, scipy만 쓰며 1초 안에 돕니다(최대 메모리 180 MB).
- 공식 평가 재현에는 LLM API(GAIA 117 trace만으로도 모델당 수천만 입력 토큰)가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 1, 3 포함) |
| `analysis/01_paper_analysis.md` | 문제, 분류 체계, 데이터 구성, 평가 설정, 주장 A1–A10, 한계 |
| `analysis/02_prior_work.md` | 계보, 분류 체계 대응표(MAST 등), 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 데이터 재집계, 라벨 위생, 일치도 산술, 지표와 자명한 예측기, 표 1 표본 오차, 길이 상관, 추론 강도 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조(D1–D10), 주장 검증(C1–C12) |
| `analysis/trail_stats.py`, `trail_stats_results.json` | 재계산 스크립트와 결과(trace별 크기·span 수·오류 수 포함) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장과 논문 그림 세 장 |

## 재실행

```bash
curl -sL https://arxiv.org/pdf/2505.08638v3 -o paper/paper.pdf
git clone https://github.com/patronus-ai/trail-benchmark repo   # 커밋 0ffbed9, trace 포함 약 206 MB
python3 -I analysis/trail_stats.py && python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 올라 있습니다. 논문 그림은 분류 도식과 차트만 넣었습니다.
- 공식 저장소 `github.com/patronus-ai/trail-benchmark` (MIT)와 데이터 `PatronusAI/TRAIL` (MIT)은 읽기만 했고 이 폴더에 넣지 않았으며 실행하지 않았습니다.
