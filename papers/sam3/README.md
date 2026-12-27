# SAM 3: Segment Anything with Concepts (arXiv:2511.16719, ICLR 2026 포스터) 분석 노트

*SAM 3* (arXiv v2, 2026-03-28)를 지표 검산, 표 재계산, 데이터 엔진 산술, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2511.16719에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트와 SA-Co 벤치마크 다운로드(둘 다 Hugging Face 수동 승인제), 공식 코드 실행은 이 분석에서 하지 않았습니다.** 표 재계산은 표준 라이브러리로 수 초에 돕니다.
- **논문의 본 학습과 데이터 엔진은 공개 자료로 재현되지 않습니다.** 공식 저장소에 SA-Co 학습 설정, 데이터 엔진, AI 검증자가 없습니다 (`analysis/04`).
- **벤치마크 NP·영상 단위 결과가 없어 표본 오차는 표의 주변값과 가정(영상 수, 검증 평가 항목 수)으로 계산했고 해당 값은 가정으로 표시했습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 모델, 데이터 엔진, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 대안, 구성 요소 출처, 자료 표 |
| `analysis/03_analysis.md` | 지표 검산, 벤치마크 규모, 데이터 엔진 산술, AI 검증자, 결과 표 점검 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 주장 검증, 학회 확인 |
| `analysis/verify_tables.py` | 표 재계산과 민감도 (표준 라이브러리만) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/figures/` | 그래프 네 장 |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 verify_tables.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/facebookresearch/sam3` (SAM License, 커밋 31cb7e6)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다.
