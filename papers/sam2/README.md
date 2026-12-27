# SAM 2: Segment Anything in Images and Videos (arXiv:2408.00714, ICLR 2025 구두) 분석 노트

*SAM 2* (arXiv v2, 2024-10-28)를 표 재계산, 영상 수 기반 표본 오차 추정, 파라미터·계산량 근사식, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2408.00714에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트·SA-V 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 표 재계산과 근사식은 표준 라이브러리로 수 초에 돕니다.
- **논문의 본 학습은 공개 자료로 재현되지 않습니다.** 내부 데이터(62.9K 영상)가 공개되지 않고 공개 학습 설정은 MOSE 미세조정 예제 하나입니다 (`analysis/04`).
- **DAVIS·MOSE·LVOS·YouTube-VOS의 영상 수는 논문에 없어 외부 지식(미확인)을 썼고, 표본 오차는 짝지음 차이의 표준편차를 가정한 근사입니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 없음) |
| `analysis/01_paper_analysis.md` | 문제, 모델, 데이터 엔진, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 후속 문헌, GitHub·자료 표 |
| `analysis/03_analysis.md` | 파라미터·계산량 근사식, 표 재계산, 표본 오차, 그림 5 판독 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 주장 검증, 학회 확인 |
| `analysis/verify_tables.py` | 표 재계산과 표본 오차 민감도 (표준 라이브러리만) |
| `analysis/arch_cost.py` | 파라미터, MAC, 메모리 근사식 (표준 라이브러리만) |
| `analysis/plot_figures.py` | 그래프 네 장 생성 (matplotlib) |
| `report/figures/` | 그래프 네 장 |

## 재실행

```bash
pip install matplotlib
cd analysis && python3 verify_tables.py && python3 arch_cost.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/facebookresearch/sam2` (Apache-2.0, 커밋 2b90b9f5ceec)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다.
- 가중치와 데이터셋(SA-V)은 받지 않았습니다.
