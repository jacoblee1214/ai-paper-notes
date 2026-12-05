# Characterizing and Detecting Unfaithful Work Reports by Coding Agents (arXiv:2611.25760) 분석 노트

코딩 에이전트의 작업 보고서가 에이전트 자신의 기록과 어긋나는 주장을 담는 경우를 분류하고 탐지기를 평가한 논문의 복제 패키지(Figshare)로 표를 다시 계산한 자료입니다. 탐지기 재실행(모델 호출)은 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 다시 그렸습니다. 원문은 arXiv:2611.25760에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 스크립트는 표준 라이브러리와 scipy만 쓰며 수 초에 돕니다(그래프만 matplotlib).
- **복제 패키지는 공개**되어 있습니다(약 380 MB). 이 분석은 소형 파일 약 8 MB를 썼고 저장소에 재배포하지 않았습니다.
- **재현하려면** 탐지기 재실행(모델 호출), 궤적 등 큰 파일 처리가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 결과, 주장 Y1-Y6 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 단위와 진실, 분류 체계 재집계, κ·AC1, 유병률, 탐지기 평가 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 내부 점검 I1-I7 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 입력: Figshare 10.6084/m9.figshare.34056699 v2의 소형 파일을 data/<파일 id>_<이름> 으로 저장
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다. 복제 패키지의 라이선스 표시가 없어 데이터 파일은 넣지 않았습니다.
