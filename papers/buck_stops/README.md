# Finding Where the Buck Stops (DoCtOR, arXiv:2608.28264, EMNLP 2026) 분석 노트

*Finding Where the Buck Stops: An Automated Failure Attribution-Based Reflection Framework for Multi-Agent Collaboration*(Anthology 판, 2026.emnlp-main.335)의 표 1을 옮겨 적어 산술·표본 오차·단순 규칙 기준선과의 비교를 하고, 그림 3·4·6·7의 곡선을 읽어 시행 4 값의 짝지은 검정 가능 범위와 절제 효과를 계산한 자료입니다. 논문은 arXiv CC BY-NC-ND 4.0이고 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 그렸습니다(논문은 arXiv:2608.28264 또는 aclanthology.org/2026.emnlp-main.335에서 받을 수 있습니다).

## 구현 가능성 (요약)

- **모델 호출, 학습, 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 표 1과 그림에서 눈으로 읽은 값(±1과제)이고 표준 라이브러리로 수 초(최대 RSS 약 11 MB) 안에 돕니다.
- **공식 코드, 결과 파일, 논문이 구축한 데이터가 공개되어 있지 않아** 과제 단위 재계산과 코드 대조는 하지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-11), 데이터와 평가, 결과, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 1 산술·표본 오차, 상수 귀인 기준선, 그림 값 재계산, 절제 효과, 귀인-수리 분리 판정 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
# 재계산(수 초)과 그래프(matplotlib)
python3 -I analysis/recompute.py
(cd analysis && python3 -I plot_figures.py)
```

`recompute.py`는 `analysis/recompute_results.json`을 씁니다.

## 출처와 라이선스

- 논문은 arXiv CC BY-NC-ND 4.0(Anthology 페이지는 CC BY 4.0이나 PDF에 ACL 저작권 고지)이며 이 폴더에는 우리가 그린 그래프만 넣었습니다.
