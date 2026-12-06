# How Coding Agents Fail Their Users (arXiv:2605.29442, EMNLP 2026) 분석 노트

*How Coding Agents Fail Their Users: A Large-Scale Analysis of Developer-Agent Misalignment in 20,574 Real-World Sessions*(Anthology 판, 2026.emnlp-main.1011)의 표 3·4와 lift를 저자가 공개한 라벨 파일(MIT, 대화 원문 없음)로 다시 세고, 저장소 군집 부트스트랩과 Holm으로 구간과 비교를 점검한 자료입니다. 논문은 Anthology PDF에 ACL 저작권 표기가 있고 부록에 실제 사용자 발화가 있어 논문 그림과 원문 PDF는 넣지 않았고, 그래프는 모두 우리가 공개 라벨에서 그렸습니다(논문은 arXiv:2605.29442 또는 aclanthology.org/2026.emnlp-main.1011에서 받을 수 있습니다). **이 폴더에는 실제 사용자 발화나 코드가 없습니다.**

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 저자 복제 패키지의 `data/core` 라벨·메타데이터 3개 파일(합 37 MB)이고 수 초(최대 RSS 약 250 MB) 안에 돕니다.
- **사람 평가 라벨, 검정 p값, 민감도 분석은 공개되지 않아** 논문 표의 산술만 점검했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판 비교, 문제, 방법, 결과, 주장, 자료 출처·표집 판정 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 저장소 군집 구간, IDE 대 CLI, 세션 길이, 사람 평가 점검, 지속성, 시간 추세, 자기 보고 상세 |
| `analysis/04_code_verification.md` | 논문 대 복제 패키지 대조 D1-D7, 주장 검증 C1-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 저자 라벨 파일(MIT, 합 37 MB, 대화 원문 없음) 받기
mkdir -p data && for f in annotated_misalignments validated_misalignments session_mapping; do
  gh api repos/ND-SaNDwichLAB/coding-agent-misalignment/contents/data/core/$f.json     -H "Accept: application/vnd.github.raw" > data/$f.json; done
# 계산(수 초): numpy, scipy 필요
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
(cd analysis && python3 -I plot_figures.py)          # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0, ACL Anthology에서 CC BY 4.0(PDF에 ACL 저작권 표기)입니다. 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 복제 패키지 `ND-SaNDwichLAB/coding-agent-misalignment`는 MIT입니다(커밋 c887cc9). 이 폴더에는 그 데이터 파일을 다시 올리지 않았습니다.
