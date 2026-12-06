# Mr Dre (arXiv:2601.13217, ACL 2026) 분석 노트

*Beyond Single-shot Writing: Deep Research Agents are Unreliable at Multi-turn Report Revision*(arXiv v2, 43쪽)의 표 2·3·10·11을 전사해 반영률(Inc)과 파손률(Break)의 표본 오차, 설정 간 대비, 유의성 검정을 다시 계산하고, **그림 3·6·7의 값과 오차 막대를 PDF 벡터 좌표에서 읽어** 다회차 곡선을 재계산했습니다. 공식 코드(`BaleChen/Mr-Dre`, MIT)는 정적으로 읽어 논문과 대조했고 벤치마크 입력(`data/*.jsonl`)은 세어서 표 4와 대조했습니다. 공식 저장소에는 에이전트 출력·판정 파일이 없고 모델 호출, 실행, 설치는 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 `https://aclanthology.org/2026.acl-long.609/`(또는 arXiv:2601.13217)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표와 PDF 벡터에서 읽은 값이고 수 초(최대 RSS 14 MB) 안에 돕니다.
- **문항별 결과가 공개되어 있지 않습니다.** 짝지은 검정과 부트스트랩은 하지 못했고 표 11의 p 값에서 역산한 문항 SD 상한, 문항 단위 값이 [0,1]일 때의 분산 상한, 그림 오차 막대로 대신했습니다.
- **재현하려면** 저자의 결과 파일, 또는 에이전트 5개 실행(상용 API 포함)과 GPT-4.1-mini 판정이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 비교, 문제, 방법, 실험 구성, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 상수 기준과 설정 간 대비, 표본 오차, 유의성, 다회차, 고침, 판정자 검증, 데이터 점검 |
| `analysis/04_code_verification.md` | 공식 코드 대조 D1-D10 |
| `analysis/recompute.py`, `extract_fig3.py`, `extract_fig67_se.py`, `count_data.py`와 `*_results.json` | 재계산, 그림 값 읽기, 데이터 계수 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py    # fig3_results.json, fig67_se_results.json이 같은 폴더에 있어야 한다
# extract_fig3.py, extract_fig67_se.py는 원문 PDF(`../paper/paper.pdf`)와 pymupdf가 필요하다
# count_data.py는 공식 저장소 clone(`../repo/`)이 필요하다
python3 -I plot_figures.py
```

표의 입력은 `recompute.py` 안에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
