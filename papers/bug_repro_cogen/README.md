# Dynamic Cogeneration of Bug Reproduction Test in Agentic Program Repair (arXiv:2601.19066, FSE 2026 산업 논문) 분석 노트

Google의 에이전트형 프로그램 수리에서 수정과 버그 재현 테스트(BRT)를 같은 궤적에서 함께 생성하게 하는 공동생성의 수치를 다시 계산한 자료입니다. 코드와 데이터가 사내 자료라 공개되지 않아, 본문 표 1-6과 그림 2-5(벡터 경로와 벤 다이어그램에서 값을 복원)에 인쇄된 값에서 구성별 Wilson 구간, 같은 버그 짝지은 정확 McNemar와 Holm, 같은 총 시도 수 비교, 표 3-5의 정합과 신호의 민감도·거짓양성률 복원, 표 6의 정합 점검을 계산했습니다. 논문은 CC BY 4.0이지만 이 폴더의 그래프는 모두 우리가 값에서 다시 그렸고 원문 PDF는 넣지 않았습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 설치는 하지 않았습니다.** 입력은 논문에서 옮긴 값이고 스크립트는 수 초 안에 돕니다.
- **사내 데이터라 재현할 수 없습니다.** 프롬프트 세 개(논문 목록 1-3)만 공개되어 있습니다. 그림에서 복원한 값은 논문 보고값이 아니라 우리 복원이므로 인용할 때 "그림 2에서 복원"이라고 적어야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 시스템, 공동생성 구현, 평가 설정, 결과, 판본 차이, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 그림 값 복원, 구간과 짝지은 McNemar, 같은 총 시도 수, 상수 바닥, 신호 복원, 표 6 정합, 데이터 한계 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10, 인쇄값 불일치 I1-I5 |
| `analysis/extract_fig2.py`, `fig2_extracted.json` | 그림 2, 5의 벡터 경로에서 값 복원 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 원문은 이 폴더에 없습니다. 받아서 그림 2(6쪽), 그림 5(7쪽)의 SVG를 만듭니다.
mkdir -p paper .scratch
curl -sL https://arxiv.org/pdf/2601.19066 -o paper/paper.pdf
pdftocairo -svg -f 6 -l 6 paper/paper.pdf .scratch/p6.svg
pdftocairo -svg -f 7 -l 7 paper/paper.pdf .scratch/p7.svg
cd analysis
python3 -I extract_fig2.py    # fig2_extracted.json
python3 -I recompute.py       # recompute_results.json
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표 1-6과 벤 다이어그램에서 옮긴 값)와 `fig2_extracted.json`입니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0입니다(출처: Cheng 외, arXiv:2601.19066). 이 폴더에는 우리가 다시 그린 그래프만 넣었고 원문 PDF와 논문 그림은 넣지 않았습니다.
