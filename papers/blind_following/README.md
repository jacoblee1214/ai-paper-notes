# Beyond Blind Following (ACL Anthology:2026.eacl-long.310) 분석 노트

*Beyond Blind Following: Evaluating Robustness of LLM Agents under Imperfect Guidance*(Fu 외, EACL 2026)의 인쇄된 표를 가지고 표 간 정합, 형식을 맞춘 항해 비교, 충실도 수준 간 검정(Welch t + Holm), 안내 없음 바닥과의 비교, 웹 표의 Wilson·Fisher·Holm, Reflexion·P&S 해석을 다시 한 자료입니다. 저자의 코드와 데이터는 2026-12-06 현재 확인되지 않아 인쇄된 표 전사만 썼습니다. 논문 그림은 저자가 그린 차트 두 장(그림 4, 5, CC BY 4.0)만 넣었고 나머지 그래프는 우리가 다시 그렸습니다. 원문은 https://aclanthology.org/2026.eacl-long.310/ 에서 받을 수 있습니다. 같은 이름의 에이전트 환각 벤치마크 MIRAGE-Bench(arXiv:2507.21017)와는 다른 논문입니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 논문에 인쇄된 표의 전사값(`analysis/table_data.py`)이고 스크립트는 수 초 안에 돕니다(SciPy, 그래프는 matplotlib, 논문 차트 자르기는 PyMuPDF와 Pillow).
- **재현하려면** 공식 코드(미공개)와 5개 모델 x 28조건 x 100과제 호출, 웹 GPT-4o 호출이 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 조작·팔·매칭, 결과, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 형식 맞춘 비교, 충실도 수준 간 검정, 안내 없음 바닥, 웹 검정, 짝 비교 판정 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14, 논문 내부 불일치 I1-I8 |
| `analysis/table_data.py` | 표 전사 |
| `analysis/recount_tables.py`, `stats_checks.py`와 `*_results.json` | 재계산과 통계 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장과 논문 차트 두 장 |
| `report/crop_figures.py` | 논문 PDF에서 차트를 잘라내는 스크립트(PDF는 따로 받아 `paper/paper.pdf`에 둠) |

## 재실행

```bash
mkdir -p paper
curl -sL https://aclanthology.org/2026.eacl-long.310.pdf -o paper/paper.pdf
cd analysis
python3 -I recount_tables.py && python3 -I stats_checks.py && python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 논문 Anthology 판의 표와 대조해 쓰세요.

## 출처와 라이선스

논문은 ACL Anthology 사이트 안내에 따라 CC BY 4.0입니다. PDF에 저자 소속 회사의 저작권 고지는 없습니다. 이 폴더에는 저자가 그린 차트 두 장(그림 4, 5)과 우리가 다시 그린 그래프, 재계산 결과만 넣었고 제3자 게임 아트가 든 그림은 넣지 않았습니다.
