# Self-Programmed Execution (arXiv:2605.06898, NeurIPS 2026 구두) 분석 노트

*Self-Programmed Execution*(arXiv v3)은 에이전트의 턴 전이와 종료를 하네스가 아니라 모델이 쓴 프로그램이 정하게 하는 구조(SPE)와 그 구현인 Lisp 방언 Spell을 제안하고, 학습되지 않은 기존 모델로 Terminal-Bench, SWE-bench Lite, LongBench v2, AppWorld에서 Codex CLI, mini-swe-agent, Claude Code와 비교합니다. 논문의 표와 공개 파일(AppWorld 문항별 표, 가지치기 추적 지표)로 합계, 비율, 짝 검정(불일치 쌍 복원, Holm, 불일치율 민감도), 비용·토큰 회계를 다시 계산했고, 공식 런타임(v0.1.0, 커밋 a3ce161)과 벤치마크 하네스(paper 브랜치, 커밋 9de3610)를 정적으로 읽어 논문과 대조했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2605.06898에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 공개 파일 두 개이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **TB·SWE-Lite·LongBench의 문항별 결과가 공개되어 있지 않아** 짝지은 검정은 논문 보고값에서 복원하거나 불일치율을 가정한 민감도로 대신했습니다.
- **재현하려면** 상용 모델 API(OpenAI, Anthropic, Fireworks), Docker, 공식 SWE-bench 이미지(수십 GB), Clojure 런타임이 필요합니다. 논문의 AppWorld 한 벤치마크만 약 $44입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 형식화, Spell, 오류 처리, 실험, 한계, 주장 C1-C11, v1 대 v3 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 토큰·비용 회계, 표본 오차와 Holm, 공정성 비교, 종료와 실패 처리, 바닥, 게임, AppWorld 대조 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D10, 주장 검증 C1-C11, 내부 불일치 I1-I4, 질문 Q1-Q9 |
| `analysis/table_data.py`, `recount_tables.py`, `significance_check.py`, `appworld_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper data
curl -sL https://arxiv.org/pdf/2605.06898v3 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
# 공개 파일(저장소에 라이선스 파일이 없어 이 폴더에는 복사하지 않음)
git clone --depth 1 --branch paper https://github.com/lukejoconnor/spell-benchmarking.git /tmp/spell-bench
mkdir -p data && cp -r /tmp/spell-bench/paper-repro data/paper-repro
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py && python3 -I appworld_check.py
python3 -I plot_figures.py    # matplotlib
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs)이고 런타임은 MIT입니다. 벤치마크 하네스 저장소에는 라이선스 파일이 없어 그 저장소의 파일은 복사하지 않았습니다(위 재실행 명령으로 받으세요). 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
