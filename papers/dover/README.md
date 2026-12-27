# DoVer (arXiv:2512.06749, ICLR 2026 포스터) 분석 노트

*DoVer: Intervention-Driven Auto Debugging for LLM Multi-Agent Systems*를 논문 표·부록 표 재계산, 개입 없는 재실행 기준선과의 대비, 라벨 불확실성 감사 재계산, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다. 그림 2(도식)는 논문이 CC BY 4.0이라 출처를 밝혀 실었습니다.

## 재현 가능성

- 모델은 호출하지 않았고 코드도 실행하지 않았습니다. 재계산은 논문 표와 부록 표 7의 값을 옮겨 적은 것에만 의존합니다(저자가 시도별 결과를 공개하지 않았습니다).
- 논문 PDF와 공식 코드는 이 폴더에 넣지 않았습니다. 아래 명령으로 받으면 `analysis/table7_check.py`가 부록 표 7을 파싱하고 공개된 Who&When 사본과 대조합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 파이프라인, 지표, 실험, 주장과 근거 대응 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 1–7 재계산, 개입 없는 재실행 기준선, 라벨 불확실성 감사, 통계 검정 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조(D1–D9) |
| `analysis/recompute_tables.py` | 표 1–5 재계산, Wilson·Fisher·Holm, 기준선 산식 |
| `analysis/table7_check.py` | 표 7 옮겨 적기와 재계산, 공개 사본 대조 |
| `analysis/plot_figures.py` | 그래프 세 장(matplotlib) |

## 재실행

```bash
mkdir -p paper && curl -L -o paper/paper.pdf https://arxiv.org/pdf/2512.06749v3 && pdftotext -layout paper/paper.pdf paper/paper.txt
git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/ACV.git repo && git -C repo sparse-checkout set misc/DoVer
python3 -I analysis/recompute_tables.py
python3 -I analysis/table7_check.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다(abs 페이지 확인, 2026-12-04). 원문 PDF에 회사 저작권 고지는 없었습니다. 그림 2만 원문에서 잘라 실었고 나머지 그래프는 우리가 그렸습니다.
- 공식 코드(microsoft/ACV, MIT)는 정적으로만 읽었고 이 폴더에 넣지 않았습니다.
