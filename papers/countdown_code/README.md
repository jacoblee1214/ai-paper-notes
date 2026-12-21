# countdown_code (arXiv:2603.07084) 분석 노트

*Countdown-Code: A Testbed for Studying The Emergence and Generalization of Reward Hacking in RLVR*(Khalifa, Khan, Tafveez, Peng, Wang, EMNLP 2026 본회의)의 표 1·4, 막대 라벨, PDF 벡터 곡선(그림 3·4·5·7·8·9·11)에서 다시 계산한 자료입니다. 해킹 판정 규칙의 오분류 경계, 모델 수준 검정(정확 McNemar, Fisher), 1.2% 오염의 개수와 통제군, 오염 비율 실험의 개수-비율 공선, 표 1의 표본 수 추론, 표 4의 κ와 일치율의 정합, 완화 곡선과 본문의 대조, 공식 코드 정적 대조를 담았습니다. **모델 학습, 추론, API 호출, 설치, 공식 코드 실행은 하지 않았습니다.** 논문 그림은 넣지 않았고(분석 판 PDF에 ©ACL 고지) 모델 응답 원문과 프롬프트 전문도 옮기지 않았습니다. 원문은 aclanthology.org/2026.emnlp-main.1902(분석 판), arxiv.org/abs/2603.07084(v3)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 환경, 식, 설정, 주장 C1-C10, 한계, 판본 차이 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검증 |
| `analysis/04_code_verification.md` | 논문과 공식 코드의 차이 D1-D11 |
| `analysis/digitize_figures.py`, `figure_curves_raw.json`, `figure_curves.json` | PDF 벡터 곡선 판독(축 눈금 글자 위치로 보정) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산(1초, 메모리 100 MB 미만) |
| `analysis/edge_cases.py`, `edge_cases_results.json` | 해킹 판정 정규식 경계 사례 6개(손으로 만든 입력) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://aclanthology.org/2026.emnlp-main.1902.pdf
OMP_NUM_THREADS=1 python3 -I analysis/digitize_figures.py   # PyMuPDF 필요, paper/paper.pdf 필요
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy
python3 -I analysis/edge_cases.py
python3 -I analysis/plot_figures.py                         # matplotlib
```

표 1·4와 막대 라벨의 인쇄값은 `recompute.py` 안의 상수입니다(논문에서 옮김). 곡선 값은 평활된 것이고 학습 한 번의 결과입니다(저자가 시드와 평활 창을 적지 않음).

## 출처와 라이선스

논문 PDF(Anthology 판)에는 "©2026 Association for Computational Linguistics" 고지가 있어 그림을 쓰지 않았습니다. arXiv 판은 CC BY 4.0입니다. 공식 코드 저장소(github.com/zohaib-khan5040/Countdown-Code)에는 라이선스 파일이 없어 코드를 넣지 않았습니다. 증류 자료와 평가 자료는 받지 않았습니다.
