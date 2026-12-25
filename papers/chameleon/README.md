# Chameleon (arXiv:2405.09818, 학회 표기 없음) 분석 노트

Chameleon Team(FAIR at Meta)의 주장 "이미지를 이산 토큰으로 바꿔 텍스트와 같은 어휘로 34B까지 학습하고, QK-norm·노름 재배치·z-loss·드롭아웃으로 안정화했으며, 혼합 모달 사람 평가에서 GPT-4V·Gemini 상대로 선호된다"를 논문 v2의 인쇄된 표, PDF 그림 벡터에서 읽은 곡선, 공식 저장소(`https://github.com/facebookresearch/chameleon`)의 추론 코드와 평가 프롬프트로 다시 확인했습니다. 모델 추론, 학습, 가중치·데이터 다운로드, 설치, API 호출은 하지 않았습니다.

## 요약

- 최종 레시피로 7B 약 643k, 34B 약 600k 단계를 발산 없이 학습한 것은 확인됩니다(그림 6a, 각 1회). 요소별 필요성은 그림에서 확인되지 않습니다. QK-norm 없는 7B 곡선은 약 120k 단계 이후 손실이 0.005에서 0.024로 서서히 벌어질 뿐이고 드롭아웃은 손실을 0.03 높이며, z-loss의 절제는 없습니다. 발산이 그려진 것은 34B 노름 재배치 없는 곡선(약 5.3k 단계) 하나입니다.
- 본문의 Gemini+ 대비 60.4%는 표 11 전체(58.8%)가 아니라 혼합 입력 부분집합 441개의 값입니다. GPT-4V+ 대비 51.6%는 구간 [49.1, 54.1]이 50을 포함하는 "대등"이고 혼합 입력에서는 47.3%입니다.
- 평가자 일치는 낮습니다(과제 충족의 전원 일치 43.6%, 상대 평가 28.6–35.4%, Fleiss κ 추정 0.14–0.31). 평가자 인원수는 논문에 없습니다.
- 표 6의 "Llama-2 70B 대비 5/8"은 맞지만 Holm 후 유의한 우위는 둘이고 학습 토큰이 4.6배 많은 비교입니다.
- 평가 프롬프트(1,048/441/607)는 논문과 일치하지만 응답과 학습 코드는 없습니다. 코드의 입력 이미지는 중앙 자르기이고 논문 SFT는 패딩입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과 위치, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보와 관련 연구 |
| `analysis/03_analysis.md` | 곡선 읽기, 산술, 사람 평가·안전·벤치마크 통계 점검 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1–D9, 주장 검증 C1–C18 |
| `analysis/*.py`, `analysis/*.json` | 곡선 읽기, 재계산, 그래프, 결과 |
| `report/crop_figures.py`, `report/figures/` | 논문 그림 4장(차트)을 자르는 스크립트와 그림 |

## 재실행

```bash
# PyMuPDF, numpy, scipy, matplotlib, Pillow 필요. 원문 PDF는 직접 받으세요.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p paper && curl -L https://arxiv.org/pdf/2405.09818v2 -o paper/paper.pdf
python3 -I analysis/figure_extract.py       # 그림 5·6 곡선 읽기 -> figure_curves.json
python3 -I analysis/stability_curves.py     # 안정화 점검
python3 -I analysis/figure10_extract.py     # 그림 9a·10 막대 읽기
python3 -I analysis/eval_check.py           # 표 4·5·6·7·9–14, 산술
python3 -I analysis/plot_figures.py         # 그래프 4장
```

`analysis/prompts_check.py`는 공식 저장소를 `repo/`에 얕게 받아야 하고(Chameleon Research License, 이 폴더에는 코드와 프롬프트 파일을 넣지 않았습니다) 결과는 `prompts_results.json`에 있습니다. `eval_check.py`의 표 값은 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. 곡선 값은 그림에서 읽은 것이라 논문의 원 로그가 아니고, 텍스트 벤치마크의 분할 크기와 Fleiss κ의 주변 분포는 가정입니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 PDF에 저작권 고지가 없어 차트인 그림 5·6·9·10을 출처 표기(© Chameleon Team, arXiv:2405.09818)와 함께 넣었습니다. 사진·생성 이미지·모델 출력·프롬프트 예시가 든 그림은 넣지 않았습니다. 나머지 그림과 결과 JSON은 인쇄값과 읽은 곡선에서 우리가 계산·작성한 것입니다. 공식 코드, 평가 프롬프트 파일, 원문 PDF는 넣지 않았습니다.
