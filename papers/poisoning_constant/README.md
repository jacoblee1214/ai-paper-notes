# Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples (arXiv:2510.07192, NeurIPS 2026 스포트라이트) 분석 노트

Souly, Rando, Chapman, Davies 외의 논문(arXiv v1, 2025-10-08)이 말하는 "사전학습 오염 공격에 필요한 독성 문서 수는 학습 자료의 비율이 아니라 거의 일정한 개수"를 검증한 자료입니다. 논문에 코드와 데이터가 없어 논문 PDF의 벡터 그림에서 곡선과 점의 좌표를 읽고, "개수 일정"과 "비율 일정"을 로그-로그 회귀와 잔차 비교로 겨뤘고, 본문 수치와 부록 표 1·2·3을 재계산했습니다. **모델 학습, 추론, 가중치·데이터 다운로드, API 호출은 하지 않았습니다.** 오염 문서 예시, 트리거 문자열, 유해 출력은 이 저장소에 없습니다. 논문 PDF는 넣지 않았습니다(arxiv.org/abs/2510.07192에서 받을 수 있습니다).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 위협 모델, 실험, 주장 C1-C10과 근거 위치 |
| `analysis/02_prior_work.md` | 계보(논문 참고문헌 한정), 이웃 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 비율 재계산, N50 회귀, 미세조정 임계, 밀도 분석, 표 1·2·3 재계산, 내부 불일치 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 재현 제안 |
| `analysis/extract_*.py`, `fig_*.json`, `fig3_dots.json`, `fig4_dots.json` | PDF 벡터 경로에서 그림 값을 읽는 스크립트(pymupdf)와 읽은 값 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 회귀(numpy, scipy, 수 초), 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프와 논문 그림(차트만) |
| `report/crop_figures.py` | 논문 그림 세 장을 PDF에서 자르기 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pillow
curl -L https://arxiv.org/pdf/2510.07192v1 -o paper/paper.pdf
python3 -I analysis/extract_curves.py && python3 -I analysis/extract_finetune.py && python3 -I analysis/extract_fig4.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
python3 -I report/crop_figures.py
```

그림에서 읽은 값은 축 눈금 격자로 보정했고 그림 2와 그림 14의 같은 점 차이는 최대 0.1입니다. 그림 4와 그림 3의 값은 산점도에서 읽은 것이라 이동 중앙값 기준 ±20% 정도 불확실합니다.

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있고(arXiv 라이선스 페이지 확인) 원문 PDF에 저작권 고지가 없습니다.
- 논문 그림은 차트인 그림 2, 7, 14만 넣었고 출처를 적었습니다. 오염 문서와 유해 출력의 예시가 든 그림 1은 넣지 않았습니다.
- 공식 코드와 데이터는 없습니다(저자가 의도적으로 비공개).
