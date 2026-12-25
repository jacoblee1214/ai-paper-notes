# Hallucination Begins Where Saliency Drops (arXiv:2601.20279) 분석 노트

*Hallucination Begins Where Saliency Drops*(Zhang, Zhu 외, ICLR 2026 구두)를 논문에 인쇄된 표와 식으로 다시 계산하고 공식 코드(`zhangbaijin/LVLMs-Saliency`, 커밋 `05c0d0d`)를 정적으로 읽어 점검한 자료입니다. 점검한 것은 표 2·표 1 산술과 표 간 일치, CHAIR n 역추정과 개선의 표본 오차(Holm), SGRS 위 LocoRE의 추가 이득, 탐지 근거(표 4, 그림 8)의 변별력·정합, saliency 눈금의 길이 의존, 개입 실험의 통제, 지연 산술입니다. 코드의 SGRS saliency가 0이 된다는 읽기는 정적 논증이고 실행으로 확인하지 않았습니다. **모델 호출, 추론, 학습, 가중치·벤치마크 내려받기, 공식 코드 실행은 하지 않았습니다.** 논문은 CC BY-NC-SA 4.0이라 논문 그림은 넣지 않았고 그래프는 모두 인쇄된 표로 다시 그렸습니다. 원문은 arxiv.org/abs/2601.20279(분석 판 v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 실험, 주장 P1-P7, 판본·학회, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D10, 주장 검증 C1-C8 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 스크립트와 결과 (1초 미만, 메모리 11 MB) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

CHAIR 이미지 수, POPE 문항 수, MME 구성은 논문에 없어 가정한 값입니다(03 문서 2절). 항목 수준 상관 ρ도 가정입니다.

## 출처와 라이선스

논문은 CC BY-NC-SA 4.0입니다. 공식 코드 저장소에는 LICENSE 파일이 없어 코드와 이미지 사본은 넣지 않았습니다.
