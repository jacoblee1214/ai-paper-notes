# Escaping the Self-Repair Trap: Improving Test Oracle Generation via Dual-Context Awareness (arXiv:2608.05917, ASE 2026 연구 트랙) 분석 노트

회귀 오라클 완성에서 반복 수리의 "자기 수리 함정"을 주장하고 DCAware를 제안한 논문(arXiv v2)의 표 1-11, 본문 4.4·5.2절과 그림 4·6의 인쇄값을 다시 계산한 자료입니다. 문항별 결과가 없어 겹침을 모르는 정확 McNemar의 범위와 Holm, 평균 차이의 손익분기 SD, 바닥 위 닫힘, 통과와 강도의 분해, 그림 4의 픽셀 판독과 단계별 문항 수 근사를 냈습니다. 논문은 arXiv와 ACM 판 모두 CC BY 4.0이고 PDF에 회사 저작권 고지가 없어 차트(그림 4, 6)를 넣었고 원문 PDF는 넣지 않았습니다.

## 구현 가능성 (요약)

- **모델 호출, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표에서 옮긴 값이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **논문의 코드·데이터·프롬프트(Zenodo, doi 10.5281/zenodo.21357436)는 2026-12-06 접근하지 못했습니다.** 문항별 Pass·KG, 단계별 문항 수, 수리 전후 단언, 3회 반복 수치는 재현하지 못했습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 결과, 주장 목록, 판본 차이 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 정합, 통과율 짝 검정 범위, KG 바닥, 손익분기 SD, 통과·강도 분해, 그림 4 점검 |
| `analysis/04_claim_verification.md` | 주장 C1-C17 검증과 표·본문 충돌 점검 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장과 논문 그림 두 장 |

## 재실행

```bash
cd analysis
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

입력은 `recompute.py` 안의 상수(논문 표와 본문에서 옮긴 값, 그림 4는 픽셀에서 읽은 값)입니다.

## 출처와 라이선스

- 논문: Li, Yu, Yuan, ASE 2026 연구 트랙, DOI 10.1145/3832783.3834421. arXiv와 ACM 판 모두 CC BY 4.0입니다.
- 이 폴더의 논문 그림 두 장(그림 4, 6)은 같은 CC BY 4.0에 따라 넣었고 출처는 위 논문입니다.
