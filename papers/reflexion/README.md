# Reflexion: Language Agents with Verbal Reinforcement Learning (arXiv:2303.11366, NeurIPS 2023 포스터) 분석 노트

*Reflexion* (arXiv v4, 2023-10-10)의 헤드라인 수치를 공식 저장소가 공개한 결과 로그에서 다시 계산하고(McNemar, Wilson, Holm) 공식 코드를 정적으로 대조한 자료입니다. 논문 그림은 arXiv CC BY 4.0이라 차트 두 장(그림 3, 4)만 넣었고 원문 PDF는 넣지 않았습니다(arXiv:2303.11366에서 받을 수 있습니다). 나머지 그래프는 우리가 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 패키지 설치는 하지 않았습니다.** 재계산은 저장소의 결과 로그(jsonl, JSON, 텍스트)만 읽고 표준 라이브러리로 수 초에 돕니다. joblib 피클은 열지 않았습니다.
- **논문 수치의 재실행에는 GPT-4/3.5 계열 API와 ALFWorld 설치가 필요하고**, 로그를 만든 모델 버전이 지금 같은 동작을 보장하지 않습니다.
- **로그를 받으려면 공식 저장소를 `repo/`에 clone해야 합니다.** 이 폴더에는 코드를 넣지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 로그 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이와 주장 검증 |
| `analysis/recompute_results.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `crop_figures.py` | 그래프와 논문 그림 자르기 |
| `report/figures/` | 그래프 네 장과 논문 그림 두 장 |

## 재실행

```bash
git clone --depth 1 https://github.com/noahshinn/reflexion repo    # 커밋 218cf0e 기준, 읽기만
cd analysis && python3 -I recompute_results.py
pip install matplotlib && python3 -I plot_figures.py
```

`recompute_results.py`는 `analysis/`의 상위 폴더에 `repo/`가 있다고 가정합니다.

## 출처와 라이선스

- 논문은 arXiv에서 CC BY 4.0으로 배포됩니다. 그림 3, 4는 논문 6, 7쪽의 차트입니다.
- 공식 코드 `github.com/noahshinn/reflexion` (MIT, 커밋 218cf0e)는 읽기만 했고 이 폴더에 코드를 넣지 않았습니다.
