# Who&When Pro (arXiv:2607.09996, NeurIPS 2026 E&D 트랙 포스터) 분석 노트

*Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?*를 공개 데이터(HF) 통계, 표 재계산, 단순 기준선 비교, 공식 평가 하니스 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다.

## 재현 가능성

- 모델은 호출하지 않았습니다. 공개 표와 공개 데이터의 text 분할(변환 parquet), video 분할만 썼고, 이미지·GUI 분할(합계 약 18 GB)은 받지 않았습니다.
- 데이터와 코드는 이 폴더에 넣지 않았습니다. 아래 명령으로 받으면 `analysis/release_stats.py`를 다시 돌릴 수 있습니다(pyarrow 필요).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트(게시용) |
| `analysis/01_paper_analysis.md` | 문제, 파이프라인, 데이터셋, 사람 검토, 실험, 주장과 근거 대응 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 자료 표 |
| `analysis/03_analysis.md` | 구성 대조, 내부 일관성, 단순 기준선, 표 4·5 재계산과 검정 |
| `analysis/04_code_verification.md` | 공식 평가 하니스와 데이터 정적 대조(D1–D10) |
| `analysis/release_stats.py` | 공개 text·video 통계와 기준선 |
| `analysis/recompute_tables.py` | 표 3·4·5 재계산, 표준오차, Holm 검정 |
| `analysis/plot_figures.py` | 그래프 세 장(matplotlib) |

## 재실행

```bash
mkdir -p data
curl -L -o data/video.jsonl https://huggingface.co/datasets/Leoxx/whowhen_pro/resolve/main/data/video.jsonl
curl -L -o data/taxonomy.yaml https://huggingface.co/datasets/Leoxx/whowhen_pro/resolve/main/taxonomy.yaml
curl -L -o data/text.parquet "https://huggingface.co/datasets/Leoxx/whowhen_pro/resolve/refs%2Fconvert%2Fparquet/default/partial-text/0000.parquet"
python3 -I analysis/release_stats.py
python3 -I analysis/recompute_tables.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY-NC-SA 4.0으로 공개되어 있습니다(arXiv abs 페이지 확인). 이번 게시본에는 논문 그림을 넣지 않았고 그래프 세 장은 우리가 그렸습니다.
- 데이터 카드는 CC BY 4.0, 평가 하니스 저장소에는 라이선스 표기가 없습니다. 코드와 데이터는 넣지 않았습니다.
