# TIGER (arXiv:2606.00232, EMNLP 2026) 분석 노트

*Self-Correction Can Amplify Hallucinations: Fact-Level Repair with Graph-Based Evidence Routing in Multimodal Generation*(Anthology PDF 29쪽, arXiv v2와 내용 같음)의 표 2·3·4·5·6·14·19·20·22·23을 다시 계산하고(Wilson, 정규 근사 z, 정확 McNemar의 불일치 수 범위, Holm), **그림 6(b)의 막대와 그림 2·4·8의 라벨을 PDF 벡터·텍스트 좌표에서 읽어** 주장 "결합 조건 피드백 반복 수정이 환각을 증폭한다"와 TIGER의 이득을 검증했습니다. 공식 코드(`kzhao5/tiger`, MIT, 커밋 `ab70765`)는 정적으로 읽어 논문과 대조했습니다(D1-D12). 공식 저장소에는 결과 파일이 없고 모델 호출, 실행, 설치, 가중치·이미지 다운로드는 하지 않았습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 `https://aclanthology.org/2026.emnlp-main.641/`(또는 arXiv:2606.00232)에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 논문 표(`paper.txt`에서 정규식으로 읽음)와 PDF 벡터·텍스트 좌표이고 수 초(최대 RSS 13 MB) 안에 돕니다.
- **문항별 결과가 공개되어 있지 않습니다.** 짝지은 검정은 하지 못했고, 인쇄된 ±를 평균의 표준오차로 보는 정규 근사(A)와 3시드 SD로 보는 Welch t(B), 정확 McNemar p의 불일치 수 함수로 대신했습니다.
- **재현하려면** 저자의 결과 파일(요청 시 제공), 또는 GPU에서 Qwen2.5-Omni-7B와 COCO 이미지로 방법 8개 x 시드 3개를 돌려야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 비교, 문제, 방법, 실험, 결과, 이 논문이 재지 않은 것 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 증폭 주장의 표본 오차, 원인 주장, 그림 6(b), 주 표 재검정, ± 의 정체, 호출 예산, 정리 3.1 |
| `analysis/04_code_verification.md` | 공식 코드 대조 D1-D12 |
| `analysis/recompute.py`, `extract_fig_values.py`와 `*_results.json` | 재계산, 그림 값 읽기 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
cd analysis
python3 -I extract_fig_values.py   # 원문 PDF(`../paper/paper.pdf`)와 pymupdf가 필요하다 -> fig_values_results.json
python3 -I recompute.py            # `../paper/paper.txt`(pdftotext -layout)가 필요하다 -> recompute_results.json
python3 -I plot_figures.py
```

원문 PDF와 텍스트는 이 폴더에 넣지 않았습니다. Anthology PDF를 받아 `paper/paper.pdf`로 두고 `pdftotext -layout paper/paper.pdf paper/paper.txt`로 텍스트를 만드세요. 표 입력은 `recompute.py`가 `paper.txt`의 줄 번호에서 읽으므로 같은 판(Anthology PDF)이어야 합니다.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv, ACL Anthology)입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
