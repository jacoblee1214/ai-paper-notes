# Investigating Test Overfitting on SWE-bench (arXiv:2511.16858) 분석 노트

*Investigating Test Overfitting on SWE-bench*(Ahmed, Ganhotra, Shinnar, Hirzel, FSE 2026 IVR 트랙)의 표와 그림 3을 다시 계산하고, 저자가 Zenodo에 공개한 패치 파일(10.5281/zenodo.17238245, CC BY 4.0)로 표 1·2·4의 수를 대조한 자료입니다. 공식 코드는 없고 문항별 해결 라벨이 없어 과적합률 전체는 인쇄된 합계에서만 계산했습니다. **패치 실행, SWE-bench 하네스, 모델 호출은 하지 않았습니다.** 논문 그림은 CC BY 4.0인 도식(그림 2)과 차트(그림 3)만 넣었고 나머지 그래프는 우리가 그렸습니다. 원문은 arxiv.org/abs/2511.16858에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 주장 P1–P8, 한계, v1·v2·v3 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 판정 타당도와 2x2, 정제 재해석, 검정, 군집, 공개 패치 대조 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C11 |
| `analysis/recompute_tables.py`, `recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
mkdir -p data/zenodo data/unz/claude data/unz/gpt
cd data/zenodo
curl -sLO https://zenodo.org/records/17238245/files/Claude_Patches.zip
curl -sLO https://zenodo.org/records/17238245/files/GPT-4o_Patches.zip
curl -sLO https://zenodo.org/records/16755224/files/claude_e_otter_plus_tdd_verified.json
curl -sLO https://zenodo.org/records/16755224/files/gpt4o_e_otter_plus_tdd_verified.json
unzip -q Claude_Patches.zip -d ../unz/claude && unzip -q GPT-4o_Patches.zip -d ../unz/gpt
cd ../..
python3 -I analysis/recompute_tables.py && python3 -I analysis/plot_figures.py
```

데이터 파일(합계 약 5 MB)은 이 폴더에 넣지 않았습니다. 같은 SWE-bench Verified에서 PatchDiff 연구의 결과 파일이 옆 폴더에 있으면 `recompute_tables.py`가 449문항 안팎 비교를 더 하고, 없으면 그 절을 건너뜁니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 PDF에 출판사·회사 저작권 고지가 없어 도식·차트인 그림 2와 3만 실었습니다(그림 1은 실제 이슈·코드 발췌라 뺐습니다). 저자 데이터도 CC BY 4.0입니다.
