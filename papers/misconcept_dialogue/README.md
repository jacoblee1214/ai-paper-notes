# MisconceptDialogue (arXiv:2610.31679) 결과 파일 재계산 노트

Woojin Lee, Yoonkyu Woo, Jinah Kim, Hyeok-Min Gwon, Jin-Xia Huang의 *MisconceptDialogue: Evaluation Criteria Shape Measured Success in LLM Math Tutoring*(AACL-IJCNLP 2026 본회의 long)를 검증 모드로 분석한 노트입니다. 저자가 공개한 저장소(`10kH/MisconceptDialogue`, MIT, 커밋 `880723c`)의 문항별 판정 파일과 요약 파일로 표와 검정을 다시 계산했습니다. **LLM 호출, API 호출, 설치, 코드 실행은 하지 않았고** 코드는 정적으로만 읽었습니다. 논문 그림은 넣지 않고 결과 파일에서 다시 그린 그래프 세 장만 넣었습니다. 튜터링 대화 원문과 판정 근거 문장, 문항별 판정 파일, 원문 PDF도 넣지 않았습니다(arxiv.org/abs/2610.31679).

## 검증 결과 (요약)

- 표 3(세 기준 RSR 15칸), 교차표(881/949/67/353, χ²=765.7), 표 4(30칸), 표 5의 κ는 모두 재현됩니다.
- 맞는 진단과 같은 유형의 다른 오개념 라벨의 차이가 작다는 것은 논문의 결과가 맞지만, 틀린 쪽이 +4.2%p 높고(McNemar p=0.078) ±5%p 동등성은 성립하지 않으며(TOST p=0.35) ±10%p만 성립합니다. 틀린 라벨은 다른 시나리오 라벨의 무작위 치환이고 주제가 대부분 다릅니다(2/85).
- 헤드라인 42.1/81.3%는 검증 정답 불일치를 고친 뒤의 값입니다. 저자 파일의 수정 전 필드는 5.5/56.9%(격차 51.5%p)입니다. 격차의 시나리오 군집 구간은 [30.5, 47.4]%p입니다.
- 판정자 보정은 품질로 거른 부분집합(각 100건)에서의 일치이고 κ 구간이 넓습니다([0.65, 1.00], [0.56, 0.88]).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 결과, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산, 짝 검정, 동등성, 판정자 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C13, 불일치 D1-D7 |
| `analysis/mcd_checks.py`, `mcd_checks_results.json` | 재계산 스크립트와 집계 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프 세 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git clone --depth 1 https://github.com/10kH/MisconceptDialogue repo   # 커밋 880723c, MIT
mkdir -p data/results; R=repo/results
cp $R/exp3v2/tier1_corrected/tier1_recomputed.json data/results/exp3_tier1.json
cp $R/exp3v2/tier2_corrected/tier2_recomputed.json data/results/exp3_tier2.json
cp $R/exp3v2/three_tier_analysis.json data/results/exp3_three_tier.json
cp $R/exp4v2/tier1_corrected/tier1_recomputed.json data/results/exp4_tier1.json
cp $R/exp4v2/tier2_corrected/tier2_recomputed.json data/results/exp4_tier2.json
cp $R/exp4v2/condition_C_wrong/summary.json data/results/c_wrong_summary.json
cp $R/exp4v2/diagnosis_emphasis_summary.json data/results/emph_summary.json
cp repo/data/wrong_diagnosis_mapping.json repo/data/exp3v2_scenario_bank.json data/results/
python3 analysis/mcd_checks.py && python3 analysis/plot_figs.py
```

CPU에서 수 초, 메모리 약 90 MB입니다(numpy, scipy, matplotlib). `data/` 시나리오 은행은 MathDial(CC BY-SA 4.0) 등 상위 조건을 따릅니다(저장소 `DATA_LICENSE.md`).
