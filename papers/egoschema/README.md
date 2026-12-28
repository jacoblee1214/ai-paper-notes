# EgoSchema (arXiv:2308.09126) 분석 노트

Mangalam, Akshulakov, Malik(NeurIPS 2023 Datasets and Benchmarks 스포트라이트)를 검증 모드로 분석한 노트입니다. 저자가 공개한 문항·정답 메타데이터(문항 5,031개, 정답 공개 500개, 클립 시간표)로 규모, 정답 분포, 보기 길이 편향, 점수 구분 가능성을 다시 계산하고, 논문 NeurIPS 카메라 레디와 arXiv v1의 차이를 대조했고, 공식 저장소를 정적으로 읽었습니다. **모델 추론, 영상·가중치 다운로드, 설치, API 호출은 하지 않았습니다.** 논문(arXiv CC BY 4.0)의 도식과 차트(그림 2의 막대 그래프, 그림 3, 그림 4)만 출처를 붙여 넣었고 문항 원문은 넣지 않았습니다. 원문 PDF와 공식 코드는 넣지 않았습니다(arxiv.org/abs/2308.09126, github.com/egoschema/EgoSchema).

## 검증 결과 (요약)

- 공개 파일의 문항은 5,031개(데이터시트 5,063)이고 고유 클립은 3,964개(198.2시간)입니다. "250시간"은 문항마다 클립을 다시 센 값입니다. 정답 공개 500문항과 같은 클립을 공유하는 비공개 문항이 127개, 같은 원본 영상을 공유하는 문항이 1,144개입니다.
- 정답 공개 500문항에서 보기 글자 수 순위만으로 "2번째로 짧은 보기"를 고르면 49.0%(영상 단위 2겹 교차검증, Wilson 44.6-53.4%)입니다. 정답 보기의 길이 순위는 41, 47, 85, 250, 77로 균등하지 않습니다(chi2(4) = 295). 이 500문항은 나머지 4,531문항과 보기 길이 분포가 달라(KS p < 1e-9) 외삽할 수 없습니다. 정답 위치는 균등합니다(p = 0.12).
- 인증서: 배율 서술이 10~100배와 25~100배로 갈리고, 그림 2의 구간으로 읽은 중앙값은 100이 아니라 85 구간입니다. 문항은 30초 이상으로 선별되었고 주석자 일치도 IoU는 54.3%입니다. 카메라 레디 부록 8의 86클립 값 일부는 정수 정답 수로 만들 수 없습니다.
- 표 6: 11행 중 3행(VIOLET 두 설정, mPLUG-Owl 30프레임)이 우연 20%와 구별되지 않습니다. InternVideo의 프레임 수 효과 0.6%p는 표본 오차 안(z = 0.65)이고, 사람 기준선은 독립 문항 100개라 Wilson 폭이 8-9%p입니다.
- 이후 모델 점수(2차 자료)는 2024년에 77.9%까지 올라 사람 기준선 75-76%와 구별되지 않습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 인증서 정의, 생성 파이프라인, 실험, 판 간 차이 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌이 바꾼 것, 자료 표 |
| `analysis/03_analysis.md` | 규모·군집, 정답 분포, 보기 길이 편향, 인증서 점검, 표 6 구분 가능성, 사람 기준선, 포화 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C12, 공식 저장소 대조 D1-D8 |
| `analysis/egoschema_check.py`, `egoschema_check_results.json` | 재계산 스크립트와 결과 |
| `analysis/style_and_cv_checks.py`, `style_and_cv_results.json` | 500 대 4,531 보기 문체 비교, 표면 특징 교차검증 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 그래프와 논문 도식·차트(CC BY 4.0) |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data
for f in questions.json subset_answers.json uid_to_ego4d.json; do
  curl -L https://raw.githubusercontent.com/egoschema/EgoSchema/505c787376b5e066d0ae406d0e0d41245cebba15/$f -o data/$f
done
cd analysis && python3 egoschema_check.py && python3 style_and_cv_checks.py && python3 plot_figs.py
```

입력은 합계 5.3 MB이고 CPU에서 수 초, 메모리는 약 12 MB입니다(numpy, scipy, matplotlib 필요).

## 출처와 한계

표 6, 7의 값은 NeurIPS 카메라 레디 PDF의 pdftotext 전사이고 arXiv v1과 다른 칸은 본문에 적었습니다. 이후 모델 점수는 Qwen2-VL, Qwen2.5-VL, LLaVA-OneVision 논문의 표에서 옮긴 2차 자료이고 평가 집합(전체 또는 500문항)이 적혀 있지 않습니다. 문항별 모델 응답이 공개되지 않아 짝 자료 검정은 하지 못했습니다.
