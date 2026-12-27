"""R3: 평가 코드 cate31의 lamp 중복과 "towl" 철자가 31개 클래스 평균 F1에 주는 영향의 상한.

점수 R = (S + 2 f_lamp + f_towl') / 31, S = 나머지 28개 클래스 F1의 합.
  - 시나리오 M("towl"이 정답 레이블과 일치): f_towl' = f_towel
  - 시나리오 X("towl"이 정답 레이블과 불일치, 정답 "towel"): f_towl' = 0 (항상 0)
교정 점수는 lamp를 한 번만 세고 towel을 실제 레이블로 놓은 30개 클래스 평균 C = (S + f_lamp + f_towel) / 30.
클래스별 F1은 [0, 1]의 미지수이고, 모델 쌍의 순위가 교정으로 뒤집힐 수 있는 격차를 선형계획으로 구한다.
데이터 다운로드, 몬테카를로 없음. 실행: OMP_NUM_THREADS=1 python3 r3_cate31_bound.py   (analysis/ 폴더에서)
"""
import json
from pathlib import Path

from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent


def shift(F, fl, ft, scen):
    """교정 C - 보고 R. S = 28 F."""
    S = 28 * F
    R = (S + 2 * fl + (ft if scen == "M" else 0.0)) / 31
    C = (S + fl + ft) / 30
    return C - R


def abs_table():
    rows = []
    for F in (0.3, 0.45, 0.6):
        for fl in (0.0, F, min(1.0, 2 * F)):
            for scen in ("M", "X"):
                ft = F if scen == "M" else F  # X에서도 교정은 towel이 평균 F만큼 맞는다고 본다
                R = (28 * F + 2 * fl + (ft if scen == "M" else 0.0)) / 31
                rows.append({"F28": F, "f_lamp": fl, "scenario": scen, "R": round(R, 4),
                             "C": round((28 * F + fl + ft) / 30, 4), "shift_points": round(100 * shift(F, fl, ft, scen), 2)})
    return rows


def min_corrected_gap(d, c, scen):
    """모델 A, B의 보고 점수 차 R_A - R_B = d 일 때 교정 점수 차 C_A - C_B의 최솟값.
    변수 (F, fl, ft) x 2. |fl_A - fl_B| <= c, |ft_A - ft_B| <= c. F는 [0,1] 자유."""
    # x = [FA, flA, ftA, FB, flB, ftB]
    kt = 1.0 if scen == "M" else 0.0
    cR = [28 / 31, 2 / 31, kt / 31]
    cC = [28 / 30, 1 / 30, 1 / 30]
    obj = cC + [-v for v in cC]
    Aeq = [cR + [-v for v in cR]]
    beq = [d]
    A, b = [], []
    for j in (1, 2):
        for sgn in (1, -1):
            row = [0.0] * 6
            row[j], row[3 + j] = sgn, -sgn
            A.append(row)
            b.append(c)
    res = linprog(obj, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=[(0, 1)] * 6, method="highs")
    return res.fun if res.status == 0 else None


def flip_threshold(c, scen):
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        v = min_corrected_gap(mid, c, scen)
        if v is None or v < 0:
            lo = mid
        else:
            hi = mid
    return hi


def main():
    out = {"abs_shift_table": abs_table(), "flip_threshold_points": {}}
    for scen in ("M", "X"):
        for c in (0.1, 0.3, 1.0):
            out["flip_threshold_points"][f"scenario_{scen}_c={c}"] = round(100 * flip_threshold(c, scen), 2)
    # 논문 표 1·그림의 주요 격차(보고 F1 점수 차)
    gaps = {"VG-LLM 대 Qwen, 6개 혼합 val (46.0 vs 35.4)": 10.6, "VG-LLM 대 Qwen, ScanNet val (46.5 vs 45.7)": 0.8,
            "ScanNet 학습 val 대 혼합, VG-LLM (46.5 vs 46.0)": 0.5, "Qwen val 대 x0.8 (45.7 vs 24.3)": 21.4}
    out["main_gaps_points"] = gaps
    Path(HERE / "r3_cate31_bound_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["flip_threshold_points"], indent=1))
    for r in out["abs_shift_table"]:
        print(r)


if __name__ == "__main__":
    main()
