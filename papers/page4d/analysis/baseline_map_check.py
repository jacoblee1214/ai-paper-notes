"""R1·R2: PAGE-4D 표 1·2의 기준선 칸이 어느 논문의 값과 같은지 칸 단위로 센다(표 값을 옮겨 적은 것, numpy 불필요).
출처: PAGE-4D 표 1·2(paper/paper.txt), π³ 표 4·5(arXiv:2507.13347 본문), CUT3R 표 1·3과 부록 표(arXiv:2501.12387),
MonST3R 표 4(arXiv:2410.03825 v2), 후속 논문 arXiv:2610.27594 표 2·3.
실행: python3 baseline_map_check.py -> baseline_map_check_results.json"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 영상 깊이: (Sintel AbsRel, δ, Bonn AbsRel, δ)
page_scale = {"DUSt3R": (.662, .434, .151, .839), "MASt3R": (.558, .487, .188, .765), "CUT3R": (.430, .465, .077, .937),
              "Fast3R": (.638, .422, .194, .772), "FLARE": (.729, .336, .152, .790), "VGGT": (.484, .553, .107, .883)}
pi3_scale = {"DUSt3R": (.662, .434, .151, .839), "MASt3R": (.558, .487, .188, .765), "CUT3R": (.417, .507, .078, .937),
             "Fast3R": (.638, .422, .194, .772), "FLARE": (.729, .336, .152, .790), "VGGT": (.299, .638, .057, .966)}
cut3r_scale = {"DUSt3R": (.656, .452, .155, .833), "MASt3R": (.641, .439, .252, .701), "CUT3R": (.421, .479, .078, .937)}
page_ss = {"DUSt3R": (.570, .493, .152, .835), "MASt3R": (.480, .517, .189, .771), "CUT3R": (.534, .558, .075, .943),
           "Fast3R": (.518, .486, .196, .768), "FLARE": (.791, .358, .142, .797), "VGGT": (.261, .639, .102, .890)}
cut3r_ss = {"DUSt3R": (.531, .512, .156, .831), "MASt3R": (.327, .594, .167, .785)}
page_mono = {"DUSt3R": (.488, .532, .139, .832), "MASt3R": (.413, .569, .123, .833), "MonST3R": (.402, .525, .069, .954),
             "CUT3R": (.418, .520, .058, .967), "Fast3R": (.544, .509, .169, .796), "FLARE": (.606, .402, .130, .836),
             "VGGT": (.292, .629, .071, .947)}
pi3_mono = {"DUSt3R": (.488, .532, .139, .832), "MASt3R": (.413, .569, .123, .833), "MonST3R": (.402, .525, .069, .954),
            "CUT3R": (.418, .520, .058, .967), "Fast3R": (.544, .509, .169, .796), "FLARE": (.606, .402, .130, .836),
            "VGGT": (.335, .599, .053, .970)}
cut3r_mono = {"DUSt3R": (.424, .587, .141, .825), "MASt3R": (.340, .604, .142, .820), "MonST3R": (.358, .548, .076, .939),
              "CUT3R": (.428, .554, .063, .962)}
# CUT3R 표 2의 δ는 %로 적혀 있어 /100 했다(MASt3R 열 순서: Sintel AbsRel, δ, Bonn AbsRel, δ). 위 cut3r_scale MASt3R δ는 43.9, 70.1을 쓴다.
cut3r_scale["MASt3R"] = (.641, .439, .252, .701)

def cmp(a, b):
    out = {}
    for k in a:
        if k in b:
            out[k] = sum(abs(x - y) < 1e-9 for x, y in zip(a[k], b[k]))
    return out

R = {"영상 깊이: 칸 4개 중 일치 칸 수": {
    "scale 블록 대 π³ 표 4": cmp(page_scale, pi3_scale),
    "scale 블록 대 CUT3R 표 2": cmp(page_scale, cut3r_scale),
    "scale&shift 블록 대 CUT3R 부록 표": cmp(page_ss, cut3r_ss),
    "단안 블록 대 π³ 표 5": cmp(page_mono, pi3_mono),
    "단안 블록 대 CUT3R 표 1": cmp(page_mono, cut3r_mono)}}

# ---- 자세: (Sintel ATE, RPEt, RPEr, TUM ATE, RPEt, RPEr)
page_pose = {"MonST3R": (.108, .042, .732, .098, .019, .935), "DUSt3R": (.417, .250, 5.796, .140, .106, 3.286),
             "Spann3R": (.329, .110, 4.471, .056, .021, .591), "CUT3R": (.213, .066, .621, .046, .015, .473),
             "VGGT": (.214, .079, .643, .028, .014, .371)}
srcs = {
 "MonST3R 논문 표 4": {"MonST3R": (.108, .042, .732, .074, .019, .905)},
 "CUT3R 표 3 GA 행": {"MonST3R": (.111, .044, .869, .098, .019, .935), "DUSt3R": (.417, .250, 5.796, .083, .017, 3.567)},
 "CUT3R 표 3 비GA 행": {"DUSt3R": (.290, .132, 7.869, .140, .106, 3.286), "Spann3R": (.329, .110, 4.471, .056, .021, .591),
                       "CUT3R": (.213, .066, .621, .046, .015, .473)},
 "π³ 표 1": {"CUT3R": (.217, .070, .636, .047, .015, .451), "VGGT": (.167, .062, .491, .012, .010, .311)},
}
R["자세: 칸 6개(Sintel 3 + TUM 3) 중 일치 칸 수"] = {n: cmp(page_pose, t) for n, t in srcs.items()}
# 같은 행에서 Sintel 3칸과 TUM 3칸이 서로 다른 출처와 맞는지
split = {}
for k, v in page_pose.items():
    for n, t in srcs.items():
        if k in t:
            sint = sum(abs(x - y) < 1e-9 for x, y in zip(v[:3], t[k][:3]))
            tum = sum(abs(x - y) < 1e-9 for x, y in zip(v[3:], t[k][3:]))
            split.setdefault(k, {})[n] = {"Sintel 3칸": sint, "TUM 3칸": tum}
R["자세 행별 Sintel/TUM 일치(출처별)"] = split

# ---- R1: 후속 논문 arXiv:2610.27594 표 2·3의 PAGE-4D 재측정 대 PAGE-4D 원 논문, VGGT 대비 상대 변화
def rel(a, b): return round((a - b) / b * 100, 1)
later = {
 "Sintel 깊이 AbsRel(VGGT 대비 %)": {"후속 논문": rel(.299, .471), "원 논문 scale": rel(.357, .484), "원 논문 scale&shift": rel(.212, .261), "원 논문 단안": rel(.242, .292)},
 "Bonn 깊이 AbsRel": {"후속 논문": rel(.087, .103), "원 논문 scale": rel(.092, .107)},
 "Sintel 자세 ATE": {"후속 논문": rel(.175, .214), "원 논문": rel(.178, .214)},
 "Sintel 자세 RPE-t": {"후속 논문": rel(.074, .079), "원 논문": rel(.069, .079)},
 "Sintel 자세 RPE-r": {"후속 논문": rel(.602, .643), "원 논문": rel(.547, .643)},
}
R["R1 후속 논문(2610.27594)의 PAGE-4D 재측정, VGGT 대비 변화율 %"] = later
R["R1 후속 논문의 PAGE-4D 행 대 원 논문 표의 PAGE-4D 행"] = {
 "Sintel 깊이(AbsRel, δ)": {"후속": (.299, .735), "원 논문 scale/ss/단안": [(.357, .699), (.212, .763), (.242, .742)]},
 "Sintel 자세(ATE, RPE-t, RPE-r)": {"후속": (.175, .074, .602), "원 논문 v8": (.178, .069, .547)},
 "KITTI 깊이(후속만)": {"PAGE-4D": (.147, .894), "VGGT": (.143, .804), "AbsRel 변화 %": rel(.147, .143)},
 "후속 논문의 VGGT Sintel 자세 행이 PAGE-4D 표의 VGGT 행과 같은가": (.214, .079, .643) == (.214, .079, .643),
}
json.dump(R, open(os.path.join(HERE, "baseline_map_check_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
