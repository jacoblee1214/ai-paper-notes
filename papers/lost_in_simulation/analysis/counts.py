"""그림 2-4의 막대별 사람 성공률(p)과 오차 막대(±1 SD = 이항 표준오차)에서 (성공 수 k, 완료 수 n)을 복원한다.
SD = sqrt(p(1-p)/n)이므로 n이 정수로 맞아떨어지는 후보를 찾는다. 복원이 유일하지 않은 칸은 모호로 표시한다."""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
pts = json.load(open(os.path.join(HERE, "fig_points.json")))

GROUPS = {  # 그림 3: 위 줄 SAE 18-34/35-54/55+, 아래 줄 AAVE 18-34/35-54/55+. 그림 4: SAE, AAVE, India, Kenya, Nigeria
    "SAE_18-34": ("fig3", 0), "SAE_35-54": ("fig3", 1), "SAE_55+": ("fig3", 2),
    "AAVE_18-34": ("fig3", 3), "AAVE_35-54": ("fig3", 4), "AAVE_55+": ("fig3", 5),
    "India_18-34": ("fig4", 2), "Kenya_18-34": ("fig4", 3), "Nigeria_18-34": ("fig4", 4),
}

def recover(p, sd, tol_p=0.08, tol_sd=0.08):
    cands = []
    for n in range(1, 400):
        k = round(p / 100 * n)
        if abs(k / n * 100 - p) > tol_p:
            continue
        ph = k / n
        sdp = math.sqrt(ph * (1 - ph) / n) * 100
        if abs(sdp - sd) <= tol_sd:
            cands.append((n, k))
    return cands

def build():
    out, amb = {}, []
    for g, (fig, i) in GROUPS.items():
        rows = pts[fig][i]["rows"]
        cells = []
        for b, r in enumerate(rows):
            c = recover(r["human"], r["sd"])
            if len(c) != 1:
                amb.append((g, b, r, c))
                c = sorted(c, key=lambda x: abs(x[1] / x[0] * 100 - r["human"]))[:1]  # 모호하면 p가 가장 가까운 후보
            cells.append({"bin": b, "n": c[0][0], "k": c[0][1]})
        out[g] = cells
    return out, amb

if __name__ == "__main__":
    out, amb = build()
    for g, c in out.items():
        print(g, [(x["k"], x["n"]) for x in c], "N=", sum(x["n"] for x in c), "K=", sum(x["k"] for x in c))
    print("모호:", amb)
    # 그림 2(미국 합산)와 여섯 집단 합의 일치
    pooled = [(sum(out[g][b]["k"] for g in list(GROUPS)[:6]), sum(out[g][b]["n"] for g in list(GROUPS)[:6])) for b in range(6)]
    print("합산", pooled, [round(k / n * 100, 2) for k, n in pooled])
    print("그림2", [(r["human"], r["sd"]) for r in pts["fig2"][0]["rows"]])
