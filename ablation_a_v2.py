"""Set 2：只對驗證集做特徵消融。執行 python ablation_a_v2.py。"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
A = ROOT / "A_output"
OUT = A / "ablation_v2"
DATA = ROOT / "openabc_data" / "splits" / "set2"
BUDGETS = [10, 30, 50, 100]
# 保留與 member_a.py 相同的欄位順序
GROUPS = {
    "A": ["nodes", "edges"],
    "B": ["nodes", "edges", "avg_degree", "max_fanout"],
    "C": ["nodes", "edges", "avg_degree", "longest_path", "max_fanout"],
    "D": ["nodes", "edges", "avg_degree", "longest_path", "max_fanout", "inverted_ratio"],
}
METHODS = ["Global", *GROUPS]


def counts(split, size):
    df = pd.read_csv(DATA / (split + ".csv"), usecols=["design", "syn_id", "and_count"])
    table = df.pivot(index="design", columns="syn_id", values="and_count").sort_index()
    if (table.shape != (size, 1500) or table.isna().any().any()
            or list(table.columns) != list(range(1500)) or table.min().min() <= 0):
        raise ValueError("Check Set 2: " + split)
    return table


def recommend():
    # 只取驗證電路名稱，尚未讀入其 AND 答案
    targets = sorted(pd.read_csv(DATA / "val.csv", usecols=["design"]).design.unique())
    train = counts("train", 14)
    if len(targets) != 4 or set(train.index).intersection(targets):
        raise ValueError("Check train/validation design split.")
    x = pd.read_csv(A / "graph_features.csv", index_col="design")
    x = x.loc[list(train.index) + targets, GROUPS["D"]]
    # 用 14 個訓練電路的平均、標準差做標準化
    ref = x.loc[train.index]
    z = (x - ref.mean()) / ref.std(ddof=0).replace(0, 1)
    ranks = train.rank(axis=1, method="average")
    global_ids = ranks.mean(axis=0).sort_values(kind="stable").index.tolist()
    orders, neighbors = {}, []
    for target in targets:
        orders[target] = {"Global": global_ids}
        for method, cols in GROUPS.items():
            # 選相似度最高的 3 個電路，計算加權排名
            diff = z.loc[train.index, cols] - z.loc[target, cols]
            distance = (diff**2).sum(axis=1)**0.5
            sim = (1 / (1 + distance)).nlargest(3)
            weights = sim / sim.sum()
            for name in sim.index:
                neighbors.append([target, method, name, sim[name], weights[name]])
            scores = ranks.loc[sim.index].mul(weights, axis=0).sum(axis=0)
            orders[target][method] = scores.sort_values(kind="stable").index.tolist()
    return orders, pd.DataFrame(neighbors, columns=["design","method","neighbor","similarity","weight"])


def evaluate(orders):
    # 所有排序都已決定，現在才查詢驗證集結果，最小值只用於事後評估
    val = counts("val", 4)
    records = []
    for target, methods in orders.items():
        optimum = int(val.loc[target].min())
        for method, ids in methods.items():
            if sorted(ids) != list(range(1500)):
                raise ValueError("Incomplete ranking")
            for budget in BUDGETS:
                tried = val.loc[target, ids[:budget]]
                best = int(tried.min())
                gap = 100 * (best - optimum) / optimum
                records.append([target, method, budget, int(tried.idxmin()), best, optimum, gap])
    return pd.DataFrame(records, columns=["design","method","budget","best_id","best_found","optimum","gap_pct"])


def explain_iir(orders, neighbors):
    """事後診斷，追蹤 iir 的最佳流程。這些結果不回傳給推薦演算法。"""
    target = "iir"
    val = counts("val", 4).loc[target]
    flow = int(val.idxmin())
    ranks = counts("train", 14).rank(axis=1, method="average")
    ratio = pd.read_csv(A / "graph_features.csv", index_col="design")["inverted_ratio"]
    rows = []
    print(f"iir: inverted edges {100*ratio[target]:.2f}%, best flow ID={flow}, AND={val.min()}")
    for method in GROUPS:
        sub = neighbors[(neighbors.design == target) & (neighbors.method == method)]
        names = sub.neighbor.tolist()
        w = sub.set_index("neighbor").weight
        scores = ranks.loc[names].mul(w, axis=0).sum(axis=0)
        if scores.sort_values(kind="stable").index.tolist() != orders[target][method]:
            raise ValueError("Diagnostic ranking mismatch")
        pos = orders[target][method].index(flow) + 1
        print(f"{method}: position={pos}, neighbors={', '.join(names)}")
        for name in names:
            rank = ranks.loc[name, flow]
            rows.append([target, flow, method, pos, scores[flow], name, 100*ratio[name],
                         w[name], rank, w[name]*rank])
    pd.DataFrame(rows, columns=["target", "syn_id", "method", "position", "weighted_score",
        "neighbor", "inverted_pct", "weight", "rank_on_neighbor", "weighted_term"]).to_csv(
            OUT / "iir_trace.csv", index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    orders, neighbors = recommend()
    old = json.loads((A / "for_B_val.json").read_text(encoding="utf-8"))
    for target, methods in orders.items():
        for m, expected in [("Global",old["global_ranking"]), ("D",old["targets"][target]["fixed_ranking"])]:
            if methods[m] != expected:
                raise ValueError(f"{target} {m}: ranking mismatch. Re-run member_a.py and check_a.py.")
    print("[OK] Global and D match for_B_val.json")
    detail = evaluate(orders)
    previous = pd.read_csv(A / "validation.csv")
    previous["method"] = previous["method"].map({"fixed":"D", "global":"Global"})
    def comparable(df):
        return df.set_index(["design","method","budget"])[["best_found","optimum","gap_pct"]].sort_index()
    pd.testing.assert_frame_equal(comparable(detail[detail.method.isin(["Global","D"])]),
                                  comparable(previous), check_dtype=False, check_exact=False, atol=1e-10, rtol=0)
    print("[OK] 32 rows match validation.csv")
    summary = detail.groupby(["budget","method"]).gap_pct.mean().unstack()[METHODS]
    print("Mean gap (%) | smaller is better")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))
    summary.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    detail.to_csv(OUT / "detail.csv", index=False, encoding="utf-8-sig")
    neighbors.to_csv(OUT / "neighbors_by_group.csv", index=False, encoding="utf-8-sig")
    explain_iir(orders, neighbors)
    print("Saved: A_output/ablation_v2")
    try:
        draw(summary, orders)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print("For PNGs: python -m pip install matplotlib")
        print("Then run: python ablation_a_v2.py")


def draw(summary, orders):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Microsoft JhengHei", "Microsoft JhengHei UI", "PingFang TC",
               "Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "SimHei"] if f in fonts), None)
    def tr(zh, en):
        return zh if font else en
    plt.rcParams.update({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False})
    ink, muted, teal = "#152b42", "#486075", "#006b63"
    def sheet(title, subtitle):
        fig = plt.figure(figsize=(12,6.75), facecolor="white")
        fig.text(.052,.88,title,fontsize=24,weight="bold",color=ink)
        fig.text(.052,.809,subtitle,fontsize=14,color=muted)
        fig.text(.052,.045, tr("資料來源  OpenABC-D 課程版  /  Set 2 驗證集     •     製圖  ablation_a_v2.py（ChatGPT 協助）",
                            "OpenABC-D  /  Set 2 validation     |     ablation_a_v2.py (ChatGPT-assisted)"),
                 fontsize=10,color=muted)
        return fig
    def save(fig, file):
        fig.savefig(OUT / file, dpi=180)
        plt.close(fig)

    fig = sheet(tr("圖結構特徵與推薦效果", "Graph features and recommendation quality"),
                tr("4 個驗證電路的平均相對差距（%）   /   越小越好，深色標示各欄最低值",
                   "Mean gap (%) across 4 validation circuits   /   Dark cells mark column minima"))
    labels = [tr("全域平均排名","All training designs"),tr("節點數、邊數","Nodes and edges"),
              tr("A 加平均度數、最大扇出","A + degree and fan-out"),tr("B 加最長路徑","B + longest path"),
              tr("C 加反相邊比例","C + inverted edge ratio")]
    ax = fig.add_axes([.05,.16,.9,.58])
    ax.set(xlim=(0, 7), ylim=(0, 6))
    ax.axis("off")
    ax.text(0,5.5,tr("推薦方式","Method"),va="center",fontsize=14,color=muted)
    for j,b in enumerate(BUDGETS):
        ax.text(3.5+j,5.5,str(b)+tr(" 次"," queries"),ha="center",va="center",fontsize=14,color=muted)
    for i,m in enumerate(METHODS):
        y = 4-i
        ax.add_patch(Rectangle((0,y+.04),2.96,.92,fc="#f2f5f8"))
        ax.text(.08,y+.5,m,va="center",fontsize=14,weight="bold",color=ink)
        ax.text(.77,y+.5,labels[i],va="center",fontsize=13,color=ink)
        for j,b in enumerate(BUDGETS):
            v = summary.loc[b,m]
            best = abs(v-summary.loc[b].min()) < 1e-10
            ax.add_patch(Rectangle((3+j,y+.04),.96,.92,fc=teal if best else "#e8f1f3"))
            ax.text(3.48+j,y+.5,f"{v:.4f}",ha="center",va="center",
                    fontsize=16,weight="bold" if best else "normal", color="white" if best else ink)
    save(fig,"01_gap.png")

    # 在固定排序下，以驗證答案事後追蹤找到最優解的首次位置。
    vals = counts("val", 4)
    first, trace = [], []
    for target, methods in orders.items():
        for method, ids in methods.items():
            y = vals.loc[target, ids]
            pos = int((y == y.min()).to_numpy().argmax()) + 1
            first.append([target,method,pos,ids[pos-1],int(y.min())])
            if target == "iir":
                trace.append((method,pos))
    pd.DataFrame(first, columns=["design","method","first_optimum_position","syn_id","optimum"]).to_csv(
        OUT / "first_hit.csv",index=False,encoding="utf-8-sig")
    best_count = int(vals.loc["iir"].min())
    fig = sheet(tr("iir 電路的最佳流程排在第幾位？","First optimal flow in the iir ranking"),
                tr(f"最低 AND 閘數為 {best_count:,}。橫條越短，代表越早找到最佳解。",
                   f"Minimum AND count = {best_count:,}. Shorter bars indicate earlier hits."))
    ax = fig.add_axes([.16,.23,.76,.50])
    lim = max(135,max(p for m,p in trace)+10)
    ax.set_xlim(0,lim)
    ax.set_ylim(-.6,4.6)
    ax.set_yticks(range(5),[m for m,p in trace][::-1])
    ax.tick_params(axis="both",labelsize=13,colors=ink,length=0,pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    for i,(m,p) in enumerate(trace):
        ax.barh(4-i,p,color=teal if p<=30 else "#7992a9",height=.54)
        ax.text(p+1.6,4-i,str(p),color=ink,fontsize=14,va="center",weight="bold")
    ax.axvline(30,ls="--",lw=1.6,color="#ba4f20")
    ax.text(30,4.64,tr("30 次上限","30-query limit"),color="#ba4f20",ha="center",fontsize=12)
    ax.set_xticks([0,30,60,90,120])
    fig.text(.052,.112,tr("以完整排名事後檢查首次命中位置。超過 100 的位置僅用來解釋排序，不計入預算內的結果。",
                         "Positions beyond 100 are retrospective diagnostics only."),fontsize=12,color=muted)
    save(fig,"02_iir.png")
    print("[OK] 01_gap.png, 02_iir.png, first_hit.csv")


if __name__ == "__main__":
    main()
