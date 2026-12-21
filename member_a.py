"""組員 A | 在老師的專案根目錄執行 python member_a.py"""
from collections import deque
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "openabc_data"
OUT = ROOT / "A_output"
K = 3


def features(g):
    """依課程 dataset_tools/prepare_data.py 的方向定義，重建訊號流向。"""
    n = g["node_type"].numel()
    receiver, source = g["edge_index"].tolist()
    children = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v in zip(source, receiver):
        children[u].append(v)
        indegree[v] += 1

    # 拓撲排序，depth[v] 是到 v 為止最長的路徑邊數
    queue = deque(i for i in range(n) if indegree[i] == 0)
    depth = [0] * n
    seen = 0
    while queue:
        u = queue.popleft()
        seen += 1
        for v in children[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    if seen != n:
        raise ValueError("圖含有環，請檢查資料")
    m = len(source)
    return dict(nodes=n, edges=m, avg_degree=2*m/n, longest_path=max(depth),
                max_fanout=max(map(len, children)), inverted_ratio=g["edge_type"].sum().item()/m)


def main():
    OUT.mkdir(exist_ok=True)
    graphs = torch.load(DATA / "design_graphs.pt", map_location="cpu", weights_only=True)
    rows = {}
    for name, graph in sorted(graphs.items()):
        rows[name] = features(graph)
        print(name, rows[name]["nodes"], rows[name]["longest_path"])
    x = pd.DataFrame.from_dict(rows, orient="index").rename_axis("design")
    x.to_csv(OUT / "graph_features.csv")
    print(f"[1/3] graphs={len(x)}")

    # 只從訓練集讀取結果，驗證與測試只取電路名稱。
    folder = DATA / "splits" / "set2"
    train = pd.read_csv(folder / "train.csv", usecols=["design","syn_id","and_count"])
    counts = train.pivot(index="design", columns="syn_id", values="and_count").sort_index()
    assert counts.shape == (14,1500) and not counts.isna().any().any()
    assert counts.columns.tolist() == list(range(1500))
    targets = {s: sorted(pd.read_csv(folder / (s+".csv"), usecols=["design"]).design.unique())
               for s in ("val","test")}
    assert len(targets["val"]) == 4 and len(targets["test"]) == 9
    assert set(counts.index) | set(targets["val"]) | set(targets["test"]) == set(x.index)
    assert len(x) == 27
    # 每個訓練電路內 AND 越少越好。同分用平均名次，輸出清單同分以 ID 小者優先。
    ranks = counts.rank(axis=1, method="average")
    def order(scores):
        return scores.sort_values(kind="stable").index.tolist()
    global_order = order(ranks.mean(axis=0))
    print("[2/3] train=14 val=4 test=9 flows=1500")

    # 標準化參數只用訓練電路估計。距離越小，相似度越接近 1。
    ref = x.loc[counts.index]
    z = (x - ref.mean()) / ref.std(ddof=0).replace(0,1)
    summary = []
    for split, names in targets.items():
        handoff = {}
        for target in names:
            dist = ((z.loc[ref.index] - z.loc[target])**2).sum(axis=1)**0.5
            sim = (1/(1+dist)).nlargest(K)
            weights = sim / sim.sum()
            neighbors = {}
            for name, score in sim.items():
                neighbors[name] = dict(similarity=score, weight=float(weights[name]),
                                       ranking=order(counts.loc[name]))
                summary.append([split,target,name,score,weights[name]])
            fixed = ranks.loc[sim.index].mul(weights, axis=0).sum(axis=0)
            handoff[target] = dict(similar_circuits=neighbors, fixed_ranking=order(fixed))
        result = dict(split=split, global_ranking=global_order, targets=handoff)
        (OUT / f"for_B_{split}.json").write_text(json.dumps(result), encoding="utf-8")
    table = pd.DataFrame(summary, columns=["split","target","neighbor","similarity","weight"])
    table.to_csv(OUT / "neighbors.csv", index=False)
    print(table.head(3).to_string(index=False))
    print("[3/3] OK -> A_output")


if __name__ == "__main__":
    main()
