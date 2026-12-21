"""只在驗證集比較兩種固定排名。先執行 member_a.py。"""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "A_output"
for split in ["test", "val"]:
    data = json.loads((out / f"for_B_{split}.json").read_text(encoding="utf-8"))
    for target, info in data["targets"].items():
        neighbors = info["similar_circuits"]
        assert len(neighbors) == 3 and target not in neighbors
        assert abs(sum(x["weight"] for x in neighbors.values())-1) < 1e-8
        for ids in [data["global_ranking"], info["fixed_ranking"], *[x["ranking"] for x in neighbors.values()]]:
            assert sorted(ids) == list(range(1500))
    print(split, "rankings OK")

# 先固定排名，才拿驗證集答案評分。全部流程的最小值只用於事後計算差距。
val = pd.read_csv(root / "openabc_data/splits/set2/val.csv")
rows = []
for target, info in data["targets"].items():
    y = val[val.design == target].set_index("syn_id").and_count
    for method, ids in [("global", data["global_ranking"]), ("fixed", info["fixed_ranking"])]:
        for budget in [10,30,50,100]:
            best = y.loc[ids[:budget]].min()
            rows.append([target,method,budget,best,y.min(),100*(best-y.min())/y.min()])
df = pd.DataFrame(rows,columns=["design","method","budget","best_found","optimum","gap_pct"])
df.to_csv(out / "validation.csv", index=False)
print(df.groupby(["budget","method"]).gap_pct.mean().unstack().round(4))
