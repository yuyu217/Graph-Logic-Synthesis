"""接線範例。使用 Python 3.11 標準函式庫，直接執行只示範驗證集 iir。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SET2 = ROOT / "openabc_data" / "splits" / "set2"


def read_inputs(split="val"):
    if split not in ("val", "test"):
        raise ValueError("split must be val or test")
    path = ROOT / "A_output" / f"for_B_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def training_ranks():
    """只用訓練集還原各流程的平均名次，供 B 更新權重後重新排序。"""
    from itertools import groupby
    from collections import defaultdict
    counts = defaultdict(dict)
    with (SET2 / "train.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            counts[row["design"]][int(row["syn_id"])] = int(row["and_count"])
    result = {}
    for name, values in counts.items():
        ids = sorted(values, key=values.get)
        if sorted(ids) != list(range(1500)):
            raise ValueError(f"Missing training flows for {name}")
        ranks = [0.0] * len(ids)
        start = 1
        for _, group in groupby(ids, key=values.get):
            tied = list(group)
            for flow in tied:
                ranks[flow] = start + (len(tied)-1)/2
            start += len(tied)
        result[name] = ranks
    return result


def rerank(ranks, weights, tried=()):
    """傳入 B 自行更新的權重。保留原鄰居順序，略過試過的 ID。"""
    used = set(tried)
    return sorted((i for i in range(1500) if i not in used),
                  key=lambda i: sum(w*ranks[n][i] for n,w in weights.items()))


def make_query(target, budget, split="val"):
    """供離線實驗逐次查詢。每個方法、電路與獨立實驗各建一個。"""
    if split not in ("val", "test") or not 1 <= budget <= 1500:
        raise ValueError("Check split or budget")
    with (SET2 / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
        answers = {int(r["syn_id"]): int(r["and_count"])
                   for r in csv.DictReader(f) if r["design"] == target}
    if len(answers) != 1500:
        raise ValueError("Check target and split")
    tried = set()

    def query(flow):
        if len(tried) >= budget:
            raise ValueError("Search budget exhausted")
        if flow in tried or flow not in answers:
            raise ValueError("Duplicate or invalid flow ID")
        tried.add(flow)
        return answers[flow]
    return query


if __name__ == "__main__":
    data = read_inputs("val")
    case = data["targets"]["iir"]
    neighbors = case["similar_circuits"]
    weights = {n: info["weight"] for n,info in neighbors.items()}
    print("iir / Set 2 / Model D")
    print("Global top 3:", data["global_ranking"][:3])
    print("Fixed top 3:", case["fixed_ranking"][:3])
    for name, info in neighbors.items():
        print(name, "weight =", round(info["weight"],6), "top 3 =", info["ranking"][:3])
    if (SET2 / "train.csv").exists() and (SET2 / "val.csv").exists():
        ranks = training_ranks()
        assert rerank(ranks, weights) == case["fixed_ranking"]
        query = make_query("iir", 10)
        first = case["fixed_ranking"][0]
        print("Query 1: flow", first, "AND =", query(first))
    else:
        print("JSON OK. To run the query example, place this file next to openabc_data/.")
