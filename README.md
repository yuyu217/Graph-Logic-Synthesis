# 基於電路圖結構相似度與自適應搜尋策略的邏輯合成流程推薦研究

在 1,500 條流程中最多查詢 100 條，能否利用電路結構及實際回饋，找到 AND 閘數較少的流程？

開啟 [index.html](index.html) 觀看互動回放。[REPORT.md](REPORT.md) 說明研究假設、控制變因、測試結果、限制及示範流程。回放不需要安裝 Python。

## 取得實驗資料

本儲存庫保留程式、圖特徵、推薦排名、實驗紀錄和網頁。重跑時，從[課程專案](https://github.com/NCUE-CS-Graph-Theory-2026-Fall/final_project)取得完整的 `openabc_data` 資料夾，放在 `member_a.py` 同一層。請確認能看到以下項目。

- `openabc_data/splits/set2/` 下的 train.csv、val.csv、test.csv
- `openabc_data/synthID2Vec.pickle`
- `openabc_data/design_graphs.pt`（重建及檢查 A 的圖特徵需要）

採用同一課程版 OpenABC-D 的 Set 2。14 張圖建立訓練排名，4 張驗證圖用於挑選更新速率，9 張測試圖用於最終評估。實驗以查表方式讀取已有的合成結果。

## 使用隨附的 A_output 重跑搜尋

使用 Python 3.11 或 3.12，在專案目錄執行。整合驗證環境為 Python 3.12.16。重跑會更新 B_output 與 index.html，請在副本操作。

```shell
python run_all.py
```

這一步只需 Python 標準函式庫，依序執行以下指令。

```shell
python read_for_B.py
python member_b.py val
python member_b.py test
python audit.py
python build_site.py
```

預期驗證階段選出 η = 0.25。audit.py 應印出兩行 PASS。

```text
PASS val 132 runs 13200 queries 528 snapshots
PASS test 297 runs 29700 queries 1188 snapshots
```

可另執行 `python check_cases.py`，重算權重、命中率及個案的名次和首次查詢輪次。此檢查針對本次固定版本。若修改研究方法，須重新核對案例、template.html 內的文字和 REPORT.md。網頁預先載入實驗紀錄，只有表格與曲線會隨建置自動更新。

## 從電路圖重建 A

安裝套件後執行以下步驟，會覆寫 A_output。verify_features.py 以另一種圖遍歷方式核對原始課程檔的 27 張圖與 6 項特徵。

```shell
python -m pip install -r requirements.txt
python member_a.py
python check_a.py
python ablation_a_v2.py
python verify_features.py
python run_all.py
python check_cases.py
```

## 實驗紀錄

| 檔案 | 內容 |
|---|---|
| A_output/graph_features.csv 與 neighbors.csv | 27 張圖的結構特徵與三近鄰 |
| A_output/for_B_val.json 和 for_B_test.json | 固定排名、全域排名及初始權重 |
| A_output/ablation_v2 | 驗證集特徵消融實驗、iir 個案及圖表 |
| B_output/validation_grid.csv 和 frozen.json | 驗證選參數結果及輸入檔摘要 |
| B_output/test_trace.csv | 逐輪查詢、當時最佳值及權重 |
| B_output/test_results.csv 和 test_summary.csv | 分電路結果、平均 Gap 和命中已知最優的比例 |
| export_abc.py 與 example1151.abc | 展示操作順序用的腳本，另需相符的 input.bench 和 ABC 才能重新合成 |

## 資料來源和工作分配

[OpenABC-D 論文](https://arxiv.org/abs/2110.11292) · [資料發布頁](https://zenodo.org/records/6399454) · [課程資料來源及授權說明原文](CREDITS.md)

本專題採用課程整理的圖張量和切分資料。CREDITS.md 描述課程原始資料包，課程的其他工具與資料請從課程專案取得。實驗比較原始 AND 數，沒有用目標電路全體結果的平均數與標準差作為搜尋輸入。ABC 指令名稱對照依 [OpenABC](https://github.com/NYU-MLDA/OpenABC) 的 datagen/utilities/synthID2SeqMapping.py。

- **黃友煜（組員 A）**　圖結構特徵、相似度計算、初始推薦排名、消融實驗、GitHub 部署與簡報製作。
- **鍾佳峻（組員 B）**　自適應搜尋、隨機基準、查詢稽核、實驗結果比較與網頁整合。

AI 協助範圍和檢查方式見 REPORT.md。
