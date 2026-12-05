# CS2 Major Pick’Em Core

预测 16 队、五轮瑞士制 Major 阶段中一张十格作业至少命中五格的概率。3–0、普通晋级和 0–3 分别选 2、6、2 支队，普通晋级只计 3–1 或 3–2。支持全程 BO3，以及普通场 BO1、晋级和淘汰场 BO3 的赛制。

## 赛前训练

使用 Python 3.10 或更高版本。已有各队对阵胜率时，选卡和算分只需要 NumPy。自行训练使用完整依赖。

```sh
python -m pip install -r requirements.txt
python train.py --history matches.jsonl --stage stage.json --lineups ranks.json --output forecast.json
```

- `matches.jsonl` 每行一场已结束的系列赛。必填字段为 `id`（唯一标识）、`date`（YYYY-MM-DD）、`first` 和 `second`（统一的队名）、`best_of`（1、3 或 5）、`won`（第一队赢填 1，输填 0）。可选的 `maps` 形如 `[["ancient",1],["mirage",0]]`，方向同样以第一队为准。每场比赛只提供一次。
- `stage.json` 必填 `date` 和 `seeds`，种子按官方顺序列出 16 队。用 `all_bo3: true` 指定全程 BO3。可用 `map_pool` 指定赛季地图池。可选的 `rosters` 是包含 `team`、`published`、`players` 的记录列表，只接受开赛日前公布的五人名单。
- 可省略 `--lineups`。如提供，排名文件是按发布日期递增的快照数组，每条含 `published`、`as_of` 和 `teams`。每支队的格式为 `[队名, 名次, 积分, 五名选手的名称列表]`。数据不足时阵容模型退回基础组合。
- 可用 `--confirmed earlier.jsonl` 传入已经结束的上一阶段比赛，格式同历史文件，供当前阶段状态更新。模型按日期切分训练、调参和校准窗口，需在开赛前 60 天以前、前 60 至 30 天、前 30 天至前两天都提供足够历史。可用 `--train-from YYYY-MM-DD` 限定训练起点。

基础组合使用 Elo、逻辑回归、XGBoost 和 MLP。另两组预测分别加入排名积分，以及根据阵容变动校准的神经网络组合。默认按 50% 排名组合、25% 基础组合、25% 自适应组合生成整届赛事。实验对照可以用 `--window-elo later` 或 `opening` 单独输出窗口 Elo 与排名模型的混合预测。

## 赛前选卡

```sh
python optimize.py forecast.json --top 5 --seed 42
g++ -O3 -std=c++20 shortlist.cpp -o shortlist
python optimize.py forecast.json --search-exe ./shortlist --draws 40000 --top 5
```

第一条使用多起点局部搜索。后两条编译并启用全组合搜索，Windows 把可执行文件名写成 `shortlist.exe`。在 16,384 次独立瑞士轮模拟上遍历全部 **10,090,080** 种合法作业，保留 2,048 份候选，再用独立样本复选。输出按复选分数排序，每张卡另附留出样本的过五概率。遍历所有填法保证覆盖搜索空间，模拟误差仍会影响候选排序。

## 赛中算分

在本地 `forecast.json` 中添加 `cards` 和 `completed`。前者是“作业名 → 十格”的对象，十格对象包含 `3-0`、`advances` 和 `0-3` 三个队名数组。后者按轮列出已完赛的 `[胜方,负方]`，当前轮可以只填一部分。可以一次计算多份作业。

```sh
python exact_swiss.py forecast.json --draws 50000 --seed 42
python exact_swiss.py forecast.json
```

第一条适用于开赛前和任意轮次。第二条适用于至少打完两轮时，逐一计算所有剩余赛果的概率。两轮刚结束时还有 17 场，共 131,072 种走向。工具按战绩、对手成绩、种子和交手历史重算配对，并根据已知赛果更新模型权重。输出含每张作业的过五概率和命中 0 到 10 格的分布。

自带胜率时，输入包含 `seeds`、`all_bo3` 和 `models`。每个模型需要正数 `weight` 和按种子顺序排列的 16×16 `bo3` 矩阵；混合赛制还需要 `bo1`。第 i 行第 j 列表示 i 战胜 j 的概率，反向两格之和须为 1。传入赛前矩阵可避免对已完赛结果重复计权。所有比赛、名单、模型输出和参赛者作业由调用者在本地提供。

## 许可证与来源

本项目的全部源码和文档采用 MIT 许可证。项目版权署名为 osuphi，许可文件同时保留了窗口 Elo 参考项目的原始版权声明。[查看完整许可证](LICENSE)

瑞士轮配对依据 Valve 的 Major 补充规则。窗口 Elo 参考 holygodly 的实现。[Valve 规则](https://github.com/ValveSoftware/counter-strike_rules_and_regs/blob/main/major-supplemental-rulebook.md) · [Elo 参考实现](https://github.com/holygodly/CS2-Major-ELO-PickEm-Predictor) · [ML 参考项目](https://github.com/holygodly/CS2-Major-ML-PickEm-Predictor)
