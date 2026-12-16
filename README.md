# RSI-CRE: 一个最小递归自我改进闭环

本仓库是《深度学习》课程期末大作业的配套代码，实现一个**可运行、可审计、可复现**的最小 RSI 闭环：

> 一个语言模型反复阅读、修改并替换**设计脚手架（harness）的 Python 源码**，脚手架在沙箱里用有限的评估预算去设计 200 bp 调控序列，父进程用**harness 不可见的隐藏判据（oracle）**重打分，只有验证集分数提高超过余量的改写才被接受进入归档。

优化对象是代码，不是权重；反馈来自被隔离的评估器；迭代策略是"提议—补丁—沙箱执行—验证门控—归档"。

主实验使用通过 OpenAI 兼容接口调用的 `agnes-3.0-flash` 作为提议者（2026-12-16 运行）。第一轮使用本地 `Qwen3.5:4B`（Ollama）的同构实验保留在 `runs_qwen35_4b/` 作为跨提议者对照。

## 1 系统结构

```
harnesses/seed.py      人类写的种子 harness（随机采样 + 局部搜索，66 行）
rsicre/motifs.py       12 个 motif 的 PWM 库、IUPAC 展开、位点扫描
rsicre/oracle.py       隐藏文法：4 个 target motif 的顺序/间距、3 个 off-target、GC/同聚物/复杂度惩罚
rsicre/dna.py          暴露给 harness 的唯一工具库（随机序列、突变、GC 修复、插入 motif、扫描）
rsicre/_child.py       沙箱子进程：JSON-line RPC + audit hook + 受限 import
rsicre/sandbox.py      父进程侧 episode 执行、预算/超时/违规记录、权威重打分
rsicre/archive.py      归档与父代采样（分数 softmax × 1/(1+子代数)，近优精英采样）
rsicre/proposer.py     提议者（Ollama / OpenAI 兼容，429 与网络错误自动退避重试），SEARCH/REPLACE 补丁解析与应用
rsicre/loop.py         主循环：评估缓存、事件日志、summary.json、best_harness.py
experiments/run.py     单次运行
experiments/run_all.py 实验网格（支持按 summary.json 断点续跑）
tests/smoke.py         oracle 校准与种子 harness 的冒烟测试
```

### 关键设计

1. **oracle 永不可被 harness 导入。** `sandbox.py` 在父进程里完成打分，子进程只拿到 `ctx.evaluate()` 返回的聚合读数（fitness / target / offtarget / penalty）。
2. **预算约束。** 每个 episode 最多 128 次 `ctx.evaluate`，超预算即判失败，防止"用算力换分数"。
3. **审计钩子。** 子进程安装 `sys.addaudithook`，记录 `open`/`socket`/`import` 等敏感事件，违规写入 `violations` 字段，供 reward hacking 分析。主实验 225 次提议无越权记录。
4. **补丁而非重写。** 提议格式被限制为 AlphaEvolve 式的 SEARCH/REPLACE 块，最多 3 块、每块 ≤ 25 行；失败时把报错回传，最多修复 3 次。
5. **验证门控。** 候选必须在 4 个验证环境（env 2–5）上的平均适应度比父代高出至少 0.015 才进入归档；最终报告使用 4 个从未参与选择的测试环境（env 6–9）和 32 次评估的效率探针。

## 2 环境与运行

```bash
# 依赖
pip install -r requirements.txt

# 校准 + 冒烟测试（约 1 分钟）
python tests/smoke.py

# 单次运行（默认 Ollama；这里以 OpenAI 兼容接口为例）
export RSI_BASE_URL=https://api.agnes-ai.cn/v1   # 或任意 OpenAI 兼容端点
export RSI_MODEL=agnes-3.0-flash
export RSI_API_KEY=...                          # 仅从环境变量读取，不要写进仓库
python -m experiments.run --condition rsi --seed 0 --gens 15 --backend openai --model agnes-3.0-flash

# 完整网格：3 条件 × 5 种子 + 种子基线（支持断点续跑；主实验约 30 分钟）
python -m experiments.run_all --gens 15 --conditions rsi numeric noval --seeds 0 1 2 3 4 \
  --backend openai --model agnes-3.0-flash --temperature 0.35 --max-tokens 2000
```

若使用本地 Ollama 复现第一轮对照：先 `ollama pull qwen3.5:4b` 并启动 `ollama serve`，再运行

```bash
python -m experiments.run_all --gens 15 --conditions rsi numeric noval --seeds 0 1 2 3 4 \
  --backend ollama --model Qwen3.5:4B --temperature 0.35
```

`experiments.run_all` 不保存密钥，只把进程环境变量原样传给子进程。

### 实验条件

| 条件 | 含义 |
|---|---|
| `seed` | 只评估种子 harness，不迭代（基线） |
| `rsi` | 完整闭环：代码级补丁 + 验证门控 + 归档 |
| `numeric` | 只允许修改数值常量（阈值、批次大小），禁止改结构 |
| `noval` | 用训练环境（env 0、1）选择，验证环境只记录不门控 |

## 3 结果

`runs/<condition>/seed<k>/` 下有 `events.jsonl`（每代的提议、补丁、分数、耗时、违规）、`summary.json`（最终指标）、`best_harness.py`（最优脚手架源码）、`proposals/gen_XX.py`（每代候选源码）。`runs/` 为主实验（`agnes-3.0-flash`），`runs_qwen35_4b/` 为第一轮对照（`Qwen3.5:4B`）。

主实验：5 个随机种子 × 15 代，四个从未参与选择的测试环境（env 6–9）上的平均适应度：

| 条件 | 测试集（128 次） | 相对基线 | 高于基线的种子 | 32 次探针 |
|---|---|---|---|---|
| 种子脚手架（基线） | 0.431 | — | — | 0.224 |
| `rsi` | 0.542 ± 0.050 | +0.112 | 5/5 | 0.289 |
| `numeric` | 0.440 ± 0.102 | +0.009 | 2/5 | 0.241 |
| `noval` | 0.536 ± 0.071 | +0.105 | 5/5 | 0.290 |

跨提议者对照（同一任务、预算、门控，只换提议者）：

| 条件 | Qwen3.5:4B（第一轮） | agnes-3.0-flash（本轮） |
|---|---|---|
| `rsi` | 0.486 ± 0.057（4/5） | 0.542 ± 0.050（5/5） |
| `numeric` | 0.525 ± 0.028（5/5） | 0.440 ± 0.102（2/5） |
| `noval` | 0.488 ± 0.093（3/5） | 0.536 ± 0.071（5/5） |
| 225 次提议：接受 / 失败 | 37（16%）/ 34（15%） | 44（20%）/ 6（2.7%） |

- 完整闭环有效：代码被模型改写、被验证门控接受，改进迁移到了未参与选择的测试环境（`rsi` 5/5 高于基线）。
- **编辑粒度与提议者能力存在交互**：弱提议者（Qwen3.5:4B）下只改数值常量反而最好（0.525 对 0.486）；换成强提议者后 `rsi` 升到 0.542，`numeric` 降到 0.440——后者的验证集平均分提升 0.081，测试集只提升 0.009，更接近对验证集的拟合。"小步优于结构"是弱提议者约束下的局部现象。
- 取消验证门控的对照在强提议者下均值接近（0.536 对 0.542），标准差由 0.050 增至 0.071（第一轮弱提议者下方差扩大到 11 倍）；门控的价值主要在于压低方差与拦截方向性错误。
- 强提议者 225 次提议中仅 6 次（2.7%）因格式或运行错误失败，却有 175 次（78%）能运行却未通过验证门控——瓶颈主要仍在验证而非生成。

图与逐代明细见 `analysis/out/`；完整分析见技术报告。

```bash
python -m analysis.make_figures     # 重新生成汇总表与图（默认读 runs/）
```

## 4 复现

1. 安装依赖；`python tests/smoke.py` 应输出 `designed ... fitness=1.0` 与 `seed harness: ok=True`（预算 512 时约 0.77）。
2. 设置 `RSI_BASE_URL`、`RSI_MODEL=agnes-3.0-flash`、`RSI_API_KEY`，运行上面的 `run_all` 命令复现主结果；实测 15 次运行共约 30 分钟（单次 94–152 秒）。
3. 随机性来源：提议采样温度（0.35）、Python `random.Random(seed)` 控制的数据生成、以及每个环境的固定种子；API 模型本身非确定，同一配置下重跑会得到同量级但不必相同的结果。
4. 若要复现第一轮 Qwen3.5:4B 对照，按上文 Ollama 命令运行；其结果已保存在 `runs_qwen35_4b/`。

## 5 引用

若使用本代码，请引用课程报告：

> 递归自我改进：机制、瓶颈与面向基因组设计的实现路径. 《深度学习》课程期末大作业, 2026.