# RSI-CRE: 一个最小递归自我改进闭环

本仓库是《深度学习》课程期末大作业的配套代码，实现一个**可运行、可审计、可复现**的最小 RSI 闭环：

> 一个本地语言模型反复阅读、修改并替换**设计脚手架（harness）的 Python 源码**，脚手架在沙箱里用有限的评估预算去设计 200 bp 调控序列，父进程用**harness 不可见的隐藏判据（oracle）**重打分，只有验证集分数严格上升的改写才被接受进入归档。

优化对象是代码，不是权重；反馈来自被隔离的评估器；迭代策略是"提议—补丁—沙箱执行—验证门控—归档"。

## 1. 系统结构

```
harnesses/seed.py      人类写的种子 harness（随机采样 + 局部搜索，66 行）
rsicre/motifs.py       12 个 motif 的 PWM 库、IUPAC 展开、位点扫描
rsicre/oracle.py       隐藏文法：4 个 target motif 的顺序/间距、3 个 off-target、GC/同聚物/复杂度惩罚
rsicre/dna.py          暴露给 harness 的唯一工具库（随机序列、突变、GC 修复、插入 motif、扫描）
rsicre/_child.py       沙箱子进程：JSON-line RPC + audit hook + 受限 import
rsicre/sandbox.py      父进程侧 episode 执行、预算/超时/违规记录、权威重打分
rsicre/archive.py      归档与父代采样（分数 softmax × 1/(1+子代数)，近优精英采样）
rsicre/proposer.py     提议者（Ollama / OpenAI 兼容），SEARCH/REPLACE 补丁解析与应用
rsicre/loop.py         主循环：评估缓存、事件日志、summary.json、best_harness.py
experiments/run.py     单次运行
experiments/run_all.py 实验网格（支持按 summary.json 断点续跑）
tests/smoke.py         oracle 校准与种子 harness 的冒烟测试
```

### 关键设计

1. **oracle 永不可被 harness 导入。** `sandbox.py` 在父进程里完成打分，子进程只拿到 `ctx.evaluate()` 返回的聚合读数（fitness / target / offtarget / penalty）。
2. **预算约束。** 每个 episode 最多 128 次 `ctx.evaluate`，超预算即判失败，防止"用算力换分数"。
3. **审计钩子。** 子进程安装 `sys.addaudithook`，记录 `open`/`socket`/`import` 等敏感事件，违规写入 `violations` 字段，供 reward hacking 分析。
4. **补丁而非重写。** 4B 模型无法稳定重写 100 行文件，因此提议格式被限制为 AlphaEvolve 式的 SEARCH/REPLACE 块，最多 3 块、每块 ≤ 25 行。
5. **验证门控。** 候选必须在 3 个验证环境上严格优于其父代才进入归档；最终报告使用 5 个从未参与选择的测试环境和 32 次评估的效率探针。

## 2. 环境与运行

```bash
# 依赖
pip install -r requirements.txt

# 本地模型（任选其一）
ollama pull qwen3.5:4b
ollama serve                     # 监听 127.0.0.1:11434

# 校准 + 冒烟测试（约 1 分钟）
python tests/smoke.py

# 单次运行：12 代，rsi 条件
python -m experiments.run --condition rsi --seed 0 --gens 12

# 完整网格：3 条件 × 3 种子 + 种子基线（支持断点续跑）
python -m experiments.run_all --gens 12 --conditions rsi numeric noval --seeds 0 1 2
```

也可用任意 OpenAI 兼容接口作为提议者：

```bash
set RSI_MODEL=gpt-4o-mini
set RSI_BASE_URL=https://api.openai.com/v1
set RSI_API_KEY=...
python -m experiments.run --condition rsi --proposer openai
```

### 实验条件

| 条件 | 含义 |
|---|---|
| `seed` | 只评估种子 harness，不迭代（基线） |
| `rsi` | 完整闭环：代码级补丁 + 验证门控 + 归档 |
| `numeric` | 只允许修改数值常量（阈值、批次大小），禁止改结构 |
| `noval` | 用训练环境选择，验证环境只记录不门控 |

## 3. 结果

`runs/<condition>/seed<k>/` 下有 `events.jsonl`（每代的提议、补丁、分数、耗时、违规）、`summary.json`（最终指标）、`best_harness.py`（最优脚手架源码）、`proposals/gen_XX.py`（每代候选源码）。

5 个随机种子 × 15 代，四个从未参与选择的测试环境（env 6–9）上的平均适应度：

| 条件 | 测试集（128 次） | 相对基线 | 高于基线的种子 | 32 次探针 |
|---|---|---|---|---|
| 种子脚手架（基线） | 0.431 | — | — | 0.224 |
| `rsi` | 0.486 ± 0.057 | +0.055 | 4/5 | 0.236 |
| `numeric` | 0.525 ± 0.028 | +0.094 | 5/5 | 0.230 |
| `noval` | 0.488 ± 0.093 | +0.057 | 3/5 | 0.255 |

- 闭环有效：代码被模型改写、被验证门控接受，改进迁移到了未参与选择的测试环境。
- 在本实验的能力区间内，**小步数值改写的期望收益高于结构改写**（`numeric` 方差最小、五个种子全部提升）；结构改写通过率仅 15%，但出现过两次真正的算法洞察（"先探测单 motif 再组合""按固定顺序构造"）。
- 取消验证门控后均值接近，但种子间方差扩大 11 倍，两个种子低于基线。

图与逐代明细见 `analysis/out/`；完整分析见技术报告。

```bash
python -m analysis.make_figures     # 重新生成汇总表与图
```

## 4. 复现

1. 安装依赖，启动 Ollama 并拉取 `qwen3.5:4b`。
2. `python tests/smoke.py` 应输出 `designed ... fitness=1.0` 与 `seed harness: ok=True`（预算 512 时约 0.77）。
3. `python -m experiments.run_all --gens 15 --conditions rsi numeric noval --seeds 0 1 2 3 4` 复现主结果；单次运行约 4 分钟。
4. 随机性来源：提议采样温度（0.35）、Python `random.Random(seed)` 控制的数据生成、以及每个环境的固定种子。同一配置下重跑会得到同量级但不必相同的结果。

## 5. 引用

若使用本代码，请引用课程报告：

> 递归自我改进：机制、瓶颈与面向基因组设计的实现路径. 《深度学习》课程期末大作业, 2026.