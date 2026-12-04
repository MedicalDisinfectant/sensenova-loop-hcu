# SenseNova-Loop-9B 海光 BW1000 性能瓶颈分析与优化方案设计

> **阶段：V0 原始 SGLang 实现与 CUDA Graph 对照实验**  
> 实验日期：2026-12-04 | 平台：海光 BW1000 | BF16 / TP1 / PP1 / NHD  
> 工作目录：`patches/v0_profling/`  
> 本阶段不修改模型计算逻辑，不接入 mHC 融合或专项 GEMM 调优。后续方案及收益预测均等待独立实验验证。

## 1. 摘要：本阶段解决了什么问题

模型适配完成后，首先需要明确推理性能受限于何处，而不是直接选择某一种算子或矩阵实现。本阶段从 Graph OFF 的 CPU/GPU 原始 Trace 入手，逐步定位高频小算子，再通过保持模型代码不变的 Graph OFF/ON 实验验证执行框架瓶颈，并分析开启 Graph 后仍存在的 GPU 计算开销。

本阶段形成三项关键判断：

| 判断 | 数据依据 | 下一步决策 |
|---|---|---|
| 重复调度与 Kernel 提交是重要的执行框架瓶颈 | Graph OFF 每 Decode step 41,765 个 GPU Kernel；正常 TPOT 595.95 → 169.21 ms（3.52 倍） | 当前 C1 工况以 Graph ON 为后续模型级基线 |
| mHC 的重复小矩阵计算是尚未解决的主要 GPU 热点 | OFF 中 LogSumExp 关联 Kernel 占 GPU 累计时间 62.75%；ON 中逐元素与归约合计仍占 76.88%，且保留相同 Kernel 签名 | 优先验证 Sinkhorn 计算链融合，并根据新热点逐步扩展 |
| 矩阵计算可能在小算子优化后成为新的瓶颈 | ON 中 GEMM 候选已占 22.24%；条件模拟表明小算子时间充分压缩后，其相对占比可能超过 50% | 融合后重新 Profiling，按剩余真实 GEMM 调用开展库实现分析及寻优 |

上述第一项有正常推理 A/B 实测支持，第二项有 CPU/GPU 关联和 Graph ON GPU Trace 支持，第三项是基于当前数据的条件预测。不能把预测写成已经实现的优化成果。

## 2. 为什么需要先做 Profiling？

端到端 Benchmark 可以回答模型生成速度有多快，但无法解释延迟来自 CPU 调度、GPU 执行、同步等待，还是模型内部特有的计算结构。SenseNova-Loop-9B 的 mHC 计算路径与常规大语言模型有所不同，不能仅根据模型大小假定 GEMM 一定是首要瓶颈。

首先需要回答：

1. 一次 Decode forward 包含多少次 GPU Kernel 提交，执行粒度是否合理？
2. GPU 的累计执行时间集中在哪些算子，是否存在高频重复的小规模计算？
3. 这些算子对应模型中的哪一段源码、何种实际张量形状？
4. 在不改变模型数学语义的前提下，能否先改善执行方式，再改善具体计算实现？

因此先关闭 Graph，保留原始 V0，以便观察 ATen、HIP Runtime 与 GPU Kernel 的对应关系。通过正常性能 A/B 验证调度假设后，再从 Graph ON 的实际剩余热点推导下一阶段方案。

## 3. 实验配置与完整复现过程

### 3.1 固定实验工况

| 项目 | 配置 |
|---|---|
| 模型 | SenseNova-Loop-9B |
| GPU | 海光 BW1000，单卡 |
| 权重精度 | BF16；mHC Router 中包含 FP32 计算 |
| 并行 | TP1 / PP1 |
| Attention / Linear Attention | Triton / Triton |
| KV Cache | NHD 对应开关：`SGLANG_USE_HND_KVCACHE=0`、`SGLANG_KV_LAYOUT_HCU_FA=0` |
| Context length / Max running requests | 2048 / 64（服务上限，不是本次并发） |
| 实际并发 / 请求数 | 1 / 1 |
| Input / Output | 128 / 64 tokens |
| Benchmark | `random-ids`；warmup=1，seed=20261127，temperature=0 |
| Graph OFF / ON | 原始逐次提交 / Decode full graph，capture BS=[1,2,4] |
| Prefill Graph | 两组均 disabled |
| Profiling | CPU + GPU，按 Prefill/Decode 采集，记录调用栈与 shape |
| 正常性能测试 | 每种 Graph 模式 3 轮，不开 Profiler |

选择 C1 是为了降低多请求竞争、排队及动态 batch 的影响。本文结论限于该诊断工况，不能直接外推至 C8、C64 或长序列、多模态推理。

### 3.2 从启动到归档的命令

所有命令均从仓库根目录 `sensenova-port` 开始。脚本沿用已经在服务器部署的版本；本报告包新增 `graph_ab_evidence.py`，不替换现有启动和采集脚本。

```bash
cd patches/v0_profling
mkdir -p images

# 1. 启动原始 V0，Graph OFF
# 如已有本目录启动的服务，先 bash stop_v0.sh
bash start_v0.sh
tail -f server.log
# 等待服务 ready，Ctrl+C 仅退出 tail
```

随后执行：

```bash
# 2. 检查服务，再采集 Graph OFF 原始 Profiling
curl --noproxy '*' -fsS http://127.0.0.1:30000/health
bash start_v0_profling.sh

# 3. 分析原始 Decode Trace，不需要再次运行模型
P=$(cat latest_profile_dir.txt)
D=$(find "$P" -name '*-DECODE.trace.json.gz' | head -n 1)
python3 inspect_v0_trace.py "$D" | tee "$P/trace_inspection.txt"

# 4. Graph OFF 正常性能测试（不含 Profiler）
bash bench_v0_graph_ab.sh off

# 5. 切换到原始 V0 Graph ON，仅更改 Graph 设置
bash stop_v0.sh
bash start_v0_graph_on.sh
tail -f server.log
# 等待服务 ready 后 Ctrl+C 退出 tail
```

```bash
# 6. Graph ON 正常性能测试及 Profiling
curl --noproxy '*' -fsS http://127.0.0.1:30000/health
bash bench_v0_graph_ab.sh on
bash start_v0_graph_on_profling.sh

# 7. 复算本次归档的全部对照证据
python3 graph_ab_evidence.py | tee graph_ab_evidence.txt

# 8. 归档结果并停止服务
tar -czf v0_graph_ab_results.tar.gz \
    "$(cat latest_graph_off_bench_dir.txt)" \
    "$(cat latest_graph_on_bench_dir.txt)" \
    "$(cat latest_graph_on_profile_dir.txt)"
bash stop_v0.sh
```

`graph_ab_evidence.py` 默认指向本文这次实验的确切时间戳目录。若以后重新采集，需要显式传入 `--off-bench`、`--on-bench`、`--off-profile`、`--on-profile`，不能误把新旧目录拼接成同一次对照。

### 3.3 确认采集有效，明确数据口径

![V0 original profiling setup](images/01_profile_setup.png)

**图 1. 原始服务器截图：Graph OFF 启动配置与采集完成情况。**

从图中可确认 `--disable-cuda-graph`、BF16、TP1/PP1，以及 `Successful requests: 1`、64 个输出 Token、两份阶段 Trace 和 `TRACE_SUMMARY_COMPLETE`。截图末尾空路径报错来自 `ls -lh "$D" "$E"` 中未设置的路径变量，不代表采集失败；图 3 同时给出了 EXTEND 和 DECODE 的有效统计。

图 1 中开启 Profiler 后的 TPOT 为 2668.48 ms，Max ITL 为 112474.81 ms。大型 Trace 保存、CPU/GPU tracing、shape 与调用栈记录带来明显扰动。因此：

- 正常性能收益以无 Profiler 的 Benchmark 为准。
- Kernel 时间占比以本份 Trace 的累计 GPU Kernel 时间为分母，不是端到端延迟占比。
- CPU inclusive time、Runtime 时间、GPU 时间存在嵌套或异步重叠，不直接相加，也不据此推算 GPU SM 利用率。

## 4. 第一阶段：发现高频 Kernel 提交与小算子热点

### 4.1 从整体执行粒度提出调度瓶颈假设

![Decode overview](images/02_decode_overview.png)

**图 2. 原始服务器截图：Graph OFF Decode 全局统计。**

10 个 Decode step 共记录 417,650 个 GPU Kernel，累计 GPU 时间 2250.127 ms。每 step 约 41,765 个 Kernel，平均单次 Kernel 时间仅 5.39 μs。一次只处理一个新 Token 的 forward，为何需要如此多次 GPU 提交？

![HIP launch counts](images/03_hip_launch.png)

**图 3. 原始服务器截图：阶段 Kernel 数量及 HIP Launch 统计。**

| 指标 | Graph OFF Decode 10 steps | 平均每 step |
|---|---:|---:|
| GPU Kernel 数 | 417,650 | 41,765 |
| GPU Kernel 累计时间 | 2250.127 ms | 225.013 ms |
| `hipLaunchKernel` | 409,280 | 40,928 |
| `hipExtModuleLaunchKernel` | 5,970 | 597 |
| `hipModuleLaunchKernel` | 2,400 | 240 |
| 三类 Launch 累计时间 | 2147.209 ms | 214.721 ms |

三类 Launch 调用次数之和与 GPU Kernel 数相同。大量微秒级 Kernel 需要逐次分发与提交，提示执行框架开销可能很大。Prefill 一步处理 128 个输入 Token，却也仅比单个 Decode step 多出约 462 个 Kernel，进一步提示这些调用主要受固定执行流程支配。

**初步方案：** 先用 CUDA Graph 将稳定的 Decode 计算序列预捕获并重放。Graph 可能减少重复的 Python/ATen 分发和主机提交，但不能直接推导出具体 TPOT 降幅，也不会自动合并 GPU 内部的计算节点。这个假设需要后面的 OFF/ON 实验验证。

### 4.2 从热点排名判断 GPU 计算的主要矛盾

![Raw kernel and ATen hotspots](images/04_raw_hotspots.png)

**图 4. 原始服务器截图：GPU Kernel 与 CPU ATen 算子排名。**

图中最大的单个 GPU Kernel 是 `Cijk_...SB_Bias...`，960 次累计 261.874 ms；但紧随其后的逐元素加法、Max/Sum Reduction、指数、对数、比较等算子呈现 19,200、38,400、76,800 的倍数关系。四类主要 Max/Sum Reduction 合计 703.469 ms，占 GPU 累计时间约 31.26%。

按完整 `gpu_kernels.csv` 分类，而非仅累计截图前几行：

| 分类 | Kernel 数 | 累计时间（ms） | 占比 |
|---|---:|---:|---:|
| Elementwise | 329,640 | 914.130 | 40.63% |
| Reduction | 78,770 | 721.975 | 32.09% |
| GEMM 候选 | 5,970 | 590.967 | 26.26% |
| Other | 3,270 | 23.055 | 1.02% |
| 合计 | 417,650 | 2250.127 | 100% |

分类规则：`Cijk_` 前缀为 GEMM 候选，`reduce_kernel<` 为归约，`elementwise_kernel` 为逐元素，其余为 Other。GEMM 候选包括可能的 BMM 及后处理，尚未等同于实际 rocBLAS API。

逐元素与归约合计占 97.79% 的 Kernel 数、72.71% 的 GPU 累计时间。这使分析重心从单个大矩阵转向高频小计算。CPU 排名也显示 `aten::logsumexp` 有 76,800 个事件，随后是 abs、sub、amax、sum 等。由于 CPU 事件存在嵌套，不能直接将其 inclusive time 当成独占 CPU 时间，必须进一步关联真实 GPU 事件。

### 4.3 追查 LogSumExp 的实际 Shape 与 Kernel 归属

![Operator correlation](images/05_operator_correlation.png)

**图 5. 原始服务器截图：ATen Shape、Python 调用计数与 CPU → Runtime → GPU 关联。**

分析方法是选择外层 ATen 操作区间，在相同 CPU 线程中定位 HIP Launch，再通过 correlation ID 匹配 GPU Kernel。选定操作共匹配 351,570 个唯一 Launch ID，没有需要排除的重复匹配。该方法针对当前 Graph OFF Trace，不适用于直接解析 Graph replay 内所有 ATen 调用。

`aten::logsumexp` 的输入为 FP32 `[1,2,2]`，其 76,800 个事件由两层嵌套记录组成；实际外层操作是 38,400 次。所有外层调用都匹配 9 个 GPU Kernel：

| 指标 | 实际数据 |
|---|---:|
| 外层 LogSumExp | 38,400 次 |
| 对应 GPU Kernel | 345,600 次 |
| 每次外层 LogSumExp 的 Kernel 数 | 9 |
| 占全部 GPU Kernel 数 | 82.75% |
| 对应累计 GPU 时间 | 1411.987 ms |
| 占全部 GPU 累计时间 | 62.75% |
| 单次外层操作平均累计 GPU 时间 | 36.770 μs |

首条关联样本包含 Max、Abs、CompareEq、MaskedFill、Add/Sub、Exp、Sum、Log、Add，共 9 个 Kernel，累计 56.951 μs（单条样本，不是全量平均）。

这个结果表明：主要热点不是某个大规模归约，而是对仅有四个 FP32 元素的 2×2 矩阵反复使用通用计算链。至此已经由实际 Trace 确认了需要调查的具体操作。

### 4.4 回到 mHC 源码，解释高频计算为何产生

![mHC router source](images/06_mhc_router_source.png)

**图 6. 原始服务器截图：`SenseNovaMHCRouter.forward` 与 `merge`。**

第 64～70 行显示原始 Sinkhorn 计算：

```python
mix = logits[..., 2 * self.streams :].unflatten(
    -1, (self.streams, self.streams)
)
for _ in range(self.iterations):
    mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
    mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
mix = mix.exp()
```

结合图 5，10 个 Decode step 中 `_mhc_layer` 调用 480 次、Router forward 调用 960 次。由 38,400 次外层 LogSumExp 与每轮两次归一化，可以推导：

```text
38,400 / 960 / 2 = 20 iterations per Router
96 Router calls / step × 20 iterations × 2 LogSumExp
    = 3,840 outer LogSumExp calls / step
3,840 × 9 = 34,560 related GPU kernels / step
```

这与原始 Trace 完全对应。48 次 `_mhc_layer` 是逻辑执行次数，不等于 48 组独立物理权重；20 次迭代目前由源码循环和 Trace 计数共同推导，实际配置及 `_mhc_layer` 两处 Router 调用仍建议按附录命令截图确认。

**阶段判断：** 高频小算子来源已经明确。但此时仍需区分「主机反复提交」和「GPU 内部计算本身」两部分。先验证 Graph 能否有效改善执行框架，再决定是否值得改变计算粒度。

## 5. 第二阶段：CUDA Graph OFF/ON 控制变量实验

### 5.1 验证确实只切换了执行方式

原始启动命令差异：

```diff
- --disable-cuda-graph
+ --cuda-graph-max-bs 4
```

核对三个归档的 `model_source.sha256`，Graph OFF Benchmark、Graph ON Benchmark、Graph ON Profiling 的 `sensenova_loop.py` 哈希均为：

```text
0e35fed31cb77c80b0d291f43fe0a6cf4510b986ccd21276f49000cf549f7793
```

该哈希与图 6 中当前 V0 源文件一致。实际配置显示：

| 参数 | OFF | ON |
|---|---|---|
| Decode Graph backend | disabled | full |
| Prefill Graph backend | disabled | disabled |
| Decode capture batch | — | 1、2、4 |
| `mem_fraction_static` | 0.803 | 0.803 |
| `max_total_num_tokens` | 329,533 | 329,533 |
| dtype / TP / PP | BF16 / 1 / 1 | BF16 / 1 / 1 |
| Torch Compile / speculative | OFF / OFF | OFF / OFF |

服务日志实际出现 `cuda graph: False` 与 `cuda graph: True`，证明 C1 请求确实命中对应执行方式。两次启动的服务端随机种子不同，但客户端 Benchmark 的种子、输入长度及 temperature 相同；本次六轮生成文本完全一致。这里只验证了当前测试请求，不能代替全量模型正确性回归或逐 Token ID/logits 对照。源码哈希只覆盖关键模型文件，也不等同于整个软件栈或权重的完整哈希审计。

**配置及 Graph 命中：**

```bash
python3 graph_ab_evidence.py --section config
```
![img.png](img.png)
截图保存 `images/12_graph_config.png`。可先查看已从归档实测文件复算的 [配置证据](evidence/config.txt)。

<!-- 实际截图上传后插入：![Graph configuration and actual hit](images/12_graph_config.png) -->

### 5.2 正常性能结果验证执行框架瓶颈

![Normal graph benchmark](images/09_graph_ab_tpot.png)

**图 9. 根据六轮原始 Benchmark JSONL 绘制的实测图表（非服务器截图）。**

| 模式 | 第 1 轮 TPOT | 第 2 轮 TPOT | 第 3 轮 TPOT | 中位数 |
|---|---:|---:|---:|---:|
| Graph OFF | 601.00 | 595.25 | 595.95 | 595.95 ms |
| Graph ON | 169.20 | 169.21 | 169.33 | 169.21 ms |

| 指标（3 轮中位数） | Graph OFF | Graph ON | 变化 |
|---|---:|---:|---:|
| Mean TTFT | 666.54 ms | 610.89 ms | 下降 8.35% |
| Mean TPOT | 595.95 ms | 169.21 ms | 下降 71.61%；3.52 倍加速 |
| Output throughput | 1.67 tok/s | 5.67 tok/s | 3.40 倍 |
| 成功请求数 / 输出长度 | 1 / 64 | 1 / 64 | 均完成 |

每种模式三轮结果接近，Graph ON 的 Decode 改善远大于 TTFT 的变化；这与仅开启 Decode Graph、Prefill Graph 保持关闭的设置相符。

**结论一：** 在当前 V0、C1 工况下，Graph 是有效的执行框架优化。仅改变执行方式，即可将正常 TPOT 从 595.95 ms 降到 169.21 ms。不能将全部 426.74 ms 差值精确分解为纯 CPU Launch 时间，因为 Graph 同时改变了主机/设备交互、执行间隙和同步行为，但结果已经充分支持原有调度瓶颈判断。

因此后续模型计算优化以 **169.21 ms/token 的 Graph ON 正常实测基线** 为参照，不将 Graph OFF 的收益重复计入算子融合。

**正常 A/B 性能：**

```bash
python3 graph_ab_evidence.py --section benchmark
```
![img_1.png](img_1.png)
截图保存 `images/13_graph_ab_benchmark.png`。归档复算输出见 [Benchmark 证据](evidence/benchmark.txt)。

<!-- 实际截图上传后插入：![Normal Graph OFF ON benchmark](images/13_graph_ab_benchmark.png) -->

## 6. 第三阶段：Graph ON 后，GPU 计算瓶颈是否仍然存在？

如果 Graph 的收益主要来自提交方式的改变，而没有修改原始 mHC 计算逻辑，那么 Graph 内仍应当存在原来大量重复的归约与逐元素 GPU Kernel。需要实际 Graph ON Decode Trace 验证，而不能根据 CPU `logsumexp` 事件消失就认定热点已经解决。

### 6.1 Host 事件证据：逐次提交已经被 Graph replay 替代

| Decode Trace 指标 | Graph OFF | Graph ON |
|---|---:|---:|
| CPU op 完整事件 | 806,280 | 1,410 |
| CPU LogSumExp 事件 | 76,800 | 0 |
| Runtime 完整事件 | 432,521 | 421 |
| `hipLaunchKernel` | 409,280 | 140 |
| `hipExtModuleLaunchKernel` | 5,970 | 0（未记录） |
| `hipModuleLaunchKernel` | 2,400 | 30 |
| `hipGraphLaunch` | 0 | 10 |

CPU op 事件下降约 99.83%，原来的逐算子 ATen 调度在 Graph replay 期间不再展开。ON 中保留 170 次普通 Launch 和 10 次 Graph Launch，说明绝大部分原始 Kernel 提交已由整图重放承担。

需要特别区分：Graph ON Trace 中 `hipGraphLaunch` 累计约 2524.493 ms，是此次 Profiler 下的 Runtime 事件时间，可能包含追踪、等待等影响；不能把它当作纯 CPU 提交开销，更不能据此否定正常 Benchmark 的 Graph 加速。

**Runtime 前后对照：**

```bash
python3 graph_ab_evidence.py --section runtime
```
![img_2.png](img_2.png)
截图保存 `images/14_graph_runtime.png`，已复算 [Runtime 证据](evidence/runtime.txt)。

<!-- 实际截图上传后插入：![Graph runtime comparison](images/14_graph_runtime.png) -->

### 6.2 先修正 Trace 覆盖口径，再比较 GPU Kernel 数

ON 的汇总显示 375,893 个 GPU Kernel，而 OFF 有 417,650 个。乍看似乎减少了约 10%。但模型代码未变，Graph 本身没有做算子融合，因此需要检查原始 Trace 的 correlation ID。

实际重新遍历 Graph ON Decode 原始 Trace：

| 指标 | 原始 Trace 实测 |
|---|---:|
| `step[DECODE bs=1]` annotation | 10 |
| `hipGraphLaunch` | 10 |
| 有 GPU Kernel 匹配的 Graph Launch | 9 |
| 每个已匹配 Graph Launch 的 Kernel 数 | 41,747 |
| 9 次匹配的图内 Kernel 合计 | 375,723 |
| 其他未归入这些 Graph Launch 的 GPU Kernel | 170 |
| 总记录 Kernel | 375,893 |

最后一条 Graph Launch（correlation 477102）未找到对应 GPU Kernel 事件。原因可能与采集停止边界或关联记录可见性有关，目前无法进一步确定；不能解释为最后一次没有执行模型。前 9 次匹配均为 41,747 个 Kernel，与 OFF 每 step 41,765 个 Kernel 的规模一致（后者包含图外工作，二者不是严格同一范围）。

因此，不能直接以 417,650 → 375,893 计算优化收益，也不能把全部 ON Kernel 时间除以 10 或简单乘以 10/9 当成精确完整 Trace。必须按记录覆盖与同类签名解释数据。

**Graph Launch 与 GPU correlation：**

```bash
python3 graph_ab_evidence.py --section coverage
```
![img_3.png](img_3.png)
截图保存 `images/15_graph_trace_coverage.png`。已从原始 `.trace.json.gz` 复算 [覆盖率证据](evidence/coverage.txt)，无需重新运行模型。

<!-- 实际截图上传后插入：![Graph replay correlation coverage](images/15_graph_trace_coverage.png) -->

### 6.3 GPU 实际热点：相同的小算子仍被执行

![GPU kernel mix comparison](images/10_graph_ab_kernel_mix.png)

**图 10. 由 Graph OFF/ON 完整 GPU Kernel CSV 计算的实测分类图。**

| Kernel 类别 | OFF 次数 | OFF 时间（ms） | OFF 占比 | ON 次数 | ON 时间（ms） | ON 占比 |
|---|---:|---:|---:|---:|---:|---:|
| Elementwise | 329,640 | 914.130 | 40.63% | 296,670 | 1448.646 | 61.08% |
| Reduction | 78,770 | 721.975 | 32.09% | 70,894 | 374.782 | 15.80% |
| GEMM 候选 | 5,970 | 590.967 | 26.26% | 5,373 | 527.534 | 22.24% |
| Other | 3,270 | 23.055 | 1.02% | 2,956 | 20.861 | 0.88% |
| 合计 | 417,650 | 2250.127 | 100% | 375,893 | 2371.822 | 100% |

Graph ON 的 Elementwise + Reduction 合计 **1823.428 ms、76.88%**，仍然是本份 Decode Trace 的主要 GPU 时间类别。由于 ON/OFF Trace 覆盖和测量扰动不同，不应依据 GPU 累计时间 2250.127 → 2371.822 ms 认定 Graph 使正常 GPU 执行退化。

为了进一步判断这些小算子是否仍来自原先的重复计算链，对比完全相同的 GPU Kernel 名称（以下显示缩写）：

| Kernel 签名 | OFF 次数 | ON 次数 | ON 对应每 9 次图内观测的计数 |
|---|---:|---:|---:|
| FP32 add（manual） | 76,800 | 69,120 | 7,680 / 次 |
| CompareEq | 38,400 | 34,560 | 3,840 / 次 |
| Log | 38,400 | 34,560 | 3,840 / 次 |
| Exp | 39,360 | 35,424 | 3,936 / 次 |
| Masked-fill | 38,400 | 34,560 | 3,840 / 次 |
| Abs | 38,400 | 34,560 | 3,840 / 次 |
| Max Reduction（256） | 19,200 | 17,280 | 1,920 / 次 |
| Sum Reduction（256） | 19,200 | 17,280 | 1,920 / 次 |
| Max Reduction（512） | 19,200 | 17,280 | 1,920 / 次 |
| Sum Reduction（512） | 19,200 | 17,280 | 1,920 / 次 |
| Bias GEMM | 960 | 864 | 96 / 次 |

这些签名的 ON 计数恰好为 OFF 的 9/10，与实际 9 次可匹配 Graph replay 一致；将它们按观测次数归一化，仍能看到原先的高频重复模式。与此同时，Prefill 两组均记录 42,227 个 Kernel，CPU LogSumExp 均为 7,680 条事件，逐元素与归约分别占 54.33%（OFF）和 54.81%（ON）。

**结论二：** Graph 确实压缩了主机侧执行框架开销，但没有消除原来的 mHC 小矩阵计算。由 Graph OFF 的明确 ATen 关联、相同源码、ON 的 GPU Kernel 签名及重复计数，可以判断 mHC Sinkhorn 仍是最值得优先研究的计算热点。ON 中 76.88% 是所有逐元素与归约类别的比例，不应全部归属于 Sinkhorn；Graph replay 下不能直接复用 OFF 的逐 ATen correlation 方法精确计算 Sinkhorn 独占时间。

**GPU 热点分类及相同 Kernel 签名：**

```bash
python3 graph_ab_evidence.py --section hotspots
```
![img_4.png](img_4.png)
建议将输出分两张截取：分类表保存为 `images/16_graph_hotspot_mix.png`，相同签名表保存为 `images/17_graph_kernel_signatures.png`。复算原文见 [GPU 热点证据](evidence/hotspots.txt)。

<!-- 实际截图上传后插入：![Graph ON remaining kernel hotspots](images/16_graph_hotspot_mix.png) -->
<!-- 实际截图上传后插入：![Matching kernel signatures](images/17_graph_kernel_signatures.png) -->

## 7. 第四阶段：从原始计算结构提出 mHC 优化方案

### 7.1 优先验证 Sinkhorn 多轮归一化融合

前面已证明：每次外层 LogSumExp 处理 2×2 小矩阵，却拆成 9 个 Kernel；96 个 Router 每次执行推断为 20 轮的行列归一化，每个 Decode step 有 34,560 个直接关联的 GPU Kernel。

因此可以研究将多轮 Sinkhorn 放入一个专用 GPU Kernel，在寄存器中保存四个混合矩阵元素，尽量减少中间张量物化及重复的 GPU Kernel 启动。保留 FP32 计算、稳定 LogSumExp、原始迭代次数及最终 Exp，不直接以减少迭代或降低精度获取速度。

设计目标可设为每个 Router 对应一次融合 Kernel，从 34,560 次已关联的 LogSumExp Kernel 工作量压缩到约 96 次融合调用（整个融合还可能覆盖相邻减法、最终 Exp）。这是由源码推导的候选执行粒度，不是已实现的 Kernel 数或性能收益。

建议优先用 Triton 进行独立算子可行性实验。先验证随机输入、极值、NaN/Inf 行为、非连续 stride、不同 batch 下的数值误差及 Graph capture/replay；再在隔离实验副本接入模型，比较固定输入输出及 logits/logprob，并与同条件 Graph ON V0 正常 Benchmark 对照。新版本应重新采集 Trace 验证原有小算子是否实际减少。

### 7.2 研究其余 mHC 计算，不提前认定所有融合都有效

![Router linear evidence](images/07_router_linear.png)

**图 7. 原始服务器截图：FP32 Router Linear 与带 Bias GEMM 的真实关联。**

除了 Sinkhorn，图 7 还显示 `aten::addmm` 的实际输入为 `[1,8192] × [8192,8]`（FP32），960 次共 261.874 ms，平均 272.79 μs。Graph ON 中同一 Bias GEMM 仍有 864 次记录、233.735 ms，归一到 9 次完整关联约为 96 次/step，说明窄输出 Router Linear 仍然存在。

再回到图 6，第 54～59 行包含：

```python
flat = hidden_states.float()
normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
logits = F.linear(normalized, self.weight, self.bias)
```

这提供了一个新的候选问题：通用 GEMM 是否适合 `M=1,N=8,K=8192` 的窄输出计算？归一化与 Linear 之间是否存在可以减少的中间读写？

同一 mHC 计算链还有两类 BF16 BMM：

| 操作 | Shape | OFF 次数 | OFF GPU 时间（ms） |
|---|---|---:|---:|
| Branch readout | `[1,1,2] × [1,2,4096]` | 960 | 5.755 |
| Residual mix | `[1,2,2] × [1,2,4096]` | 960 | 5.225 |

两类 BMM 仅占原始 GPU 累计时间约 0.49%。虽然计算形状固定，且与前后处理相邻，但现有数据并不足以证明单独替换它们一定值得优先开展。

下一阶段应以 Sinkhorn 为第一项计算优化，随后根据重新测量的绝对耗时，再判断窄矩阵专用实现、RMS 归一化、双流 BMM、Merge 以及 Router 前端相邻操作的融合机会。每次只引入可归因的改动，保留回退路径。mHC 优化作为同一计算链主题组织，但不在当前 V0 阶段预定各子方案的最终实现和收益。
### 7.3 从上述分析得出的六项 mHC 计算链优化点

从图 5 的实际 Shape、图 6 的原始源码、图 7 的 Router Linear 关联数据，以及第 6 节 Graph ON 后仍然存在的 GPU 热点可以得出以下六项候选优化。各项对应后续 mHC 融合版本的独立文档。这里给出的是优化依据、技术方案与验证目标，而不是后续版本的实测结果。

#### 优化点 1：V1 — Sinkhorn 多轮归一化 Triton 融合

**发现的问题：** 图 5 已确认 FP32 2×2 LogSumExp 共执行 38,400 次，每次关联 9 个 Kernel，占原始 GPU 累计时间 62.75%。图 6 显示行、列归一化在 Router 内循环执行，Graph ON 后对应的归约及逐元素签名仍然重复出现。

**解决办法：** 针对固定双流 2×2 混合矩阵实现专用 Triton Kernel。将多轮行列 LogSumExp、归一化减法及最终 Exp 放在一个计算单元中，尽量用寄存器保留四个 FP32 中间值；维持原有稳定归约、迭代次数及数值语义。动态 Sinkhorn 之外的分支保留原有行为。

**预期与验证：** 每 step 原有 34,560 个直接关联 LogSumExp Kernel，理想设计目标为 96 次融合 Kernel 调用；这一数量目标只描述拟替代的计算链，不是整个模型 Kernel 数，也不是 360 倍端到端加速承诺。先做独立数值、Eager/Graph 微基准，再进行模型级 A/B 和新 Trace。由于原始证据最充分、累计成本最大，将它作为第一个计算优化实验。

#### 优化点 2：V3 — mHC 双流 BMM 专用 Kernel

**发现的问题：** 图 5、图 7 显示 Branch BMM 为 `[1,1,2] × [1,2,4096]`，Residual BMM 为 `[1,2,2] × [1,2,4096]`；两者各 960 次。其公共特征不是大 K 矩阵乘法，而是 K=2 的双流加权组合。原始源码第 71 行、第 86 行调用通用 `torch.bmm`。

**解决办法：** 利用双流数目固定的特征，将矩阵乘法表达为对两个 residual stream 的逐元素加权组合，使用专用 Triton 实现，避免不必要的通用 BMM 路径。前置读出与后置 residual mix 分别验证，保持 BF16 输入、原有累加和舍入语义及输出布局。

**预期与验证：** 两类 BMM 的原始 GPU 累计耗时为 5.755 + 5.225 = 10.980 ms，仅占 0.49%，不是 V0 的首要瓶颈。先记录为候选，在主要 Sinkhorn 热点降低后通过新 Trace 重新判断其优先级；只有独立微基准和整模型 A/B 显示稳定收益才保留。

#### 优化点 3：V4 — FP32 Router Linear 窄矩阵专项优化

**发现的问题：** 图 7 中 `[1,8192] × [8192,8]` 的 FP32 `addmm` 累计 960 次、261.874 ms，平均 272.79 μs/次，占原始 GPU 累计时间 11.64%。Graph ON 中相同 Bias GEMM 仍记录 864 次、233.735 ms，按九次已匹配 replay 归一后仍为每步 96 次。

该计算的输出维度只有 8，K=8192，和典型大规模 BF16 GEMM 的工作负载明显不同。单个 Router Linear 已是原始 Top 1 GPU Kernel，因此值得独立调查实现选型，而不应只关注 BF16 主干投影。

**解决办法：** 针对窄输出 FP32 矩阵实现专用 Triton Linear，对每个输出执行输入与对应权重的乘加归约，并保留 Bias；比较分块、并行归约等候选。通用 BLAS 不一定适合这个形状，但仅凭 Shape 无法断言其硬件利用率，必须用实际性能验证。

**预期与验证：** 在 Sinkhorn 大幅减少后，这一热点的相对权重可能上升。先以原始 `addmm` 或当时已验证的 tuned 库为对照，检查 FP32 logits 数值、BS1/BS4 及较大 batch、Graph replay 和模型级收益。不将 V0 中全部 261.874 ms 当作可完全消除的时间。

#### 优化点 4：V5-B — Router RMS 归一化与 Linear 联合融合

**发现的问题：** 图 6 第 55～57 行明确显示 `hidden_states.float()`、`square()`、`mean()`、`rsqrt()`、逐元素乘法及 `F.linear()` 的相邻关系。对每次 Router 都构造 FP32 归一化中间表示，随后又读取该表示进行窄输出矩阵计算，存在减少中间张量物化与重复读写的机会。

**解决办法：** 在 V4 专用 Linear 基础上研究联合 Kernel，将 FP32 转换、RMS 统计、缩放和 Linear 放入同一计算路径；保持 `eps=1e-6`、原始 FP32 统计及 Bias 语义。这里的 RMSNorm 指 Router 输入内部的 RMS 归一化，不代表同时替换模型中所有 RMSNorm。具体是否能够安全重排计算、减少中间读写，需要通过数值检查决定。

**预期与验证：** V0 已给出源码依据和每 step 96 次 Router 调用，但尚未提供该归一化链的独占 GPU 时间。应在 V4 之后的 Trace 进一步量化相关操作，再做独立联合融合对照。V5-B 与 V5 的矩阵库二次寻优实验属于不同优化变量，不混为一项收益。

#### 优化点 5：V6 — mHC Merge 后置残差合并融合

**发现的问题：** 图 5 显示 `merge` 共执行 960 次；图 6 的后置计算包含 `mix.to(residual.dtype)`、BMM、post gate 加权分支更新及残差加法。Residual BMM 单独记录 5.225 ms，但完整 Merge 还包含相邻转换、乘法和加法，不能仅以 BMM 时间代替整个后置路径的成本。

**解决办法：** 对每个双流输出，在一个专用 Kernel 内完成 residual 混合、分支更新和加法。将早期 V3 的后置 BMM 与其相邻操作作为整体处理，减少中间 `mixed`、`update` 的物化与多次提交，保留原有 BF16 转换、舍入次序及输出形状。

**预期与验证：** 单独 BMM 的当前占比较低，因此优先在完成主要热点优化后再评估整段 Merge 的实际成本。比较独立 BMM 加外部算子与联合 Merge 的数值和 Graph 性能，并检查模型完整残差输出是否满足正确性要求。不能重复累计 V3 与 V6 所覆盖的同一段 BMM 收益。

#### 优化点 6：V7 — mHC Front 前半段计算链联合融合

**发现的问题：** 图 6 第 58～73 行表明同一 FP32 logits 会派生 pre/post gate、2×2 mix，以及双流 branch readout。这些中间结果在前半段连续消费。即使 V1 已将 Sinkhorn 单独融合、V3 已将前置 BMM 改为专用实现，门控、混合矩阵及读出之间仍可能保留额外 Kernel 和中间张量。

**解决办法：** 研究从 Router logits 出发的联合 Triton Kernel，完成 Sigmoid pre/post gate、Sinkhorn 与 Pre BMM，输出后续 Attention/MLP 和 Merge 所需的 branch、mix、post，保留 `pre_scale` 及相关分支语义。根据计算量与寄存器压力比较单 Kernel 和分段 Kernel 方案，而不是预先认定融合范围越大越快。

**预期与验证：** V7 属于 V1/V3 基础上的更大计算链融合，可能覆盖它们的部分独立执行路径。需要用实际 Fastpath、Trace 和正确性回归确认哪些独立 Kernel 已被替换。特别注意 Graph ON、不同 batch、数值边界及非连续布局。最终以模型级净收益决定是否采用联合方案，不将 V1、V3、V7 的理论节省重复相加。

## 8. 第五阶段：预测瓶颈迁移，建立 GEMM 专项优化的入口

### 8.1 先记录 V0 的真实矩阵 Shape 和调用权重

![BF16 matrix shapes](images/08_bf16_mm_shapes.png)

**图 8. 原始服务器截图：BF16 `aten::mm` 的真实输入形状与 GPU Kernel 时间。**

| 逻辑 M | N | K | mm 次数 | Kernel 次数 | GPU 累计时间（ms） |
|---:|---:|---:|---:|---:|---:|
| 1 | 24576 | 4096 | 560 | 560 | 182.207 |
| 1 | 4096 | 12288 | 560 | 560 | 46.147 |
| 1 | 12288 | 4096 | 420 | 420 | 32.100 |
| 1 | 10240 | 4096 | 140 | 140 | 17.832 |
| 1 | 4096 | 4096 | 560 | 560 | 17.005 |
| 1 | 248320 | 4096 | 10 | 10 | 14.827 |
| 1 | 64 | 4096 | 420 | 840 | 7.994 |
| 合计 | | | 2670 | 3090 | 318.112 |

这里是 Graph OFF 的真实 ATen 逻辑 Shape，而不是底层 BLAS API 的物理参数。`N=64` 每次 mm 对应两个 Kernel，必须区分操作次数与 Kernel 次数。最高累计耗时的 BF16 Shape 为 `1×4096 @ 4096×24576`，占 BF16 mm 时间约 57.28%；最大 N 的矩阵虽单次更慢，但调用频率较低。因此后续不能只按最大矩阵尺寸或单次耗时选择调优对象，应结合真实调用频率与累计成本。

### 8.2 为什么预测小算子下降后，矩阵热点会变得突出？

以 Graph ON **实际记录的** GPU 累计时间为参考：

- 总时间 T = 2371.822 ms。
- 逐元素与归约时间 S = 1823.428 ms。
- GEMM 候选时间 G = 527.534 ms。
- 其他时间约 20.861 ms。

只做条件模拟：如果未来能够将 S 降低比例 r，且所有其他 Kernel 的绝对时间保持不变，那么剩余时间和 GEMM 相对占比为：

$$
T_{\mathrm{remaining}}=T-rS,\qquad
P_{\mathrm{GEMM}}=\frac{G}{T-rS}.
$$

![Conditional bottleneck migration](images/11_predicted_bottleneck_migration.png)

**图 11. 基于 Graph ON 实测分类的条件预测（非优化实测）。**

| 假设逐元素与归约累计时间降幅 | 剩余累计 Kernel 时间（ms） | GEMM 候选占比 |
|---:|---:|---:|
| 0%（当前记录） | 2371.822 | 22.24% |
| 50% | 1460.108 | 36.13% |
| 80% | 913.080 | 57.78% |
| 90% | 730.737 | 72.19% |

这个模型用于说明优化后的瓶颈可能发生迁移，不是预测全部小算子都能融合。逐元素与归约下降约 72.2% 时，若其他时间保持不变，GEMM 候选将超过剩余累计时间的 50%。Graph ON 的 Trace 存在覆盖差异，所以此模型只针对当前记录分布，不能把预测的累计 Kernel 时间换算成正常 TPOT。

也可以从 Graph OFF 的已归属数据做交叉思考：若理想化地将 1411.987 ms 的 LogSumExp 关联时间全部移除且其他耗时不变，则剩余 838.140 ms 中，BF16 mm 与 FP32 Router Linear 合计 579.986 ms，占 69.20%。但此情形忽略融合自身耗时，也假定 Router Linear 未改变，不能作为实际收益承诺。

**结论三（条件预测）：** 随着 mHC 小算子开销降低，原先被掩盖的矩阵计算很可能成为更重要的优化对象。是否真正迁移、迁移到哪些 GEMM、绝对时间是否下降，必须由融合后的实测 Trace 决定。

截图复算命令：

```bash
python3 graph_ab_evidence.py --section prediction
```

输出见 [条件预测证据](evidence/prediction.txt)。该图和表均为推导结果，不需要补拍虚构的服务器性能截图。

### 8.3 何时进入 rocBLAS 矩阵专项分析？

如果融合后的 GPU Trace 显示 GEMM 成为主要可优化热点，下一阶段才开展矩阵专项：

1. 确认仍然存在的 GEMM/BMM、真实 Shape、调用频率、累计耗时，以及与原始 V0 的区别。
2. 核对实际加载的矩阵库和版本，确认 `Cijk_` Kernel 与真实 rocBLAS 调用、实现选型的对应关系。不能仅凭 Kernel 名称认定所有矩阵都由同一库处理。
3. 采集真实 API 签名，包括 M/N/K、transA/B、leading dimensions、stride、batchCount、dtype、alpha/beta 等，按签名去重并进行耗时加权。
4. 若实际 rocBLAS 环境支持 solution 寻优，比较候选方案的正确性与稳定性能，记录 solution、配置文件、实际加载路径与哈希。必要时针对仍有明显热点的窄矩阵或小 batch 大矩阵研究专用实现。
5. 在相同模型代码、Graph 设置、输入与并发下比较默认与候选实现的正常性能，并再次 Profiling，确认绝对热点时间降低，而非仅占比变化。

该阶段尚未执行，不预填 rocBLAS 调优结果，也不提前规定一定需要某一专用 Kernel。其启动条件是融合后的真实热点证据。

## 9. 本阶段结论与下一阶段验收

```mermaid
flowchart TD
    A["V0 Graph OFF: 41765 kernels/step"] --> B["Host dispatch hypothesis"]
    A --> C["FP32 2x2 LogSumExp: 62.75% of GPU kernel time"]
    B --> D["Graph OFF/ON A/B: 595.95 to 169.21 ms"]
    D --> E["Graph ON trace: small operations still 76.88%"]
    C --> E
    E --> F["Next experiment: Sinkhorn fusion"]
    F --> G["Numerical checks, unprofiled A/B, re-profile"]
    G --> H{"Do matrix hotspots dominate?"}
    H -->|Yes| I["Real GEMM signatures and rocBLAS solution evaluation"]
    H -->|No| J["Investigate remaining measured bottlenecks"]
```

当前可确认的执行框架优化是 CUDA Graph，当前优先验证的计算优化是 mHC 小矩阵链融合，矩阵调优是依据条件预测提出的后续研究方向。

下一阶段需坚持以下验收原则：

| 阶段 | 控制变量与验收 |
|---|---|
| Sinkhorn 独立实验 | 数学语义、FP32 误差、异常值、不同 batch、Graph 兼容性；先独立对照 |
| 模型接入 | 同一 Graph ON 配置，固定输入与输出回归，正常 C1 128/64 TPOT 与 169.21 ms 基线比较 |
| 融合后 Profiling | 记录实际 Trace 覆盖、Kernel 数、绝对耗时、占比与剩余热点；确定是否扩展 mHC 链路 |
| GEMM 专项（条件启动） | 按融合后真实 API/Shape 调优，保留默认回退路径，验证实际加载和正常 A/B |
| 扩展性能及正确性 | 后续覆盖 C1/C8/C64、128/128 和 512/512，验证长序列及多模态；Graph BS4 之外的 fallback 单独记录 |

这条路线使每项优化有前一个实验的证据支撑，同时避免将 Graph、融合、矩阵调优的收益重复归因。当前报告在 Graph 对照与剩余热点分析处结束；后续实验逐项验证，不将尚未实施的方案写成结果。


## 附录A . 数据证据索引

本文依据两份原始归档 `profiles_20261204_2118.tar.gz` 和 `v0_graph_ab_results.tar.gz`。所有相对路径均以 `patches/v0_profling/` 为基准：

| 证据目录 | 本次实际相对路径 |
|---|---|
| Graph OFF Profiling | `profiles/graph_off_20261204_210916_124376482/` |
| Graph OFF 正常 Benchmark | `benchmarks/graph_off_20261204_222847_547686171/` |
| Graph ON 正常 Benchmark | `benchmarks/graph_on_20261204_223718_431539030/` |
| Graph ON Profiling | `profiles/graph_on_20261204_224051_793783128/` |

每个 Benchmark 目录含三轮 `round_*.jsonl`、`round_*.log`、`summary.txt`、`server_info.json`、`server_cmdline.txt`、`model_source.sha256`、服务日志和显存快照。Profiling 目录含 `trace_summary.txt`、`gpu_kernels.csv`、`cpu_operators.csv`、`runtime_calls.csv`、客户端日志及阶段原始 Trace。

- [OFF 原始 GPU CSV](profiles/graph_off_20261204_210916_124376482/gpu_kernels.csv)
- [OFF 正常 Benchmark 汇总](benchmarks/graph_off_20261204_222847_547686171/summary.txt)
- [ON 正常 Benchmark 汇总](benchmarks/graph_on_20261204_223718_431539030/summary.txt)
- [ON 原始 GPU CSV](profiles/graph_on_20261204_224051_793783128/gpu_kernels.csv)
- [ON 原始 Runtime CSV](profiles/graph_on_20261204_224051_793783128/runtime_calls.csv)
- [ON 原始 Decode Trace](profiles/graph_on_20261204_224051_793783128/1796395294.833571/1796395294.839892-TP-0-DECODE.trace.json.gz)

本报告包内的 `evidence/` 六份文本均由 `graph_ab_evidence.py` 直接读取归档文件生成；包含配置、性能、Runtime、Trace 覆盖、热点及条件预测，可独立核对正文引用的数据。原始大 Trace、Benchmark 目录及之前的启动脚本继续保留在服务器，不重复打包。


