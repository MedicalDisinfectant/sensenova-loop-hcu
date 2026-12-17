# SenseNova-Loop-9B DCU Optimization

从 Day 0 到深度调优：SenseNova-Loop-9B 在海光 BW1000 DCU 上的原生推理适配与软硬件协同优化。

## 项目简介

本项目基于海光 SGLang 0.5.18，在单卡 BF16 环境下完成 SenseNova-Loop-9B 的模型级适配，并通过 Profiling 驱动的算子专用化、算子融合、rocBLAS 寻优、MTP 投机解码及系统资源调优，逐步提升推理性能。

原模型的 Loop、mHC 和混合 Attention 架构属于原模型设计。本项目的贡献是推理实现适配及性能优化，而非提出这些模型架构。

### 主要成果

- 512 输入 / 512 输出、C32：最终实测输出吞吐 441.696 tok/s。
- 512/512、C8：V8 相比 V0 吞吐提升 16.82 倍。
- V7 与 V8 文本综合评测（200 题）：85.0% → 84.5%。
- 最终配置：MTP 3/1/4、Graph BS32、Mamba State Cache 100。

以上为历史实验结果，不是任意环境下的性能保证。

## 模型架构

模型包含 32 个物理层：前置 4 层、共享 24 层、后置 4 层。共享层依次执行两遍，共 56 次逻辑层执行。Loop 区域每次完整前向包含 96 次 Router 和 96 次 Merge。

mHC 双流隐藏维度为 2 × 4096。Router 将展平后的 8192 维特征经 FP32 RMS 和 Linear 转换为 8 个 logits：Pre[0:2]、Post[2:4]、Mix[4:8]。Pre 读取双流信息，Mix 经过 20 轮 Sinkhorn 归一化，Post 控制主干输出写回。

## 优化路线

| 版本 | 增量优化 | 历史 TPOT (ms/token) |
|---|---|---:|
| V0 | 原生适配、Graph ON | 169.214 |
| V1 | 2×2 Sinkhorn 寄存器复用与迭代融合 | 70.659 |
| V2 | K=2 双流 BMM 专用化 | 69.678 |
| V3 | FP32 Router Linear，8 输出独立计算 | 44.022 |
| V4 | RMS + Linear，7→1 Kernel | 41.868 |
| V5 | Merge，5→1 Kernel | 40.751 |
| V6 | Front，6→1 Kernel | 39.531 |
| V7 | BF16 GEMM 按矩阵尺寸寻优 | 27.822 |
| V8 初始 | MTP 投机解码 | 18.257 |

历史阶段性 Benchmark：128 input / 64 output，C1，Graph ON。不同阶段历史测试不应视为同一次受控实验。最终 V8 高并发结果另行报告。

V0 Graph OFF/ON 的 TPOT 为 595.95 / 169.21 ms；Graph ON 的匹配 replay 中记录 41,747 个 GPU Kernel，逐元素与归约占累计 Kernel 时间 76.88%。累计 Kernel 时间不是端到端延迟。

## 仓库组织（规划）

```text
docs/                 # 已有适配与调优文档
patches/V0/           # 相对原始海光 SGLang 的增量
patches/V1/ ... V6/   # 相对上一版本的增量
patches/V8/           # MTP 适配增量
configs/              # 各版本运行配置
scripts/              # 启动与测试脚本
results/              # 性能、Profiling、精度记录
```

V7 不发布矩阵乘法 Kernel 源码；如有公开授权，可提供调优配置及使用说明。V8 历史结果依赖 V7 调优环境；跳过 V7 时不能直接宣称复现历史性能。

## 环境准备

历史环境：海光 BW1000、海光 SGLang 0.5.18、BF16、TP1/PP1、NHD KV Cache、Triton Attention / Linear Attention。

发布前需补齐原始 SGLang 仓库地址与 commit、DTK/PyTorch/Triton/rocBLAS 版本、模型权重来源及精确启动参数。请使用项目已有适配文档建立环境，不要默认用上游同名版本替换海光分支。

```bash
export SGLANG_REPO=/path/to/hygon-sglang
export MODEL_PATH=/path/to/SenseNova-Loop-9B
export PORT=30000
cd "$SGLANG_REPO"
python -m sglang.launch_server --help
python -m sglang.bench_serving --help
```

## 逐版本部署

以下命令为发布模板，尚未在目标 DCU 环境执行验证。补丁文件需从真实源码导出后才能使用。

设定 `PROJECT_ROOT` 为本仓库路径。从原始基线创建独立工作分支，按顺序应用增量；每次应用前检查：

```bash
git apply --check "$PROJECT_ROOT/patches/V0/changes.patch"
git apply --index "$PROJECT_ROOT/patches/V0/changes.patch"
git commit -m "V0: native model adaptation"
```

V1 至 V6 依次执行同样的检查、应用和提交操作，替换版本号。不要在已经包含该增量的工作树重复应用补丁。V7 按已有调优文档配置 rocBLAS；V8 在相应基线上应用 MTP 增量。

| 版本 | 启动配置与测试重点 |
|---|---|
| V0 | Graph OFF/ON 对照；Graph ON 捕获 BS 1/2/4 |
| V1 | 继承 V0 Graph ON；检查 Sinkhorn 输出与 Kernel 数 |
| V2 | 继承 V1；检查 Pre BMM 和 Residual Mix |
| V3 | 继承 V2；检查 T=1 与大 T 的 Linear |
| V4 | 继承 V3；检查 RMS + Linear 联合计算 |
| V5 | 继承 V4；检查 BF16 Merge 舍入 |
| V6 | 继承 V5；检查 Branch/Mix/Post，含大 T 性能退化 |
| V7 | 继承 V6；加载经授权的调优配置，验证 GEMM |
| V8 | 继承 V7；启用 MTP，比较预测步数、Graph 和状态容量 |

### V0–V7 服务启动模板

```bash
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --dtype bfloat16 \
  --tp-size 1 --pp-size 1 \
  --host 127.0.0.1 --port "$PORT" \
  --attention-backend triton \
  --cuda-graph-max-bs 4
```

Graph OFF 对照：移除 Graph 最大 BS 参数并添加 `--disable-cuda-graph`。

注意：以上是常见 SGLang 参数模板，不是已核实的历史命令。海光分支的 Linear Attention、NHD、Graph capture list、模型加载及显存参数须以已有 V0 文档和本地 `--help` 为准。

### V8 服务启动模板

在 V7 已验证命令基础上，将 Graph 最大 BS 改为 32，并增加：

```bash
--speculative-num-steps 3 \
--speculative-eagle-topk 1 \
--speculative-num-draft-tokens 4
```

另外配置对应分支支持的投机算法、Draft 模型来源和 Mamba State Cache 容量 100。具体 flag 名称及 Draft 路径需从真实 V8 启动脚本确认，不在此猜测。初轮对照包括 1/1/2、2/1/3、3/1/4、4/1/5；Graph BS4/16/32 与状态容量 68/100 分别测试。

## 测试方法

### 服务连通性

```bash
curl -fsS "http://127.0.0.1:$PORT/health"
```

### 性能测试模板

```bash
python -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port "$PORT" \
  --dataset-name random \
  --random-input-len 128 \
  --random-output-len 64 \
  --random-range-ratio 1 \
  --num-prompts 32 \
  --max-concurrency 1 \
  --request-rate inf
```

上述请求数量为建议值，并非历史实验的已核实参数。运行前核对当前分支 CLI；固定输入、输出长度、随机种子、采样配置和 warmup 方法，记录实际生成长度。每个工况至少三轮，报告中位数。

- 阶段性测试：128/64、C1。
- 最终服务测试：128/128、512/512；C1/2/4/8/16/24/32。
- 记录输出吞吐、TTFT、TPOT、P95 TPOT、失败请求、显存和实际 Graph 命中情况。
- Profiling 与正常 Benchmark 分开执行，记录 Kernel 次数、累计时间及硬件计数器。
- 数值回归：独立算子容差、固定输入 Token 回归、任务级精度、并发状态隔离。浮点计算顺序变化可能导致输出 Token 不完全一致。

## 发布与复现状态

本 README 根据大会 PPT 整理。当前源码补丁、原始环境 commit、完整启动参数及原始测试记录仍需从实际工程补齐。不能将本文的模板视为已验证的一键部署脚本。

发布前检查第三方代码授权、海光分支及调优配置的公开权限；不提交模型权重、私有路径、访问凭据或未经授权的二进制文件。许可证待项目维护者依据原始代码许可确定。
