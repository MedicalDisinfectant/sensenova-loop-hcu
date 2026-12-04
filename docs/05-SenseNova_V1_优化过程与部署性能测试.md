# SenseNova-Loop-9B V1 优化过程与部署性能测试



回顾了最初的native版本，我用原生torch实现了模型的正确推理，在native的基础上我实现V0版本，用triton实现了torch算法并将其集成到sglang，正确的推理，并发现了性能的提升，下面接着做V1版本的优化
## 1. V1 的定义

V1 = 原生 SGLang NHD 适配基础 + Decode CUDA Graph BS4 + mHC 2×2 FP32 Sinkhorn Triton 融合。模型权重、Loop 执行计划、Attention/GDN 后端、KV Cache 布局及 BF16 主干不变。

原始实验源码目录：

```text
/root/private_data/sensenova-port/experiments/mhc_fused_v1/python/sglang/
```

实验清单明确写明原始源码保持不变，实验运行使用独立源码树。复现时通过 `PYTHONPATH` 指向 V1 目录，不修改系统安装包或已经跑通的 V0。

### 1.1 优化范围与继承关系

| 项目 | V1 配置 |
|---|---|
| 模型权重 | `/SenseNova-Loop-9B` |
| 模型实现 | SGLang 原生 SenseNova Loop |
| 模型主干 | BF16 |
| 并行 | TP1 / PP1 |
| KV Cache | 继承 NHD 适配 |
| Attention / Linear Attention | Triton |
| Decode CUDA Graph | 开启，最大 BS=4 |
| mHC Sinkhorn | 双流 2×2 FP32 Triton 融合 |
| mHC BMM、Router Linear、其他模型计算 | 保持原实现 |
| rocBLAS 专项调优、MTP | 本版本不引入 |

V1 的开发起点是已完成 NHD 正确性适配的 SGLang 源码。优化重点不是重新适配模型，而是降低 Decode 阶段的调度开销及 mHC 小算子的重复执行开销。两项性能优化分别为开启 CUDA Graph 和融合 Sinkhorn；模型权重不需要重新转换。

### 1.2 开发与归档过程

```text
已完成 NHD 适配的 SGLang
    ↓ 开启 Decode CUDA Graph（启动参数）
    ↓ 独立实现并验证 2×2 Sinkhorn Triton Kernel（POC）
    ↓ 接入 SenseNovaMHCRouter，保留原始实现的开关
    ↓ 整模型实验与性能测试
experiments/mhc_fused_v1/python/sglang/
    ↓ 完整源码归档并迁移
patches/V1/python/sglang/
```

`mhc_fused_v1.tar.gz` 是已集成的源码成果。复现时直接使用完整源码，不需要重新执行 POC、集成脚本或重复应用补丁。

## 2. 源码差异与修改文件

以 `python/sglang/` 内的普通文件为范围，按文件路径和完整内容比对（包含非 Python 文件）：NHD 基线 4287 个文件；V1 4289 个文件；修改 1 个，新增 2 个，删除 0 个。

| 相对 `python/sglang/` 的路径 | 状态 | 说明 |
|---|---|---|
| `srt/models/sensenova_loop.py` | 修改 | 融合函数导入、开关、分支 |
| `srt/models/sensenova_mhc_triton.py` | 新增 | 96 行原始 Triton 实现 |
| `srt/multimodal/processors/sensenova_loop.py` | 新增 | 28 行，后续图像 Processor 适配，不属于本轮 Sinkhorn 性能优化 |

其余包内普通文件内容一致。多模态 Processor 保留在完整归档中，本次只发送纯文本 input_ids，不测试图像。它复用 `QwenVLImageProcessor`，只在 Processor 实例内将几何分支 `model_type` 设置为 `qwen3_5`，不改变模型全局配置。

### 2.1 SHA256 证据

以下前三项均与 V1 压缩包 `experiment_manifest.txt` 完全一致：

| 项目 | SHA256 |
|---|---|
| 原始 Router 文件 | `0e35fed31cb77c80b0d291f43fe0a6cf4510b986ccd21276f49000cf549f7793` |
| V1 Router 文件 | `a35764d5af603bfdaab325796042e71e6b7e3127cca5d8851e99122ffa34ccb7` |
| V1 Sinkhorn Kernel 文件 | `66c432299db17706fb00763224ca7e36483d37062026e52ccb0c54b4197fe611` |
| 后续图像 Processor | `0d024767749ed55bce4e2e86690b62aaadb7d76e73ba8bafa572815e6b288ea4` |

`v1_sinkhorn_original.patch` 是本次从两个实际源码快照生成的最小性能补丁，不是历史安装脚本。此前的补丁制作记录显示，已在临时目录用 `patch -p1` 应用并逐字节验证输出的两个文件与历史 V1 完全一致。完整归档已经包含这些修改，直接恢复时无需再次打补丁。

## 3. 优化一：CUDA Graph

历史配置在 `results/bench_fused.jsonl` 与 `results/fused_128in_512out_c1.jsonl` 的 `server_info` 中均可核实：

- Decode graph backend: full
- Decode max_bs: 4
- Decode capture sizes: [1, 2, 4]
- Prefill graph backend: disabled
- Speculative algorithm: None

启用方式：删除 `--disable-cuda-graph`，增加 `--cuda-graph-max-bs 4`。源码也确认该参数是 `--cuda-graph-max-bs-decode` 的兼容别名。该优化本身无需修改 SGLang Python 源码。重复 Decode 利用图捕获/重放降低调度开销，不改变模型数学定义。超过捕获范围的运行 batch 不保证走 graph；C64 指客户端并发，不等于固定 GPU batch。

## 4. 优化二：mHC Sinkhorn

### 4.1 原始位置与计算

`sglang/srt/models/sensenova_loop.py` 中 `SenseNovaMHCRouter.forward()`：

- 从 hidden_states 得到两个残差流；每流 hidden_size=4096。
- 将拼接的 8192 维输入转为 FP32、做均方归一化；`F.linear` 输出 8 个 Router logits。
- 前 2 个 logits 用 sigmoid 产生 pre；中间 2 个用 `2*sigmoid` 产生 post；最后 4 个重排成 2×2 mix。
- `fixed_identity=false`、`iterations=20`、`streams=2`，执行 20 次先行后列的 logsumexp 归一化，最后 exp。
- 后续 pre BMM、模型分支、merge 中的 residual BMM 和更新仍是原代码。

原始代码：

```python
mix = logits[..., 2 * self.streams :].unflatten(
    -1, (self.streams, self.streams)
)
for _ in range(self.iterations):
    mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
    mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
mix = mix.exp()
```

模型配置为 32 个物理层，Loop 区间 `[4,28)` 重复两次，合计 56 个逻辑层。mHC 区间为 `[4,28)`，每个逻辑访问包含 Attention 和 FFN Router，因此每个 Decode step 的 mHC 路径有 24×2×2=96 次 Router 调用；原实现对应 96×20×2=3840 次 `torch.logsumexp` 调用（并非准确的 GPU kernel 数）。2×2 运算规模很小，反复算子调度及中间数据读写成为重要开销。

### 4.2 实际修改的模型源码

第一处：导入新函数。

```python
from sglang.srt.models.sensenova_mhc_triton import fused_sinkhorn_2stream
```

第二处：在 `__init__` 中读开关，只允许非 fixed_identity 的双流路径。

```python
self._use_fused_sinkhorn = (
    os.environ.get("SENSENOVA_FUSED_SINKHORN", "0") == "1"
    and not self.fixed_identity
)
if self._use_fused_sinkhorn and self.streams != 2:
    raise ValueError("Fused Sinkhorn only supports streams=2")
```

第三处：只替换 mix 的迭代部分，保留 PyTorch 路径作为关闭开关时的实现。

```python
if self._use_fused_sinkhorn:
    mix = fused_sinkhorn_2stream(mix, iterations=self.iterations)
else:
    for _ in range(self.iterations):
        mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
        mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
    mix = mix.exp()
```

没有融合 RMSNorm、Linear、pre/post sigmoid、BMM 或 merge。

### 4.3 原始 Triton 算子设计

`srt/models/sensenova_mhc_triton.py` 的完整实现保存在原始压缩包和本次提取的 patch 中。

1. `_lse2(x,y)` 使用 `m=max(x,y)`，计算 `m+log(exp(x-m)+exp(y-m))`，保留 log-space 的数值稳定设计。
2. `_sinkhorn_2x2` 中每个向量 lane 处理一张完整 2×2 矩阵，四个 FP32 元素存为 `a,z,c,d`，其中 z 是右上角元素。
3. 根据实际 `x.stride(0/1/2)` 加载，而非假设连续排列。Router 从 `[B,8]` logits 的尾部切出 `[B,2,2]`，常见 stride 为 `(8,2,1)`；连续矩阵才是 `(4,2,1)`。
4. 每轮先同时算两行 logsumexp 并相减，再对两列执行同样操作。迭代顺序与原始 PyTorch 算法一致，实际模型 20 轮；不使用闭式近似。
5. 最后 exp 后写入连续 `[B,2,2]` FP32 输出；避免迭代间反复发起 PyTorch 算子。
6. 包装函数要求三维、后两维 2×2、FP32、`cuda` 兼容 GPU（HCU/HIP）；空 batch 单独处理；迭代参数范围 1–64。BLOCK=64、num_warps=4，grid 为 `triton.cdiv(B,64)`，尾部通过 mask 保护。

每次融合 Sinkhorn 调用的迭代由一次 Triton kernel launch 完成，不代表整个模型只剩一个 kernel，也不保证与 PyTorch 逐位完全相同。

### 4.4 历史验证记录（只归档，不作为此次压测输入）

此前归档文档引用的历史 BW1000 独立 POC 终端记录（本次未重新执行 POC）：Torch 2.11.0、Triton 3.6.0；72 个数值/stride 用例通过；最大 FP32 绝对误差 1.3411045e-07；BF16 cast 有 38 个不完全相同元素，最大 BF16 绝对误差 8.4488656e-39；Graph capture/replay PASS。Eager 独立 fused kernel B1/B8/B64 耗时分别为 0.0727/0.0729/0.0735 ms。这些是当时记录，不是当前环境重跑结果。

本次压缩包中的历史整模型日志：

| 工况 | 完成请求 | TTFT(ms) | TPOT(ms) | Output tok/s |
|---|---:|---:|---:|---:|
| C1 128/128 | 2 | 221.37 | 70.29 | 13.98 |
| C1 128/512 | 2 | 220.05 | 70.06 | 14.21 |

原历史压测用 context_length=18432、mem_fraction_static=0.803（server_info 实际值）、每组两次请求、warmup=1、flush_cache，随机数据方式与当前独立 bench 不同。当前六组测试按用户要求重新运行，不读取上述数据，也不做跨版本性能对照。

## 5. V1版本部署（推荐：原包直接解压）

准备：

```bash
mkdir -p /root/private_data/sensenova-port/patches/V1
```

上传这三个文件到该目录：

- `mhc_fused_v1.tar.gz`：用户已有的原始完整源码归档。
- `start_v1.sh`：独立后台启动脚本。
- `bench_sensenova_v1_6cases.py`：独立性能测试脚本。

确认目标目录尚没有 `python/`（已有源码时先检查，不要覆盖）。解压时只取源码与实验清单，不导入历史结果：

```bash
cd /root/private_data/sensenova-port/patches/V1
test ! -e python && tar -xzf mhc_fused_v1.tar.gz \
  --strip-components=1 \
  mhc_fused_v1/python \
  mhc_fused_v1/experiment_manifest.txt
```

检查：

```bash
cd /root/private_data/sensenova-port/patches/V1
sha256sum -c <<'EOF'
a35764d5af603bfdaab325796042e71e6b7e3127cca5d8851e99122ffa34ccb7  python/sglang/srt/models/sensenova_loop.py
66c432299db17706fb00763224ca7e36483d37062026e52ccb0c54b4197fe611  python/sglang/srt/models/sensenova_mhc_triton.py
EOF
```

两项都显示 OK 即表明恢复了原始性能优化文件。不要再次应用补丁，不要修改其他版本。当前运行需已有兼容的 DTK、Torch、Triton 等环境和 `/SenseNova-Loop-9B` 权重。

## 6. V1 独立启动与部署

### 6.1 运行环境

当前目录的 SGLang Python 源码独立于其他版本。底层仍使用服务器已有的 DTK、PyTorch、Triton、sgl_kernel 等兼容运行环境，以及 `/SenseNova-Loop-9B` 模型权重。这不是包含所有系统依赖的独立容器，不需要再次安装另一份 SGLang 来覆盖现有环境。

在服务器上检查现有环境（仅供部署核对，不是每次压测的前置任务）：

```bash
hy-smi
python3 -c 'import torch, triton, aiohttp; print("torch", torch.__version__); print("triton", triton.__version__); print("aiohttp", aiohttp.__version__)'
ls -ld /SenseNova-Loop-9B
```

### 6.2 停止原有服务并释放资源

如果 V1 已正常运行，不需要执行本节，不需要重启即可进行第 7 节性能测试。

如果从其他服务切换至 V1，先查询正在运行的模型服务：

```bash
ps -ef | grep '[s]glang.launch_server'
hy-smi
```

### 6.3 正式启动脚本

在 V1 目录执行：

```bash
cd /root/private_data/sensenova-port/patches/V1
bash start_v1.sh && tail -f server.log
```

看到服务正常启动后，另开终端，或按 Ctrl+C 退出日志查看（不会停止 nohup 后台服务）。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:30000/health
curl --noproxy '*' -fsS http://127.0.0.1:30000/model_info
```

确认服务就绪后，直接进行第 7 节测试。启动脚本返回成功只代表后台进程通过初步存活检查，不代表模型已经加载完毕。

### 6.4 实际启动参数

以下为当前 `start_v1.sh` 使用的正式服务参数：

| 配置 | V1 |
|---|---|
| 模型路径 | `/SenseNova-Loop-9B` |
| model-impl | sglang |
| 精度 | bfloat16 |
| TP / PP | 1 / 1 |
| Attention / Linear Attention | triton / triton |
| KV Cache | NHD |
| Context Length | 2048 |
| Max Running Requests | 64 |
| Stream interval | 1 |
| CUDA Graph | ON，最大 BS=4 |
| Sinkhorn 融合 | ON |
| ROCBLAS_TENSILE_LIBPATH | unset |
| MTP | 不启用 |
| Host / Port | 127.0.0.1:30000 |

脚本内的核心环境及模型启动命令如下（用于说明实际配置；日常直接执行 `start_v1.sh`，无需重复执行）：

```bash
V1=/root/private_data/sensenova-port/patches/V1
cd "$V1/python"

export PYTHONPATH="$V1/python"
export HIP_VISIBLE_DEVICES=0
export SGLANG_KV_LAYOUT_HCU_FA=0
export SGLANG_USE_HND_KVCACHE=0
export SENSENOVA_FUSED_SINKHORN=1
unset ROCBLAS_TENSILE_LIBPATH

nohup python3 -u -m sglang.launch_server \\
    --model-path /SenseNova-Loop-9B \\
    --trust-remote-code \\
    --model-impl sglang \\
    --dtype bfloat16 \\
    --tp-size 1 \\
    --pp-size 1 \\
    --attention-backend triton \\
    --linear-attn-backend triton \\
    --context-length 2048 \\
    --max-running-requests 64 \\
    --stream-interval 1 \\
    --cuda-graph-max-bs 4 \\
    --host 127.0.0.1 \\
    --port 30000 \\
    > "$V1/server.log" 2>&1 < /dev/null &
echo $! > "$V1/server.pid"
```


### 6.5 确认运行源码及优化开关

```bash
cd /root/private_data/sensenova-port/patches/V1
PID=$(cat server.pid)
ps -fp "$PID"
readlink -f "/proc/$PID/cwd"

tr '\\0' '\\n' < "/proc/$PID/environ" | \\
  grep -E '^(PYTHONPATH|SENSENOVA_FUSED_SINKHORN|SGLANG_KV_LAYOUT_HCU_FA|SGLANG_USE_HND_KVCACHE)='
```

预期工作目录为 `patches/V1/python` 的绝对路径，`PYTHONPATH` 同样指向该目录，融合开关为 1，两个 KV 布局开关为 0。

```bash
grep -Ei 'cuda graph|capture.*bs|graph.*capture|sinkhorn|error|traceback' server.log | tail -40
```

历史日志已经核实 Decode Graph 实际 capture sizes 为 `[1, 2, 4]`。本次服务启动脚本设置最大 BS=4；但当前仅有压测截图，没有本次完整 server.log 或 profiler 记录，因此不将历史实际 capture 记录冒充为本次实机审计。上述进程环境检查也不是对所有已加载模块的逐项审计。

## 7. 独立六组性能测试

模型启动后直接测。不执行额外正确性回归、不读取 Torch 或其它版本请求、不做历史对比。

```bash
cd /root/private_data/sensenova-port/patches/V1
nohup python3 -u bench_sensenova_v1_6cases.py > bench.log 2>&1 < /dev/null &
echo $! > bench.pid
tail -f bench.log
```

| 客户端并发 | 输入 | 输出 |
|---:|---:|---:|
| 1 | 128 | 128 |
| 1 | 512 | 512 |
| 8 | 128 | 128 |
| 8 | 512 | 512 |
| 64 | 128 | 128 |
| 64 | 512 | 512 |



全部运行输出：

```text
patches/V1/
├── mhc_fused_v1.tar.gz
├── experiment_manifest.txt
├── v1_sinkhorn_original.patch
├── SenseNova_V1_优化过程与部署性能测试.md
├── python/sglang/
├── start_v1.sh
├── bench_sensenova_v1_6cases.py
├── startup.log
├── server.log
├── server.pid
├── bench.log
├── bench.pid
└── bench_时间戳/
    ├── config.json
    ├── request_metrics.jsonl
    ├── summary.csv
    ├── summary.json
    └── summary.txt
```

最终结果查看：

```bash
cd /root/private_data/sensenova-port/patches/V1
ls -td bench_*/ | head -1
cat "$(ls -td bench_*/ | head -1)summary.txt"
```

## 8. 2026-12-04 新服务器 V1 实测结果

### 8.1 六组正式性能测试

以下数据逐项摘录自本次 V1 HTTP benchmark 最终终端截图。它们是本次新服务器的实际结果，不是预测或历史数据。

| C | Input | Output | Status | TTFT (ms) | TPOT (ms) | Output (tok/s) | Dur (s) |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1 | 128 | 128 | PASS | 631.63 | 70.64 | 13.33 | 9.60 |
| 1 | 512 | 512 | PASS | 855.47 | 70.23 | 13.94 | 36.74 |
| 8 | 128 | 128 | PASS | 1276.64 | 163.55 | 46.44 | 22.05 |
| 8 | 512 | 512 | PASS | 3554.14 | 161.23 | 47.66 | 85.95 |
| 64 | 128 | 128 | PASS | 8016.10 | 162.74 | 222.65 | 36.79 |
| 64 | 512 | 512 | PASS | 20908.41 | 181.13 | 226.81 | 144.48 |

```text
SUMMARY_CSV: /root/private_data/sensenova-port/patches/V1/bench_20261204_171244_196529/summary.csv
V1 BENCH COMPLETE
```
![img_8.png](img_8.png)
实际 Python 源码中的完成标识为 `V1_BENCH_COMPLETE`；截图中的空格显示形式不改变六组 PASS 的含义。

### 8.2 本次结果说明

- 六组全部 PASS，按脚本的通过条件，146 个请求均成功完成，输出 Token 数满足预设长度。
- C1 的两组 TPOT 为 70.64 ms 和 70.23 ms，约 70 ms/token。
- C8 的最大实测输出吞吐为 47.66 tok/s。
- C64 的最大实测输出吞吐为 226.81 tok/s（512/512）。
- C64 的 TTFT 明显高于 C1，表示客户端高并发请求的首 Token 等待时间增加。尚不能仅凭汇总数据区分排队、Prefill、调度和其他开销的具体贡献。
- C64 是客户端并发，不等于实际设备端 Decode batch 恒为 64。最大 Graph BS4 也不等于整个服务只能同时处理 4 个请求。

### 8.3 查看和保存本次结果

```bash
cd /root/private_data/sensenova-port/patches/V1
DIR=bench_20261204_171244_196529

cat "$DIR/summary.txt"
cat "$DIR/summary.csv"
cat "$DIR/config.json"
```

后续如需查看最新一轮：

```bash
cd /root/private_data/sensenova-port/patches/V1
DIR=$(ls -dt bench_*/ | head -1)
cat "${DIR}summary.txt"
```


## 9. 停止 V1 服务与运行故障处理

### 9.1 停止服务

```bash
cd /root/private_data/sensenova-port/patches/V1

PID=$(cat server.pid)
ps -fp "$PID"
```

确认该进程确实属于当前 V1 服务后：

```bash
kill -TERM "$PID"
```

再次用 `ps -fp "$PID"`、`ps -ef | grep '[s]glang.launch_server'` 和 `hy-smi` 检查退出情况。如果没有 `server.pid`，则先查询进程，再按实际 PID 操作，不假定旧 PID 文件存在或有效。

### 9.2 常见问题

| 现象 | 处理方式 |
|---|---|
| Port 30000 is occupied | 查询现有服务；确认已正常退出。修正版脚本自动等待端口释放，不主动杀进程。 |
| 找不到 server.log | 说明启动可能在模型进程创建之前失败；先检查终端输出及 startup.log。 |
| Server PID is still running | 检查 PID 对应的命令及源码环境，不直接覆盖已运行服务。 |
| V1_SOURCE_MISSING_OR_NOT_FUSED | 检查 V1/python 下的完整源码与第 2 节哈希；不要直接改系统 SGLang。 |
| 服务暂未就绪 | 查看 server.log，确认 /health、/model_info 可访问后再压测。 |
| Bench FAIL 或输出 Token 不足 | 查看 bench.log 和本轮 request_metrics.jsonl；保留失败记录，不继续提交更大负载。 |

## 10. V1 归档结论

### 10.1 已完成

- V1 完整优化源码，重新比较 NHD 基线和 V1 的普通源码树文件：修改 1 个，新增 2 个，删除 0 个。
- 基线模型文件、V1 修改后的模型文件和 Triton Kernel 的 SHA256 与实验清单一致；多模态 Processor 属于另外的适配改动，不计为 V1 纯文本性能优化。
- 已核实历史 Graph 配置以及两组历史 C1 日志。
- 当前启动脚本通过 Bash 语法检查，bench 通过 Python AST 检查；用户已在新服务器完成实际启动及六组性能测试。
- V1 的单并发 Decode 达到约 70 ms/token，六组全部 PASS，最大实测吞吐 226.81 tok/s。

### 10.2 版本管理

将本文与 V1 源码归档、补丁、启动脚本、性能脚本及本次结果一同保存于：

```text
/root/private_data/sensenova-port/patches/V1/
```

本版本至此完成独立部署与性能归档。后续优化应另建独立版本目录，不覆盖 V1 源码、启动配置、日志或性能结果。
