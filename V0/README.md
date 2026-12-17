# V0 — SenseNova-Loop-9B 原生适配与推理基线

V0 是后续 V1～V8 的基础版本。本目录包含实际 V0 Python 源码快照、环境记录、启动脚本、功能验证及历史 Benchmark 客户端，不依赖 GitHub 仓库地址、目录名称或后续版本。

> 发布状态：源码与历史审计指纹已核对，脚本已做静态检查和无 GPU 的模拟启动检查；尚未在 BW1000 上重新执行完整推理。公开发布前需确认第三方源码及海光定制代码的授权，补齐对应 LICENSE/NOTICE。

## 1. 环境要求

- Linux / 海光 BW1000，DTK 26.04，Python 3.10.12（历史环境）。
- HCU 版 PyTorch 2.11.0、Triton 3.6.0、SGLang 0.5.18、sglang-kernel 及兼容底层库。
- 本地完整 SenseNova-Loop-9B 模型目录，包括权重、tokenizer、config 及模型原生 Python 文件。
- `bash`、`curl`、`sha256sum`、`realpath`，以及 Python 客户端依赖 `requests`、`aiohttp`。

精确历史包版本见 `environment/pip_freeze.txt`。该文件是环境记录，不是跨平台安装清单；不要直接 `pip install -r` 覆盖已安装的海光定制包。本项目不附带 DTK、模型权重、Python wheels 或编译库。

## 2. 目录

```text
V0/
  README.md
  config/                  # 参数模板、原始模型配置参考
  environment/             # 环境记录与检查脚本
  source/
    python/sglang/         # V0 实际 Python 源码
    SHA256SUMS.txt         # 保留源码完整性
    PROVENANCE.md          # 来源、排除项与发布限制
  scripts/                 # 恢复、启动、停止、验证入口
  validation/              # 原生 Torch 与服务 smoke test
  benchmark/               # 原始六组、scaling、原生 Torch 测试
  runtime/                 # 运行时自动生成，不提交
```

## 3. 配置与检查

在任意位置解压本目录，然后进入 V0（也可从任意目录使用脚本的绝对路径）：

```bash
export MODEL_PATH=/path/to/SenseNova-Loop-9B
# 可选：export DTK_ENV=/opt/dtk/env.sh
# 可选：export GPU_ID=0
# 可选：export PORT=30000
bash environment/check_env.sh
bash scripts/restore.sh
```

`restore.sh` 校验已展开的源码、模型配置和 HCU 运行环境；不修改系统安装，不下载任何文件。仅检查源码时可执行 `bash scripts/restore.sh --verify-only`，无需 GPU。也可复制 `config/env.example.sh` 为 `config/env.local.sh` 并编辑。模板中的默认值允许外部环境变量覆盖；自行修改时请保留这种写法。

可选参数：

| 环境变量 | 默认值 |
|---|---|
| MODEL_PATH | 必须指定本地模型目录 |
| SGLANG_PYTHON_PATH | 本目录 `source/python` |
| RUN_DIR | 本目录 `runtime` |
| GPU_ID | HIP_VISIBLE_DEVICES 或 0 |
| HOST / PORT | 127.0.0.1 / 30000 |
| GRAPH_MODE | off |
| CONTEXT_LENGTH | 2048 |
| MAX_RUNNING_REQUESTS | 64 |
| RANDOM_SEED | 20261127 |
| PYTHON_BIN | python3 |
| DTK_ENV | 可选；存在时自动加载 /opt/dtk/env.sh |

建议使用随包源码。外部 `SGLANG_PYTHON_PATH` 由用户自行确认版本；restore 的 SHA 校验针对随包源码，scaling 仍校验实际使用的 Benchmark 客户端。服务测试在本机运行；HOST 可配置监听地址，客户端默认访问 127.0.0.1。模型使用 `--trust-remote-code`，只使用可信本地模型。

## 4. Day 0 原生 Torch 验证（可选）

不要与 SGLang 服务同时占用同一张卡。

```bash
bash scripts/native_torch_test.sh
# 可选六组原生 Torch benchmark（C64 可能 OOM）
bash scripts/bench_native.sh --rounds 1
```

## 5. V0 Graph OFF：原始适配基线

```bash
export GRAPH_MODE=off
bash scripts/start_v0.sh
bash scripts/wait_ready.sh
bash scripts/smoke_test.sh
bash benchmark/bench_v0_scaling.sh 128 64 1 3
bash scripts/stop_v0.sh
```

默认 BF16 / TP1 / PP1 / Triton Attention + Linear Attention / NHD KV / Context 2048 / Max running requests 64。原始启动脚本未显式固定 seed，本发布版统一为 20261127，便于与 Graph ON 测试对照。

## 6. V0 Graph ON：V1～V7 的性能对比基线

```bash
export GRAPH_MODE=on
bash scripts/start_v0.sh
bash scripts/wait_ready.sh
bash scripts/smoke_test.sh
bash benchmark/bench_v0_scaling.sh 128 64 1 3
bash benchmark/bench_v0_scaling.sh 512 512 8 3
# 可选：运行 128/128 和 512/512，C1/2/4/8/16 各三轮
bash benchmark/run_v0_all.sh
bash scripts/stop_v0.sh
```

Graph ON 配置依据历史记录及源码参数定义重建：Decode full graph、BS 1/2/4、Prefill Graph OFF。没有取得历史 Graph ON launcher 的完整命令，因此这不是已核验逐参数相同的历史命令；以实际 `/server_info`、启动日志及后续 BW1000 验证为准。Graph OFF 和 ON 使用同一个 launcher。切换模式前停止原服务，且启动和测试终端使用相同环境变量。

历史参考：128/64 C1 Graph OFF TPOT 595.95 ms，Graph ON TPOT 169.214 ms。不是本发布包的新测量结果。

## 7. 测试说明

- `smoke_test.sh`：原恢复包的固定 Token 三次请求，检查有限 logprob 和输出一致性；与历史 `[271, 17]` 的匹配为额外诊断，不作为严格任务精度证明。
- `bench_v0_scaling.sh IN OUT C ROUNDS`：沿用原始 random-ids、固定长度、seed、warmup、逐轮校验及 clean median。128/64 C1 每轮 1 个测量请求；其他工况为 max(4, 2*C)。原测试客户端已在 V0 自带，不依赖 V8。原有 C≤16、轮数≤5 限制保留。
- `scripts/bench_6cases.sh`：早期独立 HTTP 六组测试（C1/8/64，128/128、512/512），与 scaling 不同口径；C64 可能排队、失败或 OOM，按实际结果报告。
- 所有日志、PID、测试结果默认位于 `runtime/`。可通过 `RUN_DIR` 隔离不同测试。
- `stop_v0.sh` 校验 PID、端口和源码路径后向 launcher 发送 TERM；如仍有残留 worker，请人工检查，不使用全局 pkill。

## 8. 源码与发布边界

源码来自实际恢复包，四个模型文件及历史 benchmark 客户端 SHA256 与审计记录一致。完整保留活跃 Python 源码，移除历史备份及三个可选 Rust 二进制扩展；不包含 V1～V8 增量优化、rocBLAS 调优库或权重。未重新验证完整模型精度、多模态及可选 Rust/gRPC 路径。

发布前阅读 `source/PROVENANCE.md`，确认海光定制源码和第三方代码可公开，并补齐原始许可证/NOTICE。不要把未经授权的二进制、内部凭据、私有模型或运行日志提交到 GitHub。后续版本应以本目录源码为基础，在独立工作目录应用增量，避免覆盖唯一的 V0 快照。
