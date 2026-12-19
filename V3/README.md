# SenseNova-Loop-9B · HCU V3 Router Linear 专用化

V3 在 mHC Router 中把一次 `F.linear(normalized, self.weight, self.bias)` 换成 `router_linear_8`。输入的最后一维为 8192，权重为 [8, 8192]，偏置为 [8]。输出的 8 个值分别用于两条流的 Pre、Post 和 2×2 残差混合。RMS 归一化仍在调用前执行，Sinkhorn 和双流 BMM 沿用 V2。

将所有前导维展平为 M 行后，Triton 为每个输入行和输出通道分配一个程序，沿 K 维分块累加、归约、加偏置。FP32 输入在 M≤4 时使用 BLOCK_K=2048，其他行数用 1024。BF16 使用 2048。每个程序使用 4 个 warp，以 FP32 累加。模型在归一化前转成 FP32，服务的 BF16 配置不代表这一步使用 BF16。

快速路径要求开关开启，输入至少二维，三张量均连续、位于 GPU、类型一致且为 FP32 或 BF16，并满足上述形状。若需要求导、偏置缺失或其他条件不符，则回退到 F.linear。代码和调试变量中的 V4 是历史命名，保留原始字节便于核验。

## 直接运行 V3

使用 Linux、Bash、Python 3.9 以上且符合 V0 依赖的海光环境，准备完整的 V0 与可信本地模型。默认 V0 与 V3 同级，可设置绝对路径 V0_DIR。启动使用 trust-remote-code。单独运行 V3 无需 V1、V2。以下命令均从 V3 目录执行。

```bash
export MODEL_PATH=/SenseNova-Loop-9B
bash environment/check_env.sh
bash scripts/restore.sh
bash scripts/verify.sh
bash scripts/verify_v3_router.sh
```

首次恢复会在 runtime/python 建立 V0 源码副本并覆盖四个模型文件，拒绝覆盖已有副本。后续从 verify.sh 开始。算子验证使用设备 0，先停止占用 30000 端口的服务。查看 runtime/latest_verify_dir.txt 指向目录中的 results.json，检查 completed、passed 以及 28 项记录。断言必须启用。

```bash
bash scripts/start_v3.sh
bash scripts/smoke_test.sh
bash scripts/bench_6cases.sh
bash scripts/bench_v3.sh
bash scripts/stop_v3.sh
```

逐步执行并检查返回值。服务日志位于 runtime/v3/ 时间戳子目录，最新目录见 runtime/v3/latest_dir.txt。默认监听 127.0.0.1:30000，使用 BF16、TP1、PP1、Triton、上下文 2048、最大并发 64、Graph 最大批次 4 和随机种子 20261127。停止脚本向核验过的服务进程组发送 TERM，重启前确认端口和设备已释放。

- 六组测试依赖 aiohttp。并发 1、8、64 与输入输出等长 128、512 交叉组合，结果写入 runtime/bench_时间戳/。
- bench_v3.sh 使用历史三轮单并发测试，输入 128、输出 64，先核对服务配置和已加载 rocBLAS 文件。需要 /proc 读取权限、curl 和相应的 SGLang 接口。结果写入 runtime/evidence/benchmarks/。两套测试请分别比较。
- 诊断时在启动前使用 `SENSENOVA_AB_DEBUG=1 bash scripts/start_v3.sh`，发起请求后查看日志中的 SENSENOVA_V4_ROUTER_FASTPATH 或 FALLBACK。正式采集会拒绝调试模式，请停止后按默认配置重启。

## 可选的 V2 与 V3 对照

另行恢复同级 V2 的 runtime/python，可用 V2_DIR 指定 V2 发布目录的绝对路径。始终在 V3 目录执行。两版服务不能同时运行。先完成一版、停止并确认设备与端口空闲，再把下方 v=v2 改成 v=v3 重跑。保持 MODEL_PATH 一致。

```bash
v=v2
bash scripts/start_ab.sh "$v"
bash scripts/run_v3_profling.sh bench "$v"
bash scripts/run_v3_profling.sh regress "$v"
bash scripts/run_v3_profling.sh profile "$v"
bash scripts/stop_ab.sh "$v"
```

两个版本均开启 Sinkhorn 和 BMM，V3 使用新增 Router。正式对照统一使用 V3 恢复树中的 SGLang 客户端。regress 依赖 transformers，使用三组固定输入各重复三次。profile 需要目标环境支持 CPU/GPU 分阶段采集，请预留磁盘空间。脚本名保留历史拼写 profling。

```bash
python3 benchmark/analyze_v3_evidence.py --section benchmark
python3 benchmark/analyze_v3_evidence.py --section regress
python3 benchmark/analyze_v3_evidence.py --section trace
python3 benchmark/analyze_v3_evidence.py --section config
```

benchmark、regress、trace 各自要求两版对应采集完成。config 需要全部六组目录。分析前核对 runtime/evidence/ 下最新目录的 status.txt。历史内核次数和名称依赖具体版本。文本一致不能代替 token 回归，采集失败时保留原始日志排查。

源码与校验范围见 source/PROVENANCE.md，实机验收见 RELEASE_CHECKS.md。
