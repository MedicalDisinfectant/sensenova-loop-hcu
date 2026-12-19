# SenseNova-Loop-9B · HCU V2 双流 BMM 专用化

V2 保留 V1 的 Sinkhorn 融合，用一个 Triton 内核处理 mHC 中的两次双流混合。发布包只携带三个模型文件，直接覆盖到 V0 的独立副本。无需先安装 V1。原有 V0、V1 目录保持不变。

| 调用点 | 权重形状 | 计算 |
|---|---|---|
| Pre BMM | [M, 1, 2] | 对两条残差流加权求和，输出一条分支 |
| Residual BMM | [M, 2, 2] | 复用两条输入流，输出两条混合残差 |

M 为本次参与计算的行数。两处共用连续的 BF16 输入 [M, 2, 4096]。每个 Triton 程序处理 512 个隐藏维元素，采用 4 个 warp，以 FP32 计算后写回 BF16。权重也必须是连续的 BF16 张量。关闭开关或形状、设备类型、布局、精度不满足条件时调用 torch.bmm。Post 对分支做逐元素缩放再加到混合残差上，本版保留原实现。

## 恢复和验证

在 Linux 海光环境使用 Bash。准备已配置好依赖的完整 V0、可信本地模型和足够存放一份 V0 Python 源码的空间。默认 V0 与 V2 同级，其他位置可设置 V0_DIR。启动参数包含 --trust-remote-code。六组压测客户端需要 aiohttp。

从 V2 目录执行。首次恢复会创建 runtime/python，重复恢复会拒绝覆盖。已有副本可直接运行 verify.sh。

```bash
export MODEL_PATH=/SenseNova-Loop-9B
bash environment/check_env.sh
bash scripts/restore.sh
bash scripts/verify.sh
bash scripts/verify_v2_bmm.sh
```

算子验证须在服务启动前运行，使用设备 0，保持 30000 端口空闲且未设置 ROCBLAS_TENSILE_LIBPATH。检查 runtime/verification/ 下的 results.json，确认 completed 和 passed 均为 true。20 个用例包括 16 个专用形状和 4 个回退场景。误差判据为 atol=rtol=0.015，另记录逐位相等、最大绝对误差及部分用例的 eager 和 graph 时间。

## 启动和压测

```bash
bash scripts/start_v2.sh
bash scripts/smoke_test.sh
grep -E 'SENSENOVA_V3_BMM_(FASTPATH|FALLBACK)' runtime/server.log
bash scripts/bench_6cases.sh
bash scripts/bench_v2.sh
bash scripts/stop_v2.sh
```

服务监听 127.0.0.1:30000，使用 BF16、TP1、PP1、Triton、上下文 2048、最大并发 64 和 Graph 最大批次 4。启动后保留同一终端的 MODEL_PATH。日志中的 V3 是历史调试变量名，最多记录 16 种不同的分派信息。FASTPATH 表示选中专用分支，数值正确性需另外验证。

- bench_6cases.sh 沿用 V1 的 HTTP 测试，组合并发 1、8、64 和输入输出等长的 128、512，结果在 runtime/bench_时间戳/。
- bench_v2.sh 沿用历史随机 ID 参数，单并发、输入 128、输出 64，运行三轮，结果在 runtime/bench_v2.*/。两套测试口径不同，请分别比较。
- 对照实验先停止服务并确认端口已释放，再用 `SENSENOVA_FUSED_BMM=0 bash scripts/start_v2.sh` 重启。Sinkhorn 保持开启。再次切回时将 0 改为 1。

来源与补丁用法见 source/PROVENANCE.md。硬件验收见 RELEASE_CHECKS.md。
