# SenseNova-Loop-9B · HCU V1

在 V0 的 SGLang 基础上启用双流 Sinkhorn 融合。使用 Linux、Bash、V0 的海光运行环境和可信的本地模型。启动脚本启用了 trust-remote-code。
将 V1 与 V0 放在同一目录，或设置 V0_DIR 指向完整 V0。保留源码原始字节和 LF 换行。

在 V1 目录运行以下命令。恢复只需执行一次，后续启动前可运行 bash scripts/verify.sh。

```bash
export MODEL_PATH=/SenseNova-Loop-9B
bash environment/check_env.sh
bash scripts/restore.sh
bash scripts/start_v1.sh
bash scripts/wait_ready.sh
bash scripts/smoke_test.sh
# 可选压测
bash scripts/bench_6cases.sh
bash scripts/stop_v1.sh
```

启动参数沿用实验配置，使用设备 0、BF16、TP1、PP1、Triton、上下文 2048、最大并发 64、Graph 最大批量 4。
服务仅监听 127.0.0.1:30000。运行副本、服务日志和压测输出位于 runtime/。停止脚本只向通过身份检查的服务进程发送 TERM。
