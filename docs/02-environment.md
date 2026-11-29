# 02 — 海光 BW1000 / HCU 实验环境

[返回中文首页](../README_CN.md)

> 本文记录实际适配过程中出现过的软件版本和配置。它不是通用安装指南，也不代表厂商截至今天的最新版本。

## 1. 已记录的软件环境

| 项目 | 历史实验记录 |
| --- | --- |
| 加速器 | 海光 BW1000 |
| 设备软件 | DTK 26.04 / HCU |
| SGLang | `0.5.18+dtk2604` |
| PyTorch | `2.11.0+das.opt1.dtk2604` |
| sglang-kernel | `0.4.6.post1+dtk2604` |
| Triton | `3.6.0+dtk2604` |
| Transformers | `5.12.1` |
| 基础模型 | SenseNova-Loop-9B |
| 首要实验目标 | BF16、TP=1、纯文本 |

后续重新建立的实验环境也曾使用海光定制的 SGLang 0.5.18 系列，但不同环境的代码补丁和配置状态不同，**不能仅凭版本号认定结果可复现**。

## 2. 只读环境检查

可在自己的环境中运行以下检查（不会安装或覆盖依赖）：

```bash
python - <<'PY'
from importlib import metadata
import torch

for pkg in ("sglang", "torch", "sglang-kernel", "triton", "transformers"):
    try:
        print(f"{pkg}: {metadata.version(pkg)}")
    except metadata.PackageNotFoundError:
        print(f"{pkg}: not installed")

print("torch.cuda.is_available():", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device[0]:", torch.cuda.get_device_name(0))
PY
```

HCU 的 Python 运行时可能复用部分 `torch.cuda` 入口；应结合厂商工具及插件日志确认实际设备和后端，不要仅凭名称判断 GPU 类型。

## 3. 历史诊断配置

实验过程中使用过以下控制变量：

```text
dtype                 = bfloat16
tensor parallel       = 1
attention backend     = triton（部分实验）
linear-attn backend   = triton
CUDA Graph            = disabled（用于定位）
max running requests  = 1
context length        = 1024 或 4096（随实验阶段变化）
```

还用过 `HIP_VISIBLE_DEVICES=0`、`SGLANG_USE_CAUSAL_CONV1D=1` 等环境设置。以上仅表示**当时采用的实验条件**，并不是已经验证可用的公开启动方案。

需要记录的已知约束：

- 某些早期路径中，GDN 缓存要求 `page-size=1`；
- 同期使用的 FA3 路径对 KV block size 有不同限制，因此产生过页大小冲突；
- 切换 Triton 后能在某些实验中生成 Token，但**并未解决数值错误**；
- 使用 `--trust-remote-code` 时，应事先审查并信任 checkpoint 包含的自定义代码。

## 4. 下一次发布 Benchmark 应固定的信息

| 类别 | 最低记录要求 |
| --- | --- |
| 代码 | HCU SGLang commit、移植补丁 commit、测试脚本 commit |
| 硬件 | 加速器型号、卡数、设备驱动及固件版本 |
| 软件 | DTK、PyTorch、Triton、Transformers、相关 Kernel 版本 |
| 模型 | checkpoint 版本及 hash、Loop 次数、精度 |
| 运行 | TP/PP、Attention Backend、Cache 配置、Graph 设置 |
| 负载 | Prompt 长度、生成长度、并发、Batch Size、采样参数 |
| 验收 | 数值比较、失败率、TTFT、TPOT、吞吐、峰值显存 |

**重要：** 当前文件没有可供他人直接复现的审核后代码补丁，因此暂不提供“一键运行成功”的承诺。
