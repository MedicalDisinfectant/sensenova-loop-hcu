# 03 · SGLang Native Porting / 原生模型适配

> **English summary:** The first Hygon SGLang installation did not register the SenseNova architecture. Integrating the upstream SenseNova PR requires version-aware configuration, Decoder/mHC adaptation, shared physical parameters, independent logical cache identities, and HCU-specific operator validation. An earlier experimental branch reached weight loading and token generation; the newer rebuilt branch is still blocked at native configuration handoff.

[项目首页](../README_CN.md) · [模型架构](01-model-architecture.md) · [环境](02-environment.md) · [正确性](04-correctness.md) · [已知问题](05-known-issues.md)

## 1. 项目边界与目标

本工程选择 **SGLang Native Model Implementation**，而非以 Transformers `AutoModelForCausalLM` 实际执行模型 Forward。目标是在 Hygon BW1000 的 HCU 环境中，保留 SenseNova-Loop-9B 的真实执行语义：

1. 模型架构被 SGLang 正确识别；
2. 32 套物理层参数映射到 56 次逻辑执行；
3. mHC 双流残差与原模型一致；
4. 相同物理层的不同 Loop visit 使用独立 KV/GDN 状态；
5. 在对应 HCU Kernel 上完成 BF16 Prefill/Decode；
6. 经过数值回归测试后，再建立性能基线。

其中前四项是 **模型语义**，第五项是 **硬件可执行性**，第六项是 **正确性和性能证明**。它们不能互相替代。

## 2. 最初的原生模型注册缺口

首次在海光定制 SGLang 环境中直接启动，日志报错：

```text
ValueError:
SenseNovaLoopForConditionalGeneration
has no SGlang implementation and the Transformers
implementation is not compatible with SGLang.
```

在原始安装包中做的只读检查显示：

| 文件/入口 | 当时安装包 |
|---|---|
| `sglang/srt/models/sensenova_loop.py` | `MISSING` |
| `sglang/srt/configs/sensenova_loop.py` | `MISSING` |
| `sglang/srt/models/qwen3_5.py` | `EXISTS` |
| `sglang/srt/configs/qwen3_5.py` | `EXISTS` |
| SenseNova Config 注册 | 未发现 |

这说明首次失败发生在 **模型架构识别** 阶段，不是加载权重以后才发生的显存/Attention 错误。

模型配置中的架构名为：

```json
{
  "model_type": "sensenova_loop",
  "architectures": ["SenseNovaLoopForConditionalGeneration"]
}
```

需要确保 SGLang 的 Config 解析、模型注册与实际 Native 入口匹配。**只伪造一个架构别名或修改 `config.json` 名称不能保证模型可正确计算。**

## 3. 上游 PR 与 HCU 旧版接口差异

上游模型移植参考：[SGLang PR #47281](https://github.com/sgl-project/sglang/pull/47281)。

早期 HCU 0.5.18 定制环境与 PR 的关键差异：

| 部分 | 上游 PR 依赖/行为 | 原始 HCU 0.5.18 观测 |
|---|---|---|
| `sensenova_loop.py` | 原生模型执行入口 | 缺失 |
| `configs/sensenova_loop.py` | Loop 配置与执行计划 | 缺失 |
| `layer_boundary` | 新式 Attention/FFN Stage 边界 | 缺失 |
| `MHCState` / `append_stages` | 残差阶段管理 | 缺失 |
| `make_pp_layers` | 新式层构造 | 缺失 |
| Decoder `build_stages` | 支持阶段化构建 | 原装接口不支持 |
| `hc_expand` | mHC 扩展计算 | 当时检查未发现 |
| Qwen3.5 Attention/GDN | 可复用基础 | 已有相关实现，接口不同 |

在当时的原始 HCU `qwen3_5.py` 中，Decoder `forward` 仍通过 `(hidden_states, residual)` 路径传递状态；PR 所采用的 `attn_boundary` / `ffn_boundary` 则将 mHC 操作嵌入计算阶段边界。

因此有两种研究路径：

- **历史回移植方案：** 在原始 HCU 0.5.18 的独立副本上实现兼容包装。优点是不替换现有厂商 wheel；缺点是旧式 Decoder/mHC 语义对齐工作较多。
- **后续重建方案：** 在隔离工作树中组合更接近上游的执行 API 与 HCU 特定实现。优点是减少语义重写；风险是 Python 源码、`lightop`、Kernel wheel 和 GPU 架构条件分支不完全匹配。

两条路径都曾实际开展，**不能把历史分支的运行通过情况视为重建分支的验收结果**。

## 4. Config：不能只解决 `mhc` 属性错误

这一部分是最新上传日志仍在处理的直接阻塞。

### 4.1 `loop_settings` 的真实字段

原始模型配置记录为：

```json
{
  "loop_settings": {
    "start": 4,
    "end": 28,
    "counts": [2],
    "eval_count": 2
  }
}
```

记录中 **没有** `loop_settings.use_gate`。早期实验补丁曾使用不正确的默认值：

```python
loop_settings.get("use_gate", True)
```

因此误判为不受支持的 Gated Loop，抛出：

```text
ValueError: Gated loops are not implemented
```

在这版配置中不能把“未提供字段”自动解释为“启用门控”。注意 `text_config.attn_output_gate` 是另一项 Attention 行为，不能与 Loop gate 混淆。

### 4.2 最新分支的 `Qwen3_5TextConfig` 问题

后续重建分支先遇到纯文本实验误入多模态 Processor 的错误：

```text
No processor registered for architecture:
['SenseNovaLoopForConditionalGeneration']
```

记录显示纯文本初始化旁路修正后，日志出现：

```text
Multimodal is disabled for sensenova_loop.
Registered linear attn model:
  config=SenseNovaLoopTextConfig
  backend=GDNAttnBackend

Load weight begin. avail mem=63.52 GB
```

但在真正构造模型时，又出现：

```text
AttributeError:
'Qwen3_5TextConfig' object has no attribute 'mhc'
```

这说明配置传递到 `sensenova_loop.py` 时仍不是预期的原生文本配置类。

**正确修复范围应包括整个 Config 解析链路**：

```text
checkpoint config.json
      │
      ▼
SenseNovaLoopConfig
      │
      └── SenseNovaLoopTextConfig
              ├── physical_num_hidden_layers = 32
              ├── execution_plan length = 56
              ├── num_hidden_layers = 56
              └── mhc.streams = 2
      │
      ▼
SGLang ModelConfig / HF text config
      │
      ▼
SenseNova native model construction
```

不能只通过 `config.mhc = ...` 消除异常，而忽略 56 层配置、缓存层身份或两轮 Loop 执行计划。

**记录中已有用于验证这一链路的修补方案，但最新导出的记录没有显示该修补方案最终成功启动。因此此项仍标记为待验证。**

## 5. 原生适配所涉及的主要文件

这些是工作范围与潜在补丁入口，并不是本次“文档首发版”已包含的源码文件：

| 模块 | 责任 |
|---|---|
| `srt/configs/sensenova_loop.py` | 解析 Loop、建立 execution plan、构造 mHC 文本配置 |
| `srt/models/sensenova_loop.py` | 原生 Layer 执行、共享权重、逻辑层映射、权重加载 |
| `srt/models/registry.py` 与模型配置入口 | SGLang 架构识别/注册 |
| `srt/configs/model_config.py` | 配置转换、纯文本与多模态路径判断 |
| `srt/models/qwen3_5.py` 及相关 Decoder | Attention/GDN/MLP 实际执行接口 |
| `kernels/ops/layernorm/mhc.py` | mHC HCU/Triton/fallback 选择 |
| GDN/causal-conv 缓存及 backend | Prefill/Decode 的状态读写、索引、页布局 |

源代码路径与接口名字以实际固定 commit 为准；如果同一逻辑在新版代码被重构到新文件，不应盲目套用旧版补丁。

## 6. 共享权重与缓存的设计约束

### 6.1 参数：按物理层映射

例如 `physical_id=4` 分别被 `execution_id=4` 和 `28` 使用。两次执行应引用相同物理权重，而不是复制两份独立可训练参数。

历史权重审计报告：

```text
checkpoint-matched=427
unique-params=427
missing-unique=0
mhc-loaded=96/96
mhc-dtypes={'torch.float32': 96}
```

它能说明当次审计没有发现 **唯一参数对象缺少加载记录**，但不能排除 QKV、MLP Gate/Up 等融合权重中某个切片映射错误。日志中也开展过更细粒度的切片审计；正式发布时应保留可运行的切片校验脚本与校验输出。

### 6.2 状态：按逻辑执行访问区分

KV Cache 与 GDN 的卷积/递归状态属于运行时状态。某个物理层被循环多次访问时，不同 visit 必须按模型语义使用独立状态身份。

```text
physical weights:      W[4]  ───┬──► logical visit 4
                                └──► logical visit 28

runtime state:         S[4]  ───────► logical visit 4
                       S[28] ───────► logical visit 28
```

历史实验中观测到 42 个 GDN 逻辑访问，同时发生过非法 GDN cache index。这提示 **缓存分配数量、缓存读写身份与 Kernel 实际寻址** 要分别验证；即便分配数量正确，仍可能存在偶发越界或异步内存问题。

## 7. 算子和 HCU 差异

适配中实际遇到以下类型问题：

| 阶段 | 观测 | 处理方向 |
|---|---|---|
| Module import | `lightop` 缺少特定算子符号 | 匹配海光源码与 wheel |
| mHC import | `gfx936` 环境的导入链碰到 `gfx95` FP8 依赖 | 审查后端选择与架构分支 |
| RMSNorm | 运行触发缺少 `torch.ops._C.rms_norm` | 走设备可用的 HCU/Torch 路径并数值验证 |
| Full Attention | 当时 FA3 与 `page_size=1` 冲突 | 历史试验使用 Triton |
| GDN Decode | 某些运行出现 `causal_conv1d` VMFault | 内核同步、索引检查、状态审计 |
| Pure text | 多模态 Processor 未注册 | 纯文本实验绕开多模态处理器，保留未来独立支持工作 |

这体现了本项目的主要 HCU 工程贡献方向：**在保持模型语义的条件下，处理具体软件栈与硬件后端之间的兼容问题**，而不是重复声明上游 PR 已实现的内容为自己的原创。

## 8. 分阶段验收门槛

| 阶段 | 验收条件 | 当前记录 |
|---|---|---|
| A. Import | 目标源码树中的 Native Config/Model 能导入 | 重建分支已获得相关进展 |
| B. Config | 生成正确 32/56 计划，mHC streams=2 | 最新重建分支待最终验证 |
| C. Weight | checkpoint 切片全部匹配并加载 | 历史分支完成 |
| D. Forward | 单卡 BF16 请求完成 Prefill/Decode | 历史分支完成过，但质量异常 |
| E. Correctness | Teacher Forcing、逐层和可信参考对齐 | **未通过** |
| F. Stability | 多长度多轮 Decode 无越界/VMFault | **未通过** |
| G. Performance | 固定版本且精度已验收，提供统一基线 | 待开展 |

建议每个阶段使用独立 commit / PR，保留该阶段的日志、测试脚本与回退说明。**不要因为阶段 D 曾成功，就在仓库首页显示 E/F/G 已完成。**

## 9. 计划公开的代码（尚未随本次文档发布）

完成版权及许可审查后，优先整理：

```text
patches/          # 基于特定 HCU SGLang commit 的最小差异
scripts/          # 只读环境检查、模型启动和结果收集
tests/            # execution_plan、weight_sharing、cache_identity、parity
benchmarks/       # 固定负载、原始数据和可复现脚本
```

目前这些目录并没有伴随本文档包提供可验收实现，不应创建空文件冒充已经开源的补丁与测试。

## 10. 参考

- [SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop)
- [SGLang PR #47281](https://github.com/sgl-project/sglang/pull/47281)
- [HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das)
