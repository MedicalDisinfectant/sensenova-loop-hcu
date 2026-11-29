# 01 — SenseNova-Loop-9B 模型架构与执行语义

[返回中文首页](../README_CN.md) | [English README](../README.md)

> 本文依据 BW1000 适配实验记录整理。模型架构与原始实现归属于 SenseNova 项目及相应上游贡献者；以下侧重推理框架移植时必须保持的执行语义。

## 1. 为什么不能直接套用普通 Qwen3.5 Decoder？

实验中的模型标识为：

```text
model_type:    sensenova_loop
architecture:  SenseNovaLoopForConditionalGeneration
```

它沿用了部分 Qwen3.5 相关计算实现，但还具有 **Loop 共享物理层、mHC 双流残差和混合注意力** 等特点。因此，仅让 SGLang 识别模型名称，或者把架构名改成普通 Qwen3.5，并不能保证等价计算。

## 2. 32 个物理层与 56 次逻辑执行

从适配记录中的配置检查可得：

| 配置 | 记录值 |
| --- | --- |
| 物理 Decoder 层数 | 32 |
| Loop 物理层范围 | 4–27（含端点，共 24 层） |
| 该范围执行次数 | 2 |
| 总逻辑执行层数 | 56 |
| mHC Stream 数 | 2 |

逻辑上可理解为：

```text
物理层 0–3      → 执行一次
物理层 4–27     → 第一轮访问（共享物理权重）
物理层 4–27     → 第二轮访问（复用相同物理权重）
物理层 28–31    → 执行一次

总次数 = 4 + 24 + 24 + 4 = 56
```

这里的示意展示的是**执行访问次数**，不是要求按示意重新排列 checkpoint 权重名称；真正的执行顺序应以模型配置和参考实现为准。

关键工程约束：

- 参数对象只对应 **32 组物理层权重**；
- 每次逻辑访问应有其正确的层身份及缓存状态；
- 不同访问可以复用同一份模型权重，**不能因共享对象而错误地复用 KV/GDN 历史状态**。

## 3. 混合注意力与状态缓存

适配记录中，原始物理模型包含 Full Attention 与 GDN 线性注意力层。早期调试的一次统计显示，56 次逻辑执行中有 **42 次 GDN 层访问**。

GDN 的 Decode 路径涉及卷积状态和递归状态更新，依赖正确的缓存层标识、槽位索引、张量形状与写入顺序。Full Attention 则涉及 Q/K Norm、RoPE、KV Cache 和 Prefill/Decode 不同的注意力执行路径。

在 BW1000/HCU 上，两条路径不仅要避免设备异常，还必须保证相同上下文下的输出数值合理一致。

## 4. mHC 双流残差

记录中的 mHC 使用 **2 个残差 Stream**，并涉及 FP32 路由等数值敏感步骤。旧 HCU SGLang Decoder 基于 `(hidden_states, residual)` 状态传递；上游 PR 引入了 `MHCState` 等更新的边界机制。

移植时需要特别核对：

1. 双流读出及写回的计算顺序；
2. 路由参数的数据类型；
3. Attention / FFN 前后的残差处理；
4. 与 Loop 访问之间的状态传递。

早期实验的审计曾记录 **96/96 个 mHC 参数以 FP32 加载**。这是权重映射检查的证据，但不代表整个 mHC 计算已通过逐张量数值验收。

## 5. 架构适配验收清单

- [ ] 模型注册使用正确的 `SenseNovaLoop*` 配置类
- [ ] 32 组物理权重映射到 56 个逻辑执行位置
- [ ] Loop visit 的 KV/GDN 状态身份不混淆
- [ ] 两条 mHC Stream 及 FP32 敏感运算保持正确
- [ ] Full Attention / GDN 的 Prefill 和 Decode 结果通过数值测试
- [ ] 任何版本升级后都重新进行以上验证

**相关文档：** [移植分析](03-sglang-porting.md) · [数值定位](04-correctness-debugging.md)

**参考：** [SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop) · [SGLang PR #47281](https://github.com/sgl-project/sglang/pull/47281)
