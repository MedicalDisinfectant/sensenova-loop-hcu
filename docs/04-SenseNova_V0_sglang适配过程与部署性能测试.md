# SenseNova-Loop-9B · V0 海光 BW1000 原生 SGLang 适配


## 目录

- [1. 当前成果](#1-当前成果与版本边界)
- [2. 环境与模型](#2-环境与模型)
- [3. 原生 Torch 基线](#3-原生-torch-基线)
- [4. 从海光 SGLang 到 SenseNova 原生模型的适配](#4-从海光-sglang-到-sensenova-原生模型的适配)
- [5. Torch 成功后的正确性排查与 NHD 修复](#5-torch-成功后的正确性排查与-nhd-修复)
- [6. 源码差异、归档及恢复关系](#6-源码差异归档及恢复关系)
- [7. 手动恢复 V0 源码](#7-手动恢复-v0-源码)
- [8. 模型启动与性能测试](#8-后台启动与正确性验收)

---

## 1. 当前成果

| 项目                              | 当前状态 |
|---------------------------------|------|
| 原生 Transformers/PyTorch BF16 推理 | 已通过  |
| Torch 六组性能测试                    | 已通过  |
| 海光 SGLang 基础源码、PR #47281 准备     | 未完成  |
| NHD 适配                          | 未完成  |
| 新容器 512/512 重复生成及 C1/C8/C64 性能  | 待执行  |


技术路线：

```text
官方 BF16 模型 + 原生 Transformers/PyTorch
  └─ 正确性参考、Torch 性能基线

海光 SGLang 0.5.18 + PR #47281 上游模型实现
  └─ 模型回移植、Config 注册、Loop/mHC、RMSNorm 兼容
      └─ Torch 与 SGLang 数值对照
          └─ GDN / Conv1D / Cache / Full Attention 定位
              └─ HND Value Head Dim 越界根因
                  └─ NHD 布局 + Decode 维度保护
                      └─ NHD 黄金源码快照
                          └─ 新容器恢复 = V0
                              └─ Graph OFF 六组压测
                                  └─ 下一阶段：CUDA Graph，随后 V1–V10
```


## 2. 环境与模型

### 2.1 软件环境

| 项目 | 历史黄金环境 |
|---|---|
| 加速器 | 海光 BW1000，Torch 设备名 `BW` |
| DTK / HIP | 26.04 / 6.3.26113（已运行日志） |
| Python | 3.10.12 |
| torch | `2.11.0+das.opt1.dtk2604.2609011004.gf088f2` |
| triton | `3.6.0+dtk2604.torch2110.2608312235.gbfc0dd` |
| sglang | `0.5.18+dtk2604.torch2110.2609010930.gddbbcc` |
| sglang-kernel | `0.4.6.post1+dtk2604.torch2110.2609010930.gddbbcc` |
| aiter | `0.1.5+dtk2604.torch2110.2609011025.gd991b4` |
| transformers | 5.12.1 |
| 模型目录 | `/SenseNova-Loop-9B` |

检查命令：

```bash
python3 -V
python3 -m pip show torch triton sglang sglang-kernel aiter transformers aiohttp requests
hy-smi

python3 - <<'PY'
import torch, transformers
print("TORCH", torch.__version__)
print("HIP", torch.version.hip)
print("TRANSFORMERS", transformers.__version__)
print("HCU_AVAILABLE", torch.cuda.is_available())
assert torch.cuda.is_available()
print("DEVICE", torch.cuda.get_device_name(0))
PY

ls -lh /SenseNova-Loop-9B/
```

不要执行通用 PyPI 的 `pip install -U torch/triton/sglang`；保留海光匹配的驱动、Kernel 和 Python 软件栈。历史源码归档不包含驱动、模型权重或完整容器镜像。

### 2.2 模型关键架构

以下值来自恢复包的原始 `model_config.json`：

| 参数 | 数值 |
|---|---|
| model_type | `sensenova_loop` |
| architecture | `SenseNovaLoopForConditionalGeneration` |
| Hidden Size / Intermediate Size | 4096 / 12288 |
| 物理层数量 | 32 |
| Loop 区间 | `[4, 28)` |
| 循环次数 | 2 |
| 逻辑层数量 | 56 |
| Full Attention 间隔 | 4 |
| Full Attention Q/KV Heads | 16 / 4 |
| Full Attention Head Dim | 256 |
| GDN Key/Value Heads | 16 / 32 |
| GDN Key/Value Head Dim | 128 / 128 |
| GDN Conv Kernel Dim | 4 |
| GDN SSM 状态精度配置 | float32 |
| mHC Streams / Sinkhorn 迭代 | 2 / 20 |
| mHC 范围 | `[4, 28)`，每次循环均执行 |
| mHC fixed_identity / pre_scale | false / 1.0 |

逻辑层序列为 `0..3 + 4..27 + 4..27 + 28..31`。因此 32 个物理层对应 56 次逻辑执行，其中 GDN 42 次、Full Attention 14 次。

注意：模型原始配置中虽然有 MTP、Vision 字段，但 V0 没有启用推测解码或图像理解，不能据此认为 V0 已验证这些能力。

## 3. 原生 Torch 基线

使用官方模型目录中的 `modeling_sensenova_loop.py`，通过 Transformers `get_class_from_dynamic_module()` 加载 `SenseNovaLoopForConditionalGeneration`，BF16 单卡，`attn_implementation="eager"`，不使用 SGLang 或 CUDA Graph。

原生推理验收：权重 856/856，输出 `2`，生成 24 Tokens，耗时 17.186 s，加载显存 17.539 GiB，峰值分配显存 17.709 GiB。

### 3.1 已保存的六组性能基线

| Batch Size | Input | Output | TTFT (ms) | TPOT (ms) | Output (tok/s) | Peak allocated (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 865.23 | 515.02 | 1.93 | 17.73 |
| 1 | 512 | 512 | 992.20 | 522.94 | 1.91 | 17.82 |
| 8 | 128 | 128 | 1332.19 | 534.05 | 14.81 | 18.32 |
| 8 | 512 | 512 | 4250.54 | 522.95 | 15.09 | 19.08 |
| 64 | 128 | 128 | 8047.86 | 536.46 | 107.53 | 23.01 |
| 64 | 512 | 512 | 31461.46 | 548.41 | 105.13 | 29.15 |


### 3.2 原生 Torch 测试文件

```text
/root/private_data/sensenova-port/scripts/bench_sensenova_native_torch_6cases.py
/bench/native_torch_benchmark.log
/bench/bench_sensenova_torch_6cases_<时间戳>/
    config.json
    requests.jsonl
    outputs.jsonl
    rounds.csv
    summary.csv
    summary.json
```

`requests.jsonl` 是后续 V0 和各非投机优化版本重放的固定输入。
## 4. 从海光 SGLang 到 SenseNova 原生模型的适配

### 4.1 源码准备与移植策略

本次重建时，先复制镜像自带的海光 SGLang Python 包到独立目录，再解压用户找到的上游 `sglang-refs-pull-47281-head.zip`。上游只作为参考，不直接覆盖安装整个上游执行框架。

| 源码 | 作用 |
|---|---|
| 海光 SGLang 0.5.18 | 保留海光原生 Qwen3.5、Attention/GDN、执行器、Kernel 接口 |
| PR #47281 | SenseNova Loop、mHC、配置与模型实现参考 |
| `src/sglang-hcu-pr47281/python` | 本次基础适配对照目录 |
| `src/sglang-hcu-pr47281-restored/python` | 本次实际运行的完整 NHD 成功源码（V0） |


构建SGLang实验环境，后续适配都在这里完成。仅在需要重建原始参考目录时执行（当前已完成，不需要重跑）：

```bash
(
set -euo pipefail
WORK=/root/private_data/sensenova-port
cd "$WORK"
BASE=$(python3 - <<'PY'
import importlib.util
import importlib.metadata as md
from pathlib import Path
v = md.version("sglang")
assert v == "0.5.18+dtk2604.torch2110.2609010930.gddbbcc", v
print(Path(importlib.util.find_spec("sglang").origin).resolve().parent)
PY
)
mkdir -p "$WORK/src/sglang-hcu-pr47281/python" "$WORK/src/upstream-pr47281"
test -f "$BASE/srt/models/qwen3_5.py"
if [ ! -e "$WORK/src/sglang-hcu-pr47281/python/sglang" ]; then
  cp -a "$BASE" "$WORK/src/sglang-hcu-pr47281/python/sglang"
fi
unzip -nq "$WORK/sglang-refs-pull-47281-head.zip" -d "$WORK/src/upstream-pr47281"
)
```

### 4.2 四个核心基础适配文件

以下是历史基础适配所涉及的核心文件（不是相对于原始海光镜像的完整最小 patch 清单）：

| 相对 `python/sglang/` 路径 | 功能 |
|---|---|
| `srt/configs/sensenova_loop.py` | SenseNova Config、执行计划、GDN 注册 |
| `srt/models/sensenova_loop.py` | 模型主体、Loop/mHC、缓存身份、权重加载 |
| `srt/configs/model_config.py` | 原生模型配置识别和 56 层转换 |
| `srt/layers/layernorm.py` | HCU GemmaRMSNorm 无 residual 接口兼容 |

本次早期已经手动复制这四个文件至 `sglang-hcu-pr47281`，并通过 Config、EntryClass 和 `get_layer(idx, prefix)` 导入验证。该目录保留作为对照，**不要把这些早期文件再次覆盖进 V0 restored 目录**。

### 4.3 Config 与 Loop 展开

`configs/sensenova_loop.py` 定义 `SenseNovaLoopTextConfig(Qwen3_5TextConfig)` 和 `SenseNovaLoopConfig(Qwen3_5Config)`，保存物理层参数并把执行层配置展开。

核心代码：

```python
self.execution_plan = (
    tuple(range(start))
    + tuple(range(start, end)) * count
    + tuple(range(end, depth))
)
text.update(
    physical_num_hidden_layers=depth,
    physical_layer_types=kinds,
    num_hidden_layers=len(self.execution_plan),
    layer_types=[kinds[i] for i in self.execution_plan],
    execution_plan=self.execution_plan,
    mhc=mhc,
)
self.text_config = SenseNovaLoopTextConfig(**text)
```

`layers_block_type` 将 `full_attention` 转为海光 decoder 类型 `attention`，其余为 `linear_attention`。注册 `LinearAttnModelSpec`，把原生模型的 Linear Attention 接至：

```text
sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend
```

注册项包括 `unwrap_text_config=True`、`uses_mamba_radix_cache=True`、`support_mamba_cache=True`、`support_mamba_cache_extra_buffer=True`。这些配置用于混合 Attention 的状态池和调度接入。

### 4.4 物理权重共享、逻辑层缓存独立

`models/sensenova_loop.py` 中 `SenseNovaLoopModel` 继承海光 Qwen3.5 的接口。构造 `physical_layers` 字典，首次访问某物理层时创建 decoder；第二次访问通过 `_new_visit()` 浅复制模块及必要的 `_modules` 映射。

关键逻辑：

```python
layer = copy.copy(physical_layer)
layer._modules = layer._modules.copy()
# 对 GDN：复制 linear_attn 与其内部 attn 的模块身份
# 对 Full Attention：复制 attn 模块身份
# 保留物理层参数，分别设置逻辑执行层 ID
layer.layer_id = execution_layer_id
```

构造阶段遍历 56 个访问层，检查 decoder ID、Attention cache module ID 是否与 visit 一致，并检查 Attention module 对象是否发生意外 alias。

| 访问 | 物理层 | 逻辑层 |
|---|---|---|
| 前段 | 0–3 | 0–3 |
| 第一轮 Loop | 4–27 | 4–27 |
| 第二轮 Loop | 4–27 | 28–51 |
| 后段 | 28–31 | 52–55 |

原则是权重共享、不同逻辑访问使用独立 Cache ID，不能把 56 次执行误建成 56 份独立物理权重，也不能把两轮逻辑层的缓存错误合并。

海光 `make_layers` 回调会传入 `prefix=`；因此回调必须采用 `def get_layer(idx: int, prefix: str)`，再使用 `layer_prefix = prefix`。模型同时使用浅复制的 decoder_config 保证海光 Qwen3.5 接受相应文本模型类型。V0 只支持 BF16、TP=PP=1，不支持量化、DP attention、PP handoff 和视觉 deepstack 输入。

### 4.5 mHC 双流残差适配

`SenseNovaMHCRouter` 保留上游数学实现：

1. 将 Hidden States 解为两个残差流；FP32 扁平向量进行 RMS 类归一化。
2. FP32 `F.linear` 得到 pre、post、mix 参数。两流、非固定 identity 时输出维数 `2*2 + 2*2 = 8`，输入维数 `2*4096 = 8192`。
3. `pre = sigmoid(logits)`，`post = 2*sigmoid(logits)`；2×2 Mix 在 log-space 做 20 次行列交替归一化，再取指数。
4. BF16 `torch.bmm` 按 pre 读取分支输入，接原有 GemmaRMSNorm；分支执行原生 Attention/GDN 或 MLP。
5. `mixed = bmm(mix, residual)`，`update = post * branch`，将两部分相加并 flatten。

原始 Sinkhorn：

```python
for _ in range(self.iterations):
    mix = mix - torch.logsumexp(mix, dim=-1, keepdim=True)
    mix = mix - torch.logsumexp(mix, dim=-2, keepdim=True)
mix = mix.exp()
```

原始 merge：

```python
mixed = torch.bmm(mix.to(residual.dtype), residual)
update = post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)
return (mixed + update).flatten(-2)
```

每个物理 mHC 层有 Attention Router 和 FFN Router；进入 mHC 区间时复制完整 hidden vector 到双流，离开时对两个流取均值。普通层复用海光原始 decoder/LayerCommunicator 的 hidden/residual 契约。

V0 上述代码没有进行 Triton Sinkhorn、BMM、Router、Merge 或 Front 融合。后续 V1–V7 的目标是减少小算子和 Launch 开销，不能提前在 V0 开启。

### 4.6 权重映射和完整性检查

`SenseNovaLoopForConditionalGeneration.load_weights()` 按 `self.model._weight_layer_indices` 把 checkpoint 物理层名映射至对应的首次逻辑访问层，交由继承的 Qwen3.5 loader 加载。检查 mHC 范围内各 `mhc_attn`、`mhc_ffn` 的 `weight`/`bias` 是否实际加载；缺失则抛异常。

源码明确跳过 `model.language_model.loop_gate.logits`，因为此版本使用配置指定的固定循环执行计划。它并不验证动态 Loop Gate 的行为；不能把固定 Loop 路径的正确性扩展为动态模型能力的全面验证。

### 4.7 原生 Config 识别修复

`configs/model_config.py` 中存在 `SN_HCU_NATIVE_CONFIG_56` 标记：

```python
if self.hf_config.architectures[0] == "SenseNovaLoopForConditionalGeneration":
    from sglang.srt.configs.sensenova_loop import SenseNovaLoopConfig
    raw = json.loads((Path(self.model_path) / "config.json").read_text())
    self.hf_config = SenseNovaLoopConfig(**raw)
```

真实代码还有 architecture 存在性判断，并断言 56 个执行层、32 个物理层、execution_plan 长度和 `mhc` 配置。解决误按普通 Qwen3.5 文本 Config 解析导致的 `mhc` 属性丢失及循环层数错误。

### 4.8 海光 RMSNorm 兼容

`layers/layernorm.py` 的 GemmaRMSNorm `forward_hip()` 中，HCU 无 residual 分支绕过未注册的 vLLM `_C.rms_norm`：

```python
# HCU: vLLM's torch.ops._C.rms_norm is not registered.
# Use native Gemma RMSNorm for the no-residual path.
if _is_hcu and residual is None:
    return self.forward_native(x)
```

只对特定接口分支回退，保留正常的 residual 融合路径。历史独立 fused RMSNorm 数值测试曾因原地修改输入造成错误参考值；修正测试顺序后，被测 BF16 路径通过。不能将所有历史报错归结为 RMSNorm 算法错误。

## 5. Torch 成功后的正确性排查与 NHD 修复

### 5.1 诊断过程与原始源码包

历史上 SGLang 已可加载模型，却出现乱码、随机 Decode Token、Logprob null、NaN 和 VMFault。原生 Torch 正确生成成为参考。按实际排查链整理：

| 顺序 | 排查/修复 | 对应保存资料 | 最终处理 |
|---:|---|---|---|
| 1 | 对照 Loop、mHC 原始数学及权重映射 | `sensenova_torch_reference_compare.tar.gz` | 核对公式，不重写 mHC |
| 2 | GDN Torch 参考与融合路径差异 | `sensenova_gdn_torch_fallback_sources.tar.gz` | 诊断用途 |
| 3 | Conv1D/Gated Delta Rule/Cache 接口 | `sensenova_gdn_fallback_interfaces.tar.gz` | 诊断用途 |
| 4 | Conv1D Prefill/Decode 独立验证 | `sensenova_conv1d_compare_sources.tar.gz` | 被测算子通过 |
| 5 | Packed GDN Decode 独立验证 | `sensenova_fused_gdn_kernel_compare.tar.gz` | 被测算子通过 |
| 6 | Cache Metadata 与索引生成链 | `sensenova_metadata_rootcause.tar.gz`、`sensenova_cache_sources_20261126.tar.gz` | 不继续猜测 Slot 分配器 |
| 7 | 逐层 Trace、Layer 3 Full Attention | `sensenova_layer3_full_attention_debug.tar.gz` | 定位首次异常层 |
| 8 | Decode Stage 1/2、真实 QKV/显存捕获 | `sensenova_layer3_decode_kernel_sources.tar.gz`、`sensenova_l3_real_capture.tar.gz` | 定位 scratch 越界 |
| 9 | 临时 HND Getter 修复及安全保护 | `backups/hnd_vdim_working_20261126_211924/` | 保存 HND 修复版，不作为最终 V0 |
| 10 | 原始 Getter + NHD 环境变量 | `sglang_python_nhd.tar.gz` | 最终采用 |

这些历史包用于追溯故障，不是逐个安装的性能优化补丁。部分诊断曾引入新的实验性问题（如 GDN Torch Fallback 的非法 slot），最终没有选择该计算路径。

### 5.2 真实 Token 对齐和逐层 Prefill 对照

历史排查发现启动 warmup 的 trace 被误当成正式请求 trace；通过显式 input_ids、区分预热与正式请求，最终获得对应 12 Token 输入的逐层数据。

历史同一输入的关键结果（来自当时数值对照记录）：

| 位置 | 相对 L2 误差 | 余弦相似度 |
|---|---:|---:|
| Embedding | 0% | 1.000000 |
| Layer 0 | 0.49% | 0.999999 |
| Layer 3 | 0.76% | 0.999976 |
| Layer 4（mHC 入口） | 0.69% | 0.999977 |
| Layer 27 | 1.80% | 0.999841 |
| Layer 28 | 1.79% | 0.999843 |
| Layer 51 | 3.45% | 0.999417 |
| Final Norm | 3.52% | 0.999383 |

原生 Torch 和 SGLang 的首 Token 均为 271。该结果支持这组输入的 Prefill 整体一致，但不是逐元素严格等价，也不代表所有 Decode 状态正确。

### 5.3 首次异常：逻辑 Layer 3

历史冷启动多次请求首 Token 一致，第二个 Token 分叉，有时为 0 且 Logprob null。相同 Decode 输入的 Layer 0–2 完全一致，从 Layer 3 出现大幅偏差或 NaN。

Layer 3 是 Full Attention，不是 GDN。真实 Q、K、V 和逻辑顺序读取的 KV Cache 一致，而 Triton Decode 输出分叉；因此进一步定位到 Decode Attention 内部。

Stage 1 执行前 `num_kv_splits=13`，历史异常请求执行后出现负数（例如 `-1120022046`）。独立 Kernel 测试却在正确分配 buffer 的条件下通过。这提示问题在服务中的 buffer 分配/内存契约，不应直接归咎于 Triton 编译器或数学公式。

### 5.4 根因：HND Value Head Dim 读取错误

原始 `HybridLinearKVPool.get_v_head_dim()`：

```python
return self.full_kv_pool.get_value_buffer(
    self.full_kv_pool.start_layer
).shape[-1]
```

历史真实 HND V Cache：

```text
V Cache:              (329534, 4, 256, 1)
                        slots heads  dim page
错误 Value Head Dim:  1
真实 Value Head Dim:  256
错误 attn_logits:     (1, 16, 16, 1)
正确 attn_logits:     (1, 16, 16, 256)
```

历史 capture 的 FP32 scratch 大小分别为 1,024 bytes 和 262,144 bytes，实际所需空间是错误分配的 256 倍。Stage 1 按真实 Value Head Dim=256 访问，而 buffer 按 1 分配，存在越界写入。

真实捕获中 `attn_logits` 的结束地址恰好等于相邻 `num_kv_splits` 的起始地址。配合执行前后异常的元数据，解释了此前随机 Token、NaN 和 VMFault。独立测试使用正确形状，因而没有复现同一错误。

### 5.5 两阶段修复和最终选择

先临时修复 `memory_pool.py` 中的 Getter，改取 Full KV Pool 的 `v_head_dim` 元数据；在 `triton_backend.py` 添加 `SENSENOVA_HND_VDIM_GUARD_V1`，在 Layer 3 Decode 前检查 `attn_logits.shape[-1] == layer.v_head_dim`。HND 修复后短请求连续三次输出 `[271,17]`。

随后进行 HND 修复版与 NHD 原始 Getter 的 A/B：

```bash
export SGLANG_KV_LAYOUT_HCU_FA=0
export SGLANG_USE_HND_KVCACHE=0
```

在 NHD 布局下，Value Head Dim 位于最后一维，原始 Getter 即可返回 256。两种方案短请求结果一致，最终选择 NHD，恢复公共 `memory_pool.py` 的原始 Getter，保留 Layer 3 scratch 检查：

```python
# SENSENOVA_HND_VDIM_GUARD_V1
if layer.layer_id == 3:
    if attn_logits.shape[-1] != layer.v_head_dim:
        raise RuntimeError(
            "Layer3 Triton scratch dim mismatch: "
            f"attn_logits={tuple(attn_logits.shape)}, "
            f"expected_value_dim={layer.v_head_dim}"
        )
```

此保护是特定 Layer 3 的安全检查，并非整个模型所有层的普遍内存安全证明。最终 NHD 方案没有改写 Triton Attention 数学计算。

### 5.6 历史验收与本次复现边界

- HND 修复与 NHD 原始 Getter：同一固定请求输出 `[271,17]`，无无效 Logprob。
- `max_new_tokens=64/128` 的部分历史短请求因 EOS 提前结束，不能冒充 64/128 步 Decode。
- 历史随后强制长 Decode，222 输入 / 512 输出重复两次一致，记录的输出摘要为 `e6f941967a920f01`，无 null Logprob。
- 历史保存 NHD 黄金快照。本次新容器固定 Token `[271,17]` 三次回归成功；512/512 与并发场景需重新验收。

## 6. 源码差异、归档及恢复关系

### 6.1 已核验的快照

本次文档制作时实际读取用户上传的 `sensenova_sources_all_20261203_203751.tar.gz`，提取并校验内部恢复工具包四项 SHA256。

| 文件 | SHA256 |
|---|---|
| `sglang_python_nhd.tar.gz` | `458970f29e828eee22cfbb9d0b4aa4a004bf8398bc9959cc792d2f026fed439f` |
| `model_config.json` | `614dbd44b3a7fba8cd3adf5118b91ee40d51765b874de9dfadf67ea4e16ba68e` |
| `kv_layout.env` | `7232e0c42e90953d8b8f4319ef4d48b47c99ca697f557518e0765b8ac49adb41` |
| `pip_freeze.txt` | `ac722bb066add389c1a5d49f54df3d49e2d6b0ad57186e56e69f30711a1175a6` |

| 快照 | 实际大小 | `.py` 文件数 |
|---|---:|---:|
| 早期 `sglang_python_source.tar.gz` | 22,436,007 B | 3419 |
| 最终 `sglang_python_nhd.tar.gz` | 22,617,962 B | 3420 |
| `SENSENOVA_BW1000_RESTORE_KIT.tar.gz` | 22,531,004 B | 内含完整 NHD 包 |

完整 Python 文件内容 SHA256 比较：早期 SAFE → NHD，共 **4 个修改，1 个新增，0 个删除**。

| 文件（相对 `python/sglang/`） | 变化 |
|---|---|
| `srt/models/sensenova_loop.py` | 修改：调试旁路、逐层 Trace 等 |
| `srt/models/qwen3_5.py` | 修改：Layer 3 数值统计 |
| `srt/layers/attention/triton_backend.py` | 修改：KV Audit、Stage 1/2 参考捕获、维度保护等 |
| `kernels/ops/attention/decode_attention.py` | 修改：Stage 1/2 诊断 |
| `srt/layers/attention/linear/gdn_torch_fallback.py` | 新增：实验性 Torch 参考实现 |

`memory_pool.py` 在两份快照中内容相同，证明最终 NHD 不再保留临时 HND Getter 修复。`configs/sensenova_loop.py`、`configs/model_config.py`、`layers/layernorm.py` 也相同。上述差异不包含更早从原始海光源码到 SAFE 快照的移植差异。

部分诊断代码留在黄金快照，正常启动时不打开其环境变量；源码还包含一次性 Trace Entry/Guard 日志，不等于全面清理后的最小补丁。原始 Git 元数据和最初全部适配 patch 不齐全，本文不虚构完整 Git Diff。

### 6.2 当前目录

```text
/root/private_data/sensenova-port/
├── sglang-refs-pull-47281-head.zip
├── scripts/
│   ├── bench_sensenova_native_torch_6cases.py
│   └── bench_sensenova_v0_6cases.py             # 本次提供，需上传
├── patches/
│   ├── srt/                                   # 早期四个文件
│   └── V0/
│       ├── sensenova_sources_all_20261203_203751.tar.gz
│       ├── SENSENOVA_BW1000_RESTORE_KIT.tar.gz
│       └── SENSENOVA_BW1000_RESTORE_KIT/
│           ├── sglang_python_nhd.tar.gz
│           ├── SHA256SUMS.txt
│           ├── model_config.json
│           ├── kv_layout.env
│           ├── pip_freeze.txt
│           ├── python_version.txt
│           ├── restore.sh
│           ├── run.sh
│           └── test.py
├── src/
│   ├── upstream-pr47281/                       # 上游参考
│   ├── sglang-hcu-pr47281/python/              # 早期适配对照
│   └── sglang-hcu-pr47281-restored/python/     # V0 实际运行源码
└── logs/
```

独立 Python 路径隔离不同版本，系统的海光 SGLang 包和底层 Kernel 保持不变。

## 7. 手动恢复 V0 源码

> 当前已恢复且通过短请求测试，本节供换容器/重建使用。当前不需要重新解压，不要覆盖正在运行的 V0。

```bash
cd /root/private_data/sensenova-port/patches/V0
tar -xOf sensenova_sources_all_20261203_203751.tar.gz \
  ./sensenova-port/SENSENOVA_BW1000_RESTORE_KIT.tar.gz \
  > SENSENOVA_BW1000_RESTORE_KIT.tar.gz
tar -xzf SENSENOVA_BW1000_RESTORE_KIT.tar.gz
cd SENSENOVA_BW1000_RESTORE_KIT
sha256sum -c SHA256SUMS.txt
```

解压到独立目录，若目录已存在则停止，避免覆盖：

```bash
(
set -euo pipefail
WORK=/root/private_data/sensenova-port
KIT="$WORK/patches/V0/SENSENOVA_BW1000_RESTORE_KIT"
TARGET="$WORK/src/sglang-hcu-pr47281-restored"
cd "$KIT"
sha256sum -c SHA256SUMS.txt
test ! -e "$TARGET"
mkdir -p "$TARGET"
tar -xzf sglang_python_nhd.tar.gz -C "$TARGET"
test -f "$TARGET/python/sglang/srt/models/sensenova_loop.py"
test -f "$TARGET/python/sglang/srt/configs/sensenova_loop.py"
echo "NHD_SOURCE_RESTORE_PASS"
)
```

验证四个核心文件（当前可直接执行）：

```bash
cd /root/private_data/sensenova-port/src/sglang-hcu-pr47281-restored/python/sglang

sha256sum -c <<'EOF'
0e35fed31cb77c80b0d291f43fe0a6cf4510b986ccd21276f49000cf549f7793  srt/models/sensenova_loop.py
eb6df8f37ac06e6f439dd24f687e5bf1078599ade28acaa20d8799bf77c7e057  srt/configs/sensenova_loop.py
750a8d6b4cfffd5846ec47d74c7cc7a525d5989c42f4279c12bf0a2369afc4ab  srt/configs/model_config.py
158a42e12efbee26eae349ea5f2062ffe3d776ae0bce90ac662ffd2cea6d01b8  srt/layers/layernorm.py
663a746ea80a724f197bf146047f4dca44c168aad2a2a7d94e4084e21c4b9778  srt/layers/attention/triton_backend.py
1e93ec92b8071c8c4e0c190608d0f8dfb052cd3d1b594a59ad959556307f3605  srt/mem_cache/memory_pool.py
EOF
```

完整 `.py` 内容对照（只读，不修改源码）：

```bash
python3 - <<'PY'
from pathlib import Path
import tarfile, hashlib

w = Path("/root/private_data/sensenova-port")
archive = w/"patches/V0/SENSENOVA_BW1000_RESTORE_KIT/sglang_python_nhd.tar.gz"
target = w/"src/sglang-hcu-pr47281-restored"
count = 0
bad = []
with tarfile.open(archive, "r:gz") as t:
    for m in t:
        if m.isfile() and m.name.endswith(".py"):
            count += 1
            path = target / m.name.removeprefix("./")
            if (not path.is_file()
                or hashlib.sha256(path.read_bytes()).digest()
                != hashlib.sha256(t.extractfile(m).read()).digest()):
                bad.append(m.name)
print("PY_FILES_CHECKED", count)
print("MISMATCHES", bad)
assert count == 3420 and not bad
print("V0_GOLDEN_PY_SOURCE_PASS")
PY
```

上述检查针对归档中的 Python 文件；若要保证完全无额外文件，还须对比目录清单。不要用早期四个文件覆盖 restored 版本来“修复”校验失败。

## 8. 模型启动与性能测试

### 8.1  V0 模型启动
```bash
cd /root/private_data/sensenova-port/patches/V0

bash start_v0.sh
```
查看日志：
```bash
tail -f server.log
```

启动参数指定如下：
```text
参数                                      V0 配置

模型                                  SenseNova-Loop-9B

精度                                        BF16

TP / PP                                   1 / 1

Attention                                 Triton

Linear Attention                          Triton

KV Cache                                   NHD

Context Length                             2048

Max Running Requests                        64

CUDA Graph                                  OFF

MTP                                         OFF

Port                                        30000
```
### 8.2 性能测试

```bash

cd /root/private_data/sensenova-port/patches/V0

nohup python3 -u bench_sensenova_v0_6cases.py \
  > bench.log 2>&1 < /dev/null &

echo $! > bench.pid

tail -f bench.log
```
测试内容保持原定：

<img width="1044" height="405" alt="image" src="https://github.com/user-attachments/assets/276ff937-8ab8-4e1d-8728-9dc0d7b42c47" />


最终性能结果：

<img width="1212" height="300" alt="image" src="https://github.com/user-attachments/assets/1c1e7e76-c69e-43a5-9c05-d4b75403da67" />


```bash
cd /root/private_data/sensenova-port/patches/V0

DIR=$(ls -dt bench_*/ | head -1)

cat "${DIR}summary.txt"
```

最终性能结果：

### 8.3 停止服务

```bash
cd /root/private_data/sensenova-port/patches/V0

ps -fp "$(cat server.pid)"
```

确认进程正确后：
```bash
kill -TERM "$(cat server.pid)"
```

#
### 8.4 后续优化计划（不在当前 V0 开启）

| 阶段 | 单独变化 |
|---|---|
| Torch → V0 | 原生 SGLang 适配与服务执行差异 |
| V0 → Graph | 同一 V0 源码、同一测试数据，启用 Graph BS4 |
| V1 | Sinkhorn 专用 Triton 融合，并区分多模态适配带来的源码变化 |
| V2 | rocBLAS GEMM 专项调优 |
| V3.1 | mHC BMM |
| V4 | Router Linear |
| V5 | RMSNorm + Router |
| V6 | mHC Merge |
| V7 | mHC Front |
| V8 | BF16 GateUp GEMV；静态显存预算变化需单独记录 |
| V10 | NEXTN/MTP；需另做投机正确性验证和对应 benchmark |

