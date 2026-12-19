# V3 来源与复现

- V3_review.zip 的 SHA256 为 d26331452c008ba31e576903f86a431c8eca0cb41745637d707db2f74e71db49。
- V2.zip 的 SHA256 为 e10b347489078ec7b0e8ef64f1cce6022a7fb31952bc91fa18ea5baa75ce32f8，对应 V2 目录树 855f4862948092c2cd682077e8ec9b5dd3f38235。
- 四个模型文件来自 patches/V3/python，保留原始字节。历史清单 source_manifest.json 中的四个模块哈希及 V2 模型哈希均已核对。sensenova_loop.py 第 430 行保留历史 Decode Trace 目录，启动前清除继承的实验开关。
- 历史清单中的 archive_sha256 指向未提供的归档。historical_probe_sha256 为 196b907367c26a3dbae7142df26edb9038c3e29fef2478c3fa2800045ca0a186，所附 verify_v4_router_reference.py 为 f4c4bd66b89ac4726f8fe0ad195d68152534e91eb9fbe5f0053ea66d90083156。无法确认是否为同一版本，未把该参考文件用于验证或发布。实际使用分析包中的 verify_v3_router.py，原样保留。

## 复现增量

从 V3 目录执行，旁边须有解压的 V2 发布目录。第一条路径采用收集时生成的增量补丁。第二条路径使用原始 diff 加独立算子，原始 diff 仅包含导入和调用点。两次 diff 均应无输出。只核验提供的模型文件。

```bash
set -eu
work=$(mktemp -d)
echo "$work"
m=python/sglang/srt/models
cp -r ../V2/source/python "$work/"
patch --batch -F0 -p1 -d "$work" < source/patches/selected_v2_to_v3.patch
diff -r "$work/$m" "source/$m"
mkdir "$work/hist"
cp ../V2/source/"$m"/*.py "$work/hist/"
patch --batch -F0 -p1 -d "$work/hist" < source/patches/v2_to_v3.diff
cp "source/$m/sensenova_router_linear_triton.py" "$work/hist/"
diff -r "$work/hist" "source/$m"
```

## 发布脚本调整

复用 V2 的恢复框架、环境检查、冒烟和六组测试。历史 common_env.sh 保存为 scripts/ab_env.sh，另用 scripts/common_env.sh 配置通用路径。原包缺少 check_sources.py，已按清单补写哈希与模块定位检查。原 prepare_v3.py 依赖历史工程目录，发布版改从 V0 恢复。启动、停止、采集和分析脚本适配 runtime 目录与 MODEL_PATH，采集按记录的 PID 检查启动进程。历史对照使用 V2 客户端，本版两组统一使用 V3 恢复树客户端，使 V3 能独立运行。正式对照仍需 V2 服务源码。未打包运行日志、原始 Trace、权重或测试结果。
