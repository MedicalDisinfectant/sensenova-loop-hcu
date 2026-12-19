# V2 源码来源和复现

分析包 V2_review.zip 的 SHA256 为 2da96413a3e6b558f2b5e4e0b30e8952f4052371cb35bbc837b317de8e49054f。基准 V1.zip 的 SHA256 为 6815513b190734c204e6898880ae88691527375d4a14223eeb68a5345d896516。

三个模型文件均从分析包 patches/V2/python 对应位置逐字节复制。sensenova_mhc_triton.py 与 V1 完全一致。sensenova_loop.py 第 429 行保留历史 Decode Trace 绝对路径，发布启动脚本清除该调试开关。手动开启前需检查目录和写入权限。

## 两种复现方法

从 V2 目录运行以下命令，假定旁边有解压的 V1。只在临时目录操作，完成后可清理打印出的目录。

```bash
set -eu
work=$(mktemp -d)
echo "$work"
m=python/sglang/srt/models
cp -r ../V1/source/python "$work/"
patch --batch -F0 -p1 -d "$work" < source/patches/selected_v1_to_v2.patch
diff -r "$work/$m" "source/$m"
mkdir "$work/historical"
cp ../V1/source/"$m"/*.py "$work/historical/"
patch --batch -F0 -p1 -d "$work/historical" < source/patches/v1_to_v2.diff
cp "source/$m/sensenova_mhc_bmm_triton.py" "$work/historical/"
diff -r "$work/historical" "source/$m"
```

第一种使用收集脚本生成的补丁，覆盖模型调用点并新增算子。第二种使用历史原始 diff，只修改调用点，需要另放入新增算子。分析包 historical 目录中的算子与发布副本一致。复现范围限这三个模型文件，无法据此推断整个 SGLang 树的其他差异。

## 脚本改动

分析包未包含原 common_env.sh、source_manifest.json、capture_server.py 和 analyze_v2_evidence.py。发布脚本沿用 V1 的路径管理、环境设置、六组压测及冒烟测试，加上 V2 的启动参数、模块定位检查、BMM 和调试开关。源码校验使用 SHA256SUMS.txt。算子验证程序仅调整被测文件位置。三轮测试保留历史客户端参数，直接保存日志和 JSONL，省略缺失的配置采集及汇总工具。没有打包完整 Profiling 流程。
