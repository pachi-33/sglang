---
name: sglang-pp-chunk-trace
description: 指导或执行 SGLang Ascend NPU 的 PP prefill 流水线打点。用于安装、检查和卸载 pp_chunk_trace 补丁，在 P 节点启动脚本中启用采集，校准跨机时钟，控制采集窗口，汇集各 rank 的 JSONL 并生成 Perfetto 时间线与 CSV。
---

# SGLang PP Chunk Trace 操作手册

按用户要求选择步骤。已有 JSONL 时直接从第 5 节开始。只要求修改脚本时，交付脚本差异、语法检查和启动方法，保持运行中的服务不变。先确认实际仓库、服务解释器、P 节点及各自预期 worker 数、启动入口、输出目录是否共享。下文为 Bash 示例，替换示例地址和路径。每个终端、容器及远端 shell 分别设置所需变量。

本文件上一级是工具根目录，详见 [工具说明](../README.md)。本版支持 NPU eager、PP > 1、普通及 PD prefill 单层 EAGLE/NEXTN MTP 的纯 EXTEND prefill。保留已有 MTP 配置，不开启 SGLANG_ENABLE_PP_SPEC。检查末级 MTP_DRAFT_EXTEND 和 chunks.csv 的 mtp_draft_ms，draft 已含在 forward 中，不能重复相加。遇到不兼容的模型运行配置，说明限制，保留现有推理参数。三种 Host 完成事件还依赖分离式 prefill 主干的 `_pp_prefill_completion_event` 及调用点，可在 `scheduler_pp_mixin.py` 和 `disaggregation/prefill.py` 核查。

## 1. 每个 P 节点检查并安装

在实际运行服务的容器或虚拟环境中，从目标 SGLang 仓库根目录运行。若工具和服务源码分开部署，分别指定两个绝对路径。核对 Python 查找到的 sglang 来自待检查的源码。

```bash
REPO="$(pwd -P)"
TOOL="$REPO/tools/pp_chunk_trace"
PY="$(command -v python3)"
"$PY" -c 'import sys,importlib.util; print(sys.executable, importlib.util.find_spec("sglang"))'
"$PY" "$TOOL/install.py" status
(cd "$TOOL" && "$PY" -m pp_chunk_trace.compat "$REPO")
```

只有 `compatible: true` 才继续启用。检查失败时报告具体方法和代码版本，不要跳过检查或直接改哈希。若已安装且 source 与预期目录一致，可跳过安装。若指向另一份工具，先确认是否需要切换，按第 6 节卸载旧注册。

```bash
"$PY" "$TOOL/install.py" install
"$PY" "$TOOL/install.py" status
(cd / && "$PY" -c 'import pp_chunk_trace; print(pp_chunk_trace.__file__)')
```

确认 installed 和 source_exists 都为 true，source 和实际导入路径正确。安装器在当前 Python 的 site-packages 写入 `zz_pp_chunk_trace.pth`，引用工具绝对路径。安装后保持该目录可见。若显式使用 `--target "$SITE_PACKAGES"`，安装、状态、卸载均使用同一参数，且该目录必须由服务 Python 启动时处理。安装不会开启采集。

## 2. 多机先启动一个参考时钟

单机跳过此步。多机在一台所有 P 节点都能访问的机器单独运行以下命令，例中为 node0 的内网 IP。服务无认证，使用可信内网。

```bash
cd "$TOOL"
"$PY" -m pp_chunk_trace.clocks serve --host 10.0.0.1 --port 29681
```

记录输出的 clock_id。所有机器包括 node0 都连接这个地址。启动 P 服务前确认时钟已监听，直到所有节点 finish 成功再停止。重启时钟会生成新 clock_id，混用会导致合并失败。每张卡通过独立 stream 将 NPU 时间映射到本机 Host 单调时钟，Host 默认采样 5 次取最小 RTT。合并器利用初始化、start 和 finish 的校准点做分段线性映射。无需手动平移时间轴。

## 3. 在启动脚本开启 Trace

将以下片段放在 P 服务环境初始化之后、启动 Python 或分布式 launcher 之前。保持原命令、工作目录、PP/TP/CP、通信与模型参数不变。下例由调用方传入一次性运行编号，每次实验集中生成一次，分发相同值到所有 P 节点。

```bash
if [ "${PP_CHUNK_TRACE_ENABLE:-0}" = 1 ]; then
    export PP_CHUNK_TRACE_ENABLE=1
    export PP_CHUNK_TRACE_RUN_ID="${PP_CHUNK_TRACE_RUN_ID:?请传入本轮统一的运行编号}"
    export PP_CHUNK_TRACE_DIR="${PP_CHUNK_TRACE_DIR:-/tmp/pp-chunk-traces}"
    if [ -n "${PP_CHUNK_TRACE_CLOCK_ADDR:-}" ]; then
        export PP_CHUNK_TRACE_CLOCK_ADDR
    else
        unset PP_CHUNK_TRACE_CLOCK_ADDR
    fi
fi
# 下面保留原有服务启动命令
```

用 `bash -n 实际脚本路径` 验证 Bash 脚本。若经 SSH、Docker、调度器或多层脚本启动，确保四个变量传到实际 worker，避免只在登录 shell 设置。例如 Docker 用四个 `-e 变量名` 传入已导出的变量并挂载输出目录。共享启动脚本仅在 P 分支启用，所有参与的 PP/CP/TP rank 使用同一版工具。

**多机启动示例**。各 P 节点使用相同 RUN_ID 和 CLOCK_ADDR。单机先 `unset PP_CHUNK_TRACE_CLOCK_ADDR`，省略下方地址赋值。替换最后一行的脚本和参数。

```bash
export PP_CHUNK_TRACE_ENABLE=1
export PP_CHUNK_TRACE_RUN_ID=glm53-128k-001
export PP_CHUNK_TRACE_DIR=/tmp/pp-chunk-traces
export PP_CHUNK_TRACE_CLOCK_ADDR=10.0.0.1:29681
bash ./start-prefill.sh
```

RUN_ID 长 1–128，首字符为英文字母或数字，其余可加点、下划线和连字符。每进程只支持一次 start/finish，下一轮重启服务并换新编号。DIR 是父目录，工具自动追加 RUN_ID。若共用存储，给各节点独立父目录，例如 `/shared/pp-traces/node0` 和 `/shared/pp-traces/node1`，隔离控制文件。可选 `PP_CHUNK_TRACE_MAX_PENDING` 默认 128 对事件，出现 dropped 时评估增大容量。

## 4. 在每台 P 机器控制采集

另开终端，进入与 worker 相同的运行环境和文件系统。下面用已安装补丁的 python3。DIR 和 RUN 必须匹配本节点的启动变量。等待所有服务 ready、预热完成。

```bash
DIR=/tmp/pp-chunk-traces
RUN=glm53-128k-001
python3 -m pp_chunk_trace.control start --directory "$DIR" --run-id "$RUN" --timeout 30
```

逐机检查退出码为 0、workers 等于预期本地参与 rank 数、pending 和 errors 均为空。control 只统计已发现的 JSONL，空列表不能证明所有 rank 已到齐。所有节点通过后再发测试请求，start 无需同时执行。等所有目标请求完成后，各机执行下列命令。

```bash
python3 -m pp_chunk_trace.control finish --directory "$DIR" --run-id "$RUN" --timeout 60
```

重复核对退出码、workers、pending、errors。超时参数范围 0–60 秒。无文件时检查 .pth、服务解释器、环境变量、容器挂载和 RUN_ID。finish 失败时保留原始文件和日志，标为不完整。避免在 finish 前停止 worker 或时钟服务。

## 5. 收集、合并并验收

在可信汇总机使用同版工具和 Python 3.9+，无需安装 Torch、NPU 或 .pth。下例在 node0 执行，node1 是可访问的 SSH 主机名。使用新目录避免混入旧实验。仅在有相应主机访问和数据传输授权时复制，保留原始文件。

```bash
RUN=glm53-128k-001
DIR=/tmp/pp-chunk-traces
WORK="$(mktemp -d "$PWD/pp-trace.XXXXXXXX")"
mkdir -p "$WORK/node0" "$WORK/node1"
cp "$DIR/$RUN/"*.jsonl "$WORK/node0/"
scp "node1:$DIR/$RUN/*.jsonl" "$WORK/node1/"
```

每多一台按实际远端 DIR 增加独立目录和复制命令。核对各目录文件数与 finish 的 workers 一致。单机直接用本地 RUN 目录。共享存储直接传入各节点 RUN 目录。以下三种输入按需选一种，TOOL 使用汇总机上的绝对路径，OUT 选新的输出目录。

```bash
INPUTS=("$WORK/node0" "$WORK/node1")
# 单机改用 INPUTS=("$DIR/$RUN")
# 共享存储改用 INPUTS=("/shared/pp-traces/node0/$RUN" "/shared/pp-traces/node1/$RUN")
OUT="$PWD/timeline-$RUN"
(cd "$TOOL" && python3 -m pp_chunk_trace.merge "${INPUTS[@]}" --run-id "$RUN" --output "$OUT")
```

出现 clock_id 冲突时，检查所有机器是否配置同一地址、时钟是否重启、是否混入旧文件。缺少共同校准信息时重新采集，不改写原始时间戳。向用户返回输出路径、参与节点和 rank 数、forward_records、stage_spans、completion_markers、警告和未验证项。

| 文件 | 验收和解释 |
|---|---|
| warnings.json | 先检查缺 rank、截断、时钟及丢记录告警。合并成功仍可能有告警。 |
| trace.json | 用 Perfetto 打开，检查各 DP lane 的 PP Stage、rank 轨道、Chunk 和 Host 标记。包含 rid，按实验数据管理。 |
| summary.csv | 检查 complete 和 missing_batch_count。Forward 以外的时间可包含调度与通信，不能直接当作设备空闲。 |
| chunks.csv | 核对请求范围、重试与各 rank 的耗时。CP/TP 记录同一逻辑 Chunk，token 数不可重复相加。 |
| handoffs.csv | 下游开始减上游结束，含排队和调度。查看 uncertainty_ms 与 status，uncertain 或负值不能用来推算链路带宽。 |
| completions.csv | result_processed 表示末块后处理后进入传输队列，release_ready 表示传输成功或失败已有 PP 共识，response_enqueued 表示输出与释放路径已执行，不能据此推算客户端收包时间。 |

仅有 Forward 时检查是否使用分离式 prefill、是否包含主干 Hook、请求是否完整落入采集窗口。等待 bootstrap 后异常退出的请求可能缺少后两个事件。

## 6. 关闭与卸载

若仍在采集，先完成第 4 节的 finish。只需暂停时，从实际启动入口移除启用配置或将开关设为 0，重启后的新进程就不会注入。彻底卸载时，在每个已安装的服务环境中执行，复用第 1 节的 PY、TOOL 和可选 --target。

```bash
unset PP_CHUNK_TRACE_ENABLE PP_CHUNK_TRACE_RUN_ID PP_CHUNK_TRACE_DIR
unset PP_CHUNK_TRACE_CLOCK_ADDR PP_CHUNK_TRACE_MAX_PENDING
"$PY" "$TOOL/install.py" status
"$PY" "$TOOL/install.py" uninstall
"$PY" "$TOOL/install.py" status
```

先核实 status 指向本次要移除的注册，再执行 uninstall。确认 installed 为 false。卸载只移除工具拥有的 .pth，保留源码与 trace。已运行进程仍有包装，按用户安排重启生效。若安装器拒绝未知文件，报告路径及原因，保留原文件。
