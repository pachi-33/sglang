# SGLang NPU PP prefill 时间线

**日常分析直接打开 `trace.json`。** 仍按 start → 压测 → finish → merge 操作。采集端写每个 rank 的 JSONL，合并时自动生成精简版和明细版，无需额外运行 compact。

| 想看什么 | 打开哪个文件 |
|---|---|
| PP2 两条计算轨道、GAP、每请求一条 KV 发送轨道 | `trace.json` |
| 单卡 forward、末级 MTP、Host 完成标记、KV 分阶段耗时和 PP 交接 | `trace_full.json` |
| 仅看 KV 排队、等待与发送 | `kv_trace.json`、`kv_sends.csv` |

支持单机和跨机 NPU eager、PP > 1 的普通 `EXTEND` prefill，以及 PD prefill 的单层 EAGLE/NEXTN MTP。工具不加载模型，不要求启用完整 profiler。实际计时和开销需在目标 NPU 环境验证。

## 部署版本与升级

当前分支为 `hzy/test-glm-5.3/pp-tracer`，`a776bf4664` 是 forward 兼容性检查的参考提交。所有 P 节点使用同版工具和服务源码。安装器只注册 Python 导入钩子，不会替你改动下列服务文件。升级采集端后重启 P 服务。

| 路径（相对仓库根目录） | 用途 |
|---|---|
| `tools/pp_chunk_trace/` | 采集、离线合并和操作手册，包含新版 `pp_chunk_trace/compact.py` |
| `python/sglang/srt/disaggregation/mooncake/conn.py` | Ascend 与 Mooncake 共用的发送队列和 worker 计时 |
| `python/sglang/srt/disaggregation/prefill.py` | 记录 KV 逻辑分片起点、释放共识和响应提交 |
| `python/sglang/srt/managers/scheduler_pp_mixin.py` | Host 完成钩子和末块后处理事件 |

`compat` 检查 7 个 forward 相关方法，不能凭 `compatible: true` 判断 KV、Host 或 MTP 事件齐全。已有 JSONL 仅需更新汇总机工具并重新 merge。离线转换无法补回采集时缺失的事件或分片起点。

## 时间口径

PP 建立输入依赖后，采集器在 `Scheduler.run_batch` 前后向同一条 NPU forward 流记录两个事件。区间端点取事件在设备上执行的时间。

该跨度包括前向内 Attention/FFN、CP/EP 通信依赖、权重等待、Host 下发间断及此调用中的其他准备/结果工作。它不是纯 AI Core 计算时长；最后 stage 的实际输出处理可能与其他 stage 不同。异步分支只覆盖计算流已经等待的依赖，不额外排空所有 H2D/通信流。`run_batch` 内可能发起缓存前缀的 P→D KV 传输，它可以与 forward 重叠，详见下方 KV 轨道。

- **交接间隔**：同一个 chunk，下游 forward 开始 − 上游 forward 结束。含 PP 传输、发送前调度和下游排队，不能作为纯 HCCL 时长或带宽分母。
- **本 stage 空档**：该 stage 的 forward 区间并集之外的时间。可能包含通信、CPU 调度、KV 传输或其他工作，不等于设备空闲。
- **stage 汇总**：同一 chunk 在该 stage 各 CP/TP rank 的最早开始到最晚结束。另保留每张 NPU 的明细轨道。stage 包络可能重叠，统计采用区间并集。
- **整体窗口**：本次采集最早的已记录 forward 开始到最晚结束，不包括 HTTP 排队、tokenization 和客户端收首 token，不能直接叫 TTFT。

跨 stage 的交接和各 stage 空档可能重复覆盖，不能相加当总损失。不同 stage 的包络受 rank 间偏差影响，交接差值可能为负；保留原值并标注，绝不强行归零。

## MTP prefill

本分支支持 `--disaggregation-mode prefill` 下的单层 EAGLE MTP（`NEXTN` 由服务端解析为 `EAGLE`）。保留已有的 MTP 参数，所有 P 节点更新同版工具并重启。采集、合并命令不变。无需开启 `SGLANG_ENABLE_PP_SPEC`，该开关属于独立的非 PD 路径。当前不采集 decode、verify、混合 batch、EAGLE3 或多层 EAGLE。

在 `trace_full.json` 中搜索 `MTP_DRAFT_EXTEND`。只有最后一个 PP stage 持有 draft 模型，按 rank 显示独立轨道。事件复用父 forward 的 batch_id、rid 和 chunk 范围，测量 `_draft_extend_for_prefill` 的同流起止，包含输入准备、draft 计算及结果处理。多个请求共享一次 batch 计时。该区间已包含在完整 forward 中，`summary.csv` 不重复计入。用 `chunks.csv` 的 `mtp_draft_ms` 对比末级 draft 耗时与整个 `duration_ms`，无 draft 的行留空。两者相减仍包含调度和其他准备工作。

末级使用同一个事件池槽位的额外两个计时事件，不增加同步。末级缺失 draft 边界或流不一致会标记采集不完整。合并结果的 `mtp_drafts` 统计所有 rank 的有效 draft 区间数。

## 精简时间线

merge 默认生成精简版 `trace.json`，可直接用 Perfetto 打开。完整明细另存为 `trace_full.json`。仅有旧版完整 `trace.json` 或新版 `trace_full.json` 时，可在工具目录用 Python 3.9+ 离线转换。compact 默认在输入文件旁生成 `summary_trace.json`，可用 `--output` 指定其他文件。

```bash
python3 -m pp_chunk_trace.compact /path/to/old-run/trace.json
```

每个 DP 下，PP2 显示 PP0、PP1 两条 NPU forward 轨道。每个 batch 取各 rank 最早开始到最晚结束，含末级 MTP。重叠的包络按边界切开，交叠处同时标出两个 batch，点击查看原始时长。GAP 表示全局 forward 窗口内的 stage 空档，可包含通信和调度。采集不完整的 stage 不推断空档。

同一 DP 下每个有成功发送记录的 rid 占一条 KV 轨道。只取状态为 `finished` 的正时长 Host KV_SEND，同一逻辑范围跨 PP/TP/CP 合并重叠或相接区间，分离的区间保持留白。排队、依赖等待、失败和 dummy 详情见完整版。旧数据未采 KV 时只显示 PP。所有视图共用请求编号和时间原点。

`R2 C5 (16384 tokens)` 表示本次采集按首次出现顺序编号的第 2 个请求、第 5 个已观察到的 chunk。批内有多个请求时会逐个标注。`R2 KV_SEND (115200 tokens)` 表示这个发送分片对应的逻辑 token 数，含可能提前发送的缓存前缀。它不代表各 rank 的物理传输量。新采集需同步 `disaggregation/prefill.py` 和工具以记录分片起点 `token_start`。同一逻辑范围在多个 rank 上同时发送只显示一次，不同分片重叠部分以 `128 + 64 tokens` 逐个显示。点击色块查看 `segments` 下的 `token_start`、`tokens`、`pp_ranks` 和 `ranks`。加号表示同时发送的分片，区间被切开后不要跨色块累加长度。旧记录缺少起点时只能按长度归组，等长且重叠的发送可能合并；缺少长度时显示 `?`。

## P→D KV 发送时间线

在所有 P 节点同步本工具和本分支 `python/sglang/srt/disaggregation/` 下的 `mooncake/conn.py`、`prefill.py`，重启 P 服务。Ascend 复用该 worker。沿用下方 start、finish、merge 命令，无需开启 SGLang 完整 tracing。仅更新工具、服务缺少 `_pp_kv_trace_factory` 时会提示 KV 不可用，原有 forward 兼容性检查不覆盖这个可选钩子。

`kv_trace.json` 可单独打开。`trace_full.json` 也包含相同轨道，便于对齐 NPU forward 和 Host completion。按 R1、R2 等编号搜索，详情含原始 rid、bootstrap room、PP/DP/TP/CP、rank、分片 token 数、该 rank 提交的页数、末片标志、尝试次数和状态。每个 rank 的并发区间自动分轨，轨道编号仅用于排版。同一请求可拆为多个发送分片，页对齐、缓存前缀和提前发送会改变分片边界，不能按序号和 forward chunk 一一配对。

| 区间 | Host 单调时钟边界 |
|---|---|
| KV_HOLD | 创建传输分片到准备入队，本分支在创建前检查 bootstrap 信息 |
| KV_QUEUE | 准备入队到 worker 首次取出 |
| KV_WAIT | 取出到源 KV 和索引依赖就绪，含状态检查 |
| KV_SEND | 依赖就绪到 worker 完成本片目标处理，含各目标传输、末片状态和 aux、通知以及 staging 重试等待 |

CSV 的 `submit_ms` 到 `end_ms` 是完整分片区间，`total_ms` 为其时长。时间相对最早 forward 起点，`uncertainty_ns` 为边界最大校准误差。KV_SEND 是 Host 观察区间，零页末片也可能处理元数据，不能据此计算纯链路带宽或推定 D 已开始 decode。失败、跳过、异常和 dummy 单独标记。跳过提交或 bootstrap 期间被丢弃、从未入队的分片没有 worker 区间。等请求完成后再 finish，仍在排队或发送的分片会触发不完整告警。

排查 QPS 时，固定请求集、并发度和缓存命中情况，对比纯 P 和 PD 的 forward 并集与空档。按 rid 查看各 rank 最晚的末片结束时间，再看 `release_ready` 和 `response_enqueued`。持续增长的 queue_ms 指向发送积压，wait_ms 长时先对齐源 forward，发送结束后仍长时间等待 release_ready 时检查 PP 共识和调度。重叠区间不可直接相加。D 端排队、生成及客户端耗时需另采。

## 请求完成标记

本分支在 PP 分离式 prefill 的结果后处理和 KV 传输共识路径提供埋点。等待 bootstrap 的请求进入传输队列即可出现 `result_processed`，若走 bootstrap 失败或其他提前退出路径，可能没有后两个标记。

在 `trace_full.json` 查看每 rank 的 **Host completion** 轨道。服务端缺少 `_pp_prefill_completion_event` 时没有这些标记，KV 与 forward 仍可独立采集。只有 control start 到 finish 的窗口内才记录，不需要完整 profiler。

| 标记 | 含义 |
|---|---|
| `result_processed` | 最后一个 prefill chunk 的 CPU 后处理已经返回，请求已进入待完成 KV 传输队列；中间 chunk 不记录 |
| `release_ready` | 调度器已收到该请求的 PP 完成共识，仅记录传输队列中共识为 Success 或 Failed 的请求，不含等待 bootstrap 的请求，资源尚未释放 |
| `response_enqueued` | 完成队列即将返回，输出与释放流程已执行，响应已经交给输出路径；**不表示 HTTP 已发完或客户端已收到** |

这些是 Host 单调时钟的观察点，用同一组 Host→参考时钟锚点映射到全局时间轴，保留时钟误差。它们不是额外 NPU event，也不将 CPU 后处理时间冒充设备计算结束。比较同一 rid 的最后一个 NPU forward 结束、`result_processed`、`release_ready` 和 `response_enqueued`，可区分结果后处理与完成确认等待；HTTP 返回到下一条 POST 的间隔仍需客户端时间戳。

完成标记可能晚于最后一个 forward。`summary.csv` 的占比和窗口仍只按 forward 计算，不把这些标记算作计算或扩展占比分母。中途开始采集也可能看到没有对应 forward 的请求标记，不能据此补造缺失的计算区间。

## 安装

把整个目录同步到所有 P 节点，建议放在 SGLang 仓库 `tools/pp_chunk_trace`。在运行服务的同一个 Python 环境中：

```bash
cd /path/to/sglang/tools/pp_chunk_trace
python3 install.py install
python3 install.py status
python3 -m pp_chunk_trace.compat /path/to/sglang
```

安装只在当前 Python 的 site-packages 注册一个有开关的 `.pth` 文件。它引用这个目录的绝对路径，所以安装后不要搬动目录；重装前先卸载旧注册。`--target SITE_PACKAGES` 可显式选择目录。不要仅为这份补丁更换服务的 Python 环境。

安装不自动开启记录。只有 `PP_CHUNK_TRACE_ENABLE=1` 时，Python 子进程启动才注册导入钩子，在 SGLang Scheduler 加载后包装方法。父进程和 spawn 子进程均适用；源码版本不匹配会明确拒绝启用。不要只在部分 PP/CP/TP rank 启用：trace 身份随现有 PP proxy 元数据传递，所有 P rank 必须使用同一补丁和运行编号。

## 单机采集

在启动 P 服务的终端设置，随后执行原启动命令：

```bash
export PP_CHUNK_TRACE_ENABLE=1
export PP_CHUNK_TRACE_RUN_ID=offload-128k-001
export PP_CHUNK_TRACE_DIR=/tmp/pp-chunk-traces
unset PP_CHUNK_TRACE_CLOCK_ADDR

# 执行原有 P 节点启动命令，参数保持不变。
```

服务 ready 后，在同一机器、同一个 Python 环境的另一个终端执行：

```bash
python3 -m pp_chunk_trace.control start \
  --directory /tmp/pp-chunk-traces --run-id offload-128k-001
```

核对 `workers` 等于预期的本地 rank 数，且 `pending`、`errors` 均为空后，再发起要测的请求。启动预热不记录；start 之前的请求不能用于此次完整流水对比。可以在一次采集中运行多个串行或并发请求。

待所有目标请求完成，再执行：

```bash
python3 -m pp_chunk_trace.control finish \
  --directory /tmp/pp-chunk-traces --run-id offload-128k-001
```

finish 等待已记录的 forward 事件完成并写出，补充结束时钟校准。它不会等待在途 KV 全部发完，仍在排队或发送的分片会标记为丢失。若返回非零、`pending` 或 `errors` 非空，保留日志并按不完整采集处理。不要先强杀进程再 finish。每次进程运行只支持一个 start/finish 窗口；下一轮重启服务并换 RUN_ID，避免拼入旧数据。

## 双机/多机采集

跨机器使用一台参考时钟服务。先在各 P 节点可访问的机器上运行，`REF_IP` 换成该机器的实际 IP：

```bash
python3 -m pp_chunk_trace.clocks serve --host REF_IP --port 29681
```

所有参与同一次流水的 P 节点统一设置：

```bash
export PP_CHUNK_TRACE_ENABLE=1
export PP_CHUNK_TRACE_RUN_ID=baseline-128k-001
export PP_CHUNK_TRACE_DIR=/tmp/pp-chunk-traces
export PP_CHUNK_TRACE_CLOCK_ADDR=REF_IP:29681

# 各节点执行各自原有的 P 服务启动命令。
```

服务就绪后，**每台 P 机器分别执行一次 control start**，都返回成功后发请求；请求完成后，每台分别执行 control finish。参考时钟服务在所有节点 finish 完成前保持运行。它重启会改变 clock_id，合并器会拒绝混合。

参考服务只交换有长度限制的时间采样 JSON，不接收模型输入；部署在可信的实验网络。协议没有认证，不能放到公网。所有校准使用单调时钟，不依赖机器显示的日期或 NTP 墙钟一致。

每张 NPU 用独立空 stream 的事件建立 device→Host 锚点；Host 通过多次往返取最小 RTT 样本映射到参考机器。保留校准误差和起止锚点，离线做线性映射。每个 chunk 不进行时钟网络交互、barrier 或 synchronize。若误差大于交接间隔，CSV 标 `uncertain`；该结果不能用来判断微秒级网络性能。长时间漂移及网络非对称无法由此完全消除。

## 汇集与转换

将各机器的对应 RUN_ID 目录拷贝到一个本地目录，保留各文件名即可，不要求共享盘。例如：

```text
collected/baseline/node0/*.jsonl
collected/baseline/node1/*.jsonl
```

在任意有 Python 3.9+ 的机器上运行（转换不需要 torch、NPU 或 SGLang）：

```bash
cd /path/to/sglang/tools/pp_chunk_trace
python3 -m pp_chunk_trace.merge /path/to/collected/baseline \
  --output /path/to/baseline-timeline
```

基线与卸载实验分别合并，不把两次独立实验的起止直接相减。若输入目录包含多个 RUN_ID，需要用 `--run-id baseline-128k-001` 选择。

输出：

| 文件 | 内容 |
|---|---|
| `trace_full.json` | PP stage、单卡 forward、MTP、Host 完成标记、KV 详情和交接箭头 |
| `trace.json` | 默认精简版，每 stage 的 forward 与空档，每请求一条 KV 发送轨道 |
| `kv_trace.json` | 独立 P→D KV 轨道，与主时间线共用时钟和请求编号 |
| `kv_sends.csv` | 每 rank、每请求、每发送分片一行，含各边界和分段耗时 |
| `summary.csv` | 公共窗口、forward 并集、forward 外占比、填充/排空和中间空档 |
| `chunks.csv` | 每个 rank 的 forward 起止、耗时、逻辑 token 数和 mtp_draft_ms |
| `handoffs.csv` | 每次跨 stage 交接差值、时钟误差及完整性标记 |
| `completions.csv` | 每 rank、每请求的 Host 完成标记、相对时间和时钟误差；旧服务端为空表 |
| `warnings.json` | 缺 rank、缺 stage、截断、错误、时钟不确定性等 |

用 Chrome tracing 或 Perfetto 打开 `trace_full.json`。纵轴按 `DP lane / PP rank` 分组，默认汇总轨道显示 `R2 C5 (16384 tokens)`；展开看各 CP/TP rank。横轴是统一相对时间。事件详情有原始 rid、token 范围、attempt 和 batch_id，不保存 prompt 内容。chunk 序号来自该请求真实调度过的 token 范围，不用固定 chunk size 除法猜测；重试同一范围保留序号并增加 attempt。

token 数表示 CP 切分前、该 attention-DP 请求组的真实逻辑 chunk 大小。CP4 的四张 NPU 都会标同一 chunk 的 16384 tokens，这不表示每张卡都独立处理了 16384 个有效 token，不能跨 CP/TP 行累加 token 数。

一次 forward 若打包多个请求，只画一个执行条，并列所有请求片段；统计不重复加算。可见的 stage 包络与每设备条是两套视图，不应再求和。

## 开销与故障边界

默认每 rank 预分配 128 个 forward 槽位，每槽 2 个计时事件，MTP 末级每槽 4 个。可以在启动前用 `PP_CHUNK_TRACE_MAX_PENDING=256` 调整；容量用完时丢记录并在 finish 标出，不阻塞模型等待空槽。记录线程只在 end event 完成后读取设备时间并写本地 JSONL；事件未完成不复用。Host 完成标记和 KV 记录共用一个独立于 forward 的有界队列，容量为 `PP_CHUNK_TRACE_MAX_PENDING × 8`，不等待未完成的 forward 事件；排满时丢弃并在 finish 标记采集不完整，不阻塞生产线程。Host 标记只入队，由记录线程写盘，不增加设备同步或逐条日志。

主执行路径每次 forward 新增两个 event record，MTP 末级另加两个、CPU 元数据快照和小型 PP 消息头，没有新增 collective、逐 chunk wait/synchronize、trace 专用全流排空或逐条打印。记录仍有实际开销，是否可接受需要在 NPU 上对照同负载不开/开补丁；CPU 检查不能证明开销百分比。

异步设备错误可能使部分记录没有结束；不会用 Host 观察时间补造设备完成时间。收到 finish 后不再接纳新的记录，但推理服务可继续运行。强杀进程可能丢失尚未写出的尾部，合并器明确提示没有 session_end；不完整 stage 不输出气泡占比，避免把丢记录画成真实空档。clock 校准失败不降级到另一时钟域假装对齐。不同 rank 的 RUN_ID 或 chunk 身份不匹配会明确拒绝继续该记录路径，因此务必在全部 P rank 一致启用。

本版不细分层内 H2D/算子气泡，不测纯 PP 链路带宽，不单独统计请求控制消息，也不重排生产 stream。要解释某个空档的根因，结合一份短 profiler；该补丁首先回答“哪一个 stage、哪一个 chunk、哪里出现交接和空档”。

## 关闭与卸载

```bash
# 下次启动服务不启用；已运行进程需重启才还原包装。
unset PP_CHUNK_TRACE_ENABLE

cd /path/to/sglang/tools/pp_chunk_trace
python3 install.py uninstall
python3 install.py status
```

卸载只移除本工具拥有的 `.pth` 注册，不改服务源码、其他补丁、已保存的 trace 或测试目录。

## CPU 检查

```bash
cd /path/to/sglang/tools/pp_chunk_trace
python3 -B -m unittest discover -s tests -v
```

覆盖独立时钟/协议、安装和子进程导入、PP 身份传播、异步事件采集和离线合并。实际 NPU 的事件计时、跨机校准误差、forward 时长与 profiler 一致性、以及 TTFT 扰动仍需服务器实测。
