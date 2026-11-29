# RollInfer 架构设计文档

## 1. 设计宗旨与目标模型

- **核心宗旨**：专为 RL / Agentic 后训练设计的推理引擎。在部署形态上解耦控制面与 GPU 数据面（以异步训推分离为主、兼容共置切换），在执行内核与协议层与训练侧（SparRL）深度协同。
- **目标模型**：
  1. **Dory1.0-4B**（NVIDIA，4B Dense，nGPT + SWA/Full 混合注意力，`per_loop` / `last_loop` 循环缓存）
  2. **Inkling 2 Mini**（Thinking Machines，26.4B 稀疏 MoE，SWA/Full + ShortConv + Block AttnRes，3 轮循环核心与跨轮门控消息传递）

## 2. 宏观架构总览（三大核心组件）

```text
SparRL (Controller / Rollout Workers / Learner)
        │  TITO 请求 / 权重同步控制 / 运维配置
        ▼
┌──────────────────────────────────────────────────────────┐
│  组件一：RolloutGateway（控制面与路由网关 · CPU 独立进程）  │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  组件二：RolloutEngineCore（轨迹调度与循环状态引擎）        │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  组件三：LoopModelRunner（确定性循环执行后端 · GPU Worker） │
└──────────────────────────────────────────────────────────┘
```

| 组件 | 定位 | 核心职责（宏观） | 设计状态 |
|---|---|---|---|
| **组件一：`RolloutGateway`** | 控制面与路由网关（CPU 独立进程） | TITO 协议接入、多轮/同组前缀亲和路由、门口优先级等待队列、全池同步换权与健康探活 | `已对齐` |
| **组件二：`RolloutEngineCore`** | 轨迹调度与循环状态引擎 | Staleness/组感知调度、显式 Partial Rollout、分段前缀树与混合状态池、双流异步重叠 | `已对齐（见第 6 节）` |
| **组件三：`LoopModelRunner`** | 确定性循环执行后端（GPU Worker） | 三段式 Loop 执行与分段 CUDA Graph、Bitwise 确定性归约、存储/计算精度解耦、自研 Loop/MoE 关键算子、原地热更与 VMM 休眠 | `已对齐` |

---

## 3. 组件一：`RolloutGateway` 详细设计

### 3.1 核心定位与相对 SGLang 的改进

SGLang 的前端控制面分散在 `sgl-router`（不支持权重更新/暂停 RPC）、`TokenizerManager`（写死 `dp_size == 1` 且混杂大量文本编解码）和 `DataParallelController` 三层。`RollInfer` 将其收口为一个独立的 CPU 控制面进程 `RolloutGateway`，直接统管下面所有独立的推理引擎进程（每个引擎进程即一个“副本”，可运行在 1 张卡或 TP 多卡上）：

- **数据与控制双通道分离**：Gateway 与每个引擎副本之间建两条独立 ZMQ 通道——**Data 通道**跑高频 Token 推理请求与结果，**Control 通道**跑暂停、换权、休眠、探活，不在数据流里塞屏障补丁。
- **单一权威状态机**：每个副本的状态由 Gateway 统一维护（`STARTING → READY ⇄ PAUSING → UPDATING_WEIGHTS → READY`，共置模式支持 `SLEEPING ↔ WAKING`，故障转 `UNHEALTHY`）。一旦进入暂停/换权，路由器瞬间停止派发新请求。
- **内外接口**：对内（Gateway ↔ EngineCore）用 **ZMQ（单机 IPC / 跨机 TCP）+ `msgspec` 二进制帧**；对外（SparRL ↔ Gateway）同时支持**异步 HTTP** 和**同进程 Python 异步直连**（方便单机调试与共置零开销调用）。

### 3.2 四大子模块与运行规则

1. **TITO 协议接入层**
   - 直接收发 Token ID，不在推理热路径做字符串编解码。
   - **请求核心字段**：`req_id`、`rollout_id`（同一多轮任务不变，或 `n > 1` 时传 `rollout_ids` 列表）、`parent_rollout_id`（可选，多轮/树分支指定父轨迹）、`group_id`（GRPO 同组标识）、`rollout_start_ts`（整条轨迹最早启动时间戳）、`token_ids`、`n`（单次 Prefill 原生原子分叉数，默认 `1`）、`sampling_params`、`loop_budget`（循环次数，如 Dory 1/2/4 轮）、`return_routing_trace`（是否返回 MoE 路由记录）。
   - **响应核心字段**：`output_token_ids`、`sampling_logprobs`、`token_versions`（记录每个生成片段对应的权重版本号）、`finish_reason`（`STOP` / `LENGTH` / `PREEMPTED` / `ABORTED` / `ERROR`）、可选 `routing_trace`（单次 `n = G` 响应内对共享前缀的 `topk_ids` 去重回传；跨轮、跨副本的完整训练树拼装统一留在 `SparRL` 的 Rollout Store，Gateway 不持有已完成轨迹状态）。

2. **门口优先级等待队列（已定方案 B）**
   - 当下面所有引擎副本都塞满（KV 使用率或队列长度达到上限）时，Gateway 不直接拒掉，而是把新请求暂存在门口的轻量优先级队列中。
   - **排序规则**：按 `rollout_start_ts` 从小到大排序——**已经运行多轮的老任务排最前面插队进引擎，刚启动的新任务排后面**；超过总排队上限或超时才向调用方返回 `BUSY` / 超时错误。

3. **RL + Loop 感知路由器**
   - 每个副本定期上报负载快照（正在跑的请求数、排队数、KV 使用率、当前 `policy_version`、最新 `last_step_id`），Gateway 在本地用乐观计数 `LoadBudget` 扣减，避免多条并发瞬间打爆同一张卡。
   - **路由三级规则**：
     1. **多轮与父分支粘性**：同一 `rollout_id` 的后续轮次或指定了 `parent_rollout_id` 的开分支请求，优先回到持有对应前缀 KV 与 `ShortConv` 边界状态的副本；老轨迹享有更高的副本准入水位，仅当原副本明显过载（参考 SGLang `balanced` 策略）或故障时才迁移。
     2. **冷前缀预占与 `n = G` 整包派发**：带 `n = G` 的同组请求整包路由给单个副本做一次 Prefill + 末尾原子分叉；独立并发到达的同 `group_id` 请求沿用 SGLang `PendingPrefixes`（带 `TTL` 与 `max_followers` 上限）尽量聚到同一副本。
     3. **版本与循环次数防污染**：预占/缓存索引键为 **`(policy_version, loop_budget, prefix_hash)`**，权重升级后或不同 `loop_budget` 的请求绝不会互相误命中。

4. **全池同步换权与健康探活（已定方案 A）**
   - **换权流程（全池一起停、一起换）**：
     1. 训练侧发起权重更新 → Gateway 锁定新流量派发（新请求进入门口优先级队列）；
     2. 通过 Control 通道向所有健康副本广播 `PAUSE(mode=preempt_return)` → 引擎在当前 1-token 步边界停下，释放本地状态并将半成品轨迹连同 `PREEMPTED` 退回上游；
     3. 协调数据面拉取新权重（分离态走两级分发/NCCL/RDMA，共置态走 CUDA IPC）；
     4. 全部完成后推进全局版本号 `v → v+1`，清空旧版本的预占前缀表，广播 `RESUME(version=v+1)` 恢复服务。
     - 注：副本注册表仍按**单个副本独立记录 `policy_version`**，为后续按需扩展分批滚动换权保留接口。
   - **共置休眠协同**：提供 `SLEEP(tags=[kv_cache, weights])` 与两阶段唤醒 `WAKE(weights) → SYNC_WEIGHTS → WAKE(kv_cache)` 控制流。
   - **健康探活与故障隔离**：定时检查心跳 + `last_step_id` 步进进度（防 GPU 算子/通信假死）；单个副本异常时立即标为 `UNHEALTHY` 从路由表摘除，仅对落在该副本的在途请求返回可重试错误，不中断其余健康副本。

---

## 4. 组件二：`RolloutEngineCore` 详细设计

### 4.1 内部 3 块核心分工

1. **轨迹调度器（Staleness & Loop 感知）**
   - 维护本地 `waiting_queue` 与 `running_batch`，沿用 SGLang 双流 Overlap 掩盖 CPU 调度开销。
   - **排序规则**：按 `rollout_start_ts` 优先推进老轨迹，同 `group_id` 共享前缀的请求尽量贴近入批。
   - **异构循环轮次混跑 + 轮次早退（已定方案 A）**：同一 GPU batch 内允许混跑不同 `loop_budget` 的请求（如 Dory 同时跑 2 轮和 4 轮）；每跑完一轮循环核心，已达标请求的隐藏状态立刻摘出送往 Output 层，剩余活跃子集继续进入下一轮，避免长尾高轮次请求独占 GPU 步次。
   - **原子分叉与边界短段重算**：Milestone 1 采用“普通 1D Prefill + 末尾原子分叉”（带 `n = G` 的请求 Prefill 完后一步展开为 `G` 条活跃 Decode 轨迹）；遇到 KV 全命中但缺末位 `logits` 或 `ShortConv` 中间 `split` 缺边界快照时，自动调度 1-token 或 `[最近上游快照 .. 分叉点]` 短段重算。全冷多后缀合并的 **Tree Prefill** 列为 Phase 2 优化项，不进入 Milestone 1。

2. **Loop + RL 原生状态池与改进版 RadixAttention（核心创新点）**
   - **原生三维状态寻址**：抛弃 vLLM/SGLang 拍平一维假层号的补丁，按 `(physical_layer, pass_idx, state_kind)` 统一托管 Full KV、SWA KV 与 Inkling 2 Mini 的 ShortConv 状态，同时兼容 Dory 的 `per_loop` 与 `last_loop`（同轮覆写、历史只读末轮）语义。
   - **无额外导出缓冲的随槽伴随表**：单条分支结束或 `PREEMPTED` 停步后当场通过 Data ZMQ 推回结果并立刻释放独占 GPU 页；引擎本地仅保留仍驻留在前缀树中的共享 KV 槽位对应的 `topk_ids` 表，供后续命中直接读回，随 KV 页驱逐原地覆写。
   - **面向 RL + Loop 的 RadixAttention 改造（目标按论文级贡献深挖）**：
     - 前缀树节点原生携带 `(policy_version, loop_budget)` 语义，解决“换权重整树清零浪费 / 跨版本复用数值漂移”和“不同循环深度共享前 $k$ 轮前缀”等传统推理 RadixCache 未覆盖的问题（完整设计见第 6 节）。

3. **暂停与状态交接器（已定方案 B 为 RL 默认）**
   - 接口同时支持 `preempt_return` 与 `retract_resume`，**RL 场景默认 `preempt_return`（显式 Partial Rollout）**：
     - 收到 Gateway `PAUSE` 后，在当前 1-token step 边界停步，记录已生成 token 的 `policy_version` 片段与采样 `logprobs`；
     - 立刻释放本地 KV / ShortConv 槽位，将半成品连同 `finish_reason=PREEMPTED` 打包退回上游，由 `SparRL` 决定丢弃（过老）或拼回前缀重新发回续写，确保引擎换权后零残留状态。

---

## 5. 组件三：`LoopModelRunner` 详细设计

### 5.1 内部 4 块核心职责

1. **三段式 Loop 执行骨架与分段 CUDA Graph（已定方案 A）**
   - 将前向显式拆为 **`Prelude（前导层）→ Core（循环核心层）→ Coda（收尾层）`** 三段。
   - 配合组件二的同批异构轮次早退：每轮 Core 结束后，已达标请求的隐藏状态直接写出到输出缓冲，剩余活跃请求紧缩（compact）后继续下一轮循环，最后全部汇合进入 Coda 出 logits 与采样；Inkling 2 Mini 同时在此层处理每轮间的 `AttnRes` + `MessageController` 跨轮消息传递。
   - **CUDA Graph 策略**：按 **`Prelude 图` + `单轮 Core 图（按常见 batch 档位捕获）` + `Coda 图`** 三段分段捕获，兼顾 Decode 加速与中途 batch 缩减；由于 6.3.1 的 Decode 保持每条分支线性的“前序全满页 + 私有尾页”页表，分段 CUDA Graph 不受前缀树分叉影响；工程落地先跑通 Eager 校验数值对齐，再接入分段录图。

2. **RL 确定性执行契约与存储/计算精度分离**
   - 提供可切换的确定性对齐模式：固定 Prefill / Decode 与训练侧的 Attention split-KV 切分与 Sliding Window 块边界；MoE 专家输出按固定顺序在 FP32 下加权累加。
   - 支持低精度存储（MXFP8 / NVFP4）+ BF16 反量化计算分离，与 `SparRL` 训练侧的对称伪量化保持一致。

3. **分层算子路线（已定方案 A）**
   - **通用重算子借力**：Attention 复用可控分块边界的成熟后端（FlashInfer / FlashAttention），并保留可控归约树的 Triton 对照核用于 Bitwise 校验；推理侧 Phase 2 如接入全冷 Tree Prefill，将按推理分页 KV 写入契约单独适配，不与 `SparRL` 训练算子强耦合。
   - **核心差异化算子自研（Triton / CUDA）**：Dory 的 `justnorm + slerp` 融合核、循环早退的活跃行 compact/scatter 核、MXFP8/NVFP4 反量化到 BF16 计算核、基于已有 `grouped_gemm.py` 扩展的确定性 MoE 合并核，以及面向 `Inkling 2 Mini` 树形执行（`SparRL` 训练与推理 Phase 2）的树感知 `ShortConv` 父段拼窗核（每段首 `k - 1` 位置读父段末 `k - 1` 状态，训练反传 `scatter_add` 回父段）。

4. **RL 副产品采集、原地热更新与共置休眠**
   - 单次前向同步输出精确采样 `logprob`，开启开关时按 `(physical_layer, pass_idx)` 记录 MoE 路由 `topk_ids` 供训练侧 Router Replay。
   - 权重热更新严格采用原地覆写（不重新分配显存以保住 CUDA Graph 地址），并原地刷新派生缓冲（如 Inkling 2 Mini 的堆叠控制器权重）；共置模式通过 CUDA VMM（`torch_memory_saver`）按 `kv_cache` / `weights` 分标签卸载与两阶段唤醒。

---

## 6. 核心专题：训推共用的分段前缀树与定长状态页

### 6.1 问题定位与核心设计选择

原始 RadixAttention 动态维护跨请求、跨前向调用的 token 前缀与物理 KV 映射，并通过引用计数保护正在运行中的请求。将其直接用于异步 RL 后训练与动态 Loop 架构时，仍存在五项局限：
1. **版本演化管理粒度粗**：换权虽可通过整树清空、版本命名空间/独立根或延迟失效处理，但树结构本身未区分“物理 KV 的生产权重版本”与“轨迹采样的行为策略版本”，缺乏细粒度的受影响前缀重算刷新机制；
2. **缓存截断易改变实际执行分块**：树节点逻辑 `split`、物理 KV 分页与 Attention 算子的 `split-KV`/分块归约是三个独立边界——逻辑切树本身不改变浮点结果，但任意位置命中截断会改变后缀 Prefill 起点、实际分块、精度或归约顺序，进而引入训推数值偏差；
3. **淘汰策略不感知工具等待空窗与组采样进度**：引用计数仅保护正在引擎内运行的请求，Agent 在外部环境等待工具返回期间引用归零易被局部访问策略误驱逐，且无法感知 GRPO 同组采样的整体生命周期；
4. **重放元数据需显式按轮次捕获**：仅凭 KV 无法反推未记录的专家路由；现有按静态层号建表的捕获缓存虽可在命中时返回路由，但未展开独立路由的 Loop 轮次维度；
5. **静态展开难以覆盖动态与跨轮混合读取**：固定轮数虽可展开为静态访问号（如 Inkling 2 Mini 按访问分别管理 KV 与卷积状态），但运行期动态 `loop_budget` 缩放及跨轮混合读取（如同时读取前序轮稀疏 KV 与本轮窗口 KV，或 Dory 显式定义的 `last_loop` 规则）需要原生 `(physical_layer, pass_idx)` 寻址与模型读取规则解耦。

**核心设计选择**：用**同一棵“分段前缀树 + 定长状态页”**衔接推理端（`RollInfer`）与训练端（`SparRL`）。一次前缀计算可对应多次独立采样，GPU 共享前缀算力，训练端精确保留每次采样的轨迹归属与奖励映射，并明确定义任意分叉点续算、重算或反传所需的状态条件。

### 6.2 数据结构：通用 MVP 底座 + 按需扩展槽

1. **逻辑层（分段前缀树）**
   - 每个节点表示一段连续**已完成**的 token 区间，维护父子关系及该区间到物理页切片 `(page_id, page_offset, valid_len)` 的映射；`split` 仅切分逻辑区间与切片视图，不搬动已写入的物理页。
   - **版本与采样记录分离**：物理状态页单独记录其生产权重版本 `kv_policy_version`；节点上按每条轨迹的每次采样动作分别挂载 `(rollout_id, behavior_policy_version, old_logprob, loss_mask)`，支持同一逻辑前缀关联多条 rollout 与多个行为策略版本。

2. **物理层（MVP 通用底座）**
   - 显存按固定容量 $P$（单位：每页容纳的 token 数）划分为定长状态页。MVP 底座仅分配标准 Transformer 的 KV 页张量；未启用的扩展槽不分配对应状态张量（树节点、页表、引用计数、版本与采样记录等控制元数据仍保留常规管理开销）。

3. **按需扩展槽与重算边界（未启用时为空）**
   - **分叉边界状态槽与重算条件**：仅在模型含 `ShortConv` / `Mamba` 时启用，默认在节点末尾保存定长边界状态（对于 `Inkling 2 Mini` 这类循环内每层双卷积模型，按 `(physical_layer, pass_idx, attn/mlp)` 分别索引）。若事后将已有长段从中间 `split` 分叉且切分点无快照，需从最近的上游检查点重算至该边界；即便纯 Attention 模型 KV 全命中，若需从分叉处重新独立采样下一 token，仍需持有该处预测下一 token 的 `logits`/末端隐藏态，或重算末尾 1 个 token。
   - **滑动窗口视图**：仅作用于模型中对应的 SWA 层子池及当前分支，按窗口宽度 $W$ 限制向上防驱逐锁定的页范围（混合模型中的全局注意力层及停留在更早位置的其他分支各自维护独立保留范围；前向计算仍靠算子内精确到 token 的滑窗 mask 截断）。
   - **Loop 完成态与轮内检查点分离**：已完成 token 按 `(physical_layer, pass_idx)` 组织状态页，并根据模型明确定义的规则读取（如逐轮独立读取、跨轮混合读取，或 Dory 专有的 `last_loop` 末轮读取），**树内不常驻保存中间隐藏层激活**；轮内检查点独立置于调度器暂停暂存区，仅在同一个未完成 token 循环中途被挂起时临时保存并在出词后即刻释放（由于 4.1.3 采用 1-token 步边界暂停，该暂存区仅预留给未来大 chunk Prefill 轮内抢占，MVP 阶段不实现）。
   - **训练重放槽**：开启 MoE Router Replay 时，首次前向捕获并按 `(token_pos, moe_layer, pass_idx)` 绑定缓存 `topk_ids`，后续缓存命中可直接返回；训练重放时仅固定专家选择索引，门控权重仍由当前训练端 router 计算。

### 6.3 推理与训练全链路运行机制

1. **推理期：已完成 Token 边界分叉（同池整页共享 + 尾页按需复制）**
   - 在各分支共享同一物理缓存池（同一引擎副本内）的前提下，前序填满的**整页**由所有子分支直接共享物理页 ID（引用计数递增）；
   - 对末尾不满一页的 `L % P` 个**尾页** token：采用**写时复制（Copy-on-Write）**时，各子分支先只读共享原尾页，首次追加写入时再分配私有页拷贝前缀续写；若分叉当下已知所有子分支立即并发写入（如标准 GRPO 同批展开），则直接执行分叉时立即复制，并同步复制分叉边界的卷积/SSM 状态（若有）；
   - 每条分支的页表保持“前序全满页 + 仅末页未满”，直接兼容现成 PagedAttention。注：两端页长与页内偏移相同本身不足以保证逐位一致，仍需配合组件三统一实际执行的 Q/KV 分块、`split-KV` 粒度、计算精度与归约顺序。

2. **RL 生命周期与物理/元数据解耦管理**
   - 保护机制依靠显式引用计数或租约锁，可选配合保留策略降低外部工具等待期间被驱逐的概率，`rollout_start_ts` 用于调度与驱逐优先级排序；
   - **物理页与轨迹记录生命周期分离**：在 `RollInfer` 内，单条分支生成结束或 `PREEMPTED` 停步时即刻经 Data ZMQ 推回 `output_token_ids`、`old_logprob` 与本段 `topk_ids` 并释放独占 GPU KV 页，本地仅随驻留的共享 KV 槽位保留 `topk_ids` 伴随表（随 KV 页驱逐原地覆写，不额外设导出暂存区）；跨轮、跨副本的逻辑树拼装与元数据留存统一由 `SparRL` 的 Rollout Store 托管至 Learner 消费完毕；
   - 权重升级后的前缀“刷新”必须在新权重下重新计算受影响前缀的物理状态，仅更新版本标签无效。

3. **训练期：整段前缀去重前向与多通路树形反传**
   - **当前权重下的去重树形前向（已定方案 A）**：`SparRL` 共享该分段前缀树拓扑，Learner 在**当前训练权重**下建立可微计算图，并对整个逻辑公共前缀（含尾页的 `L % P` 个公共 token，通过变长段或部分块掩码去重，而非复制到各子分支重复执行）只计算一次前向；接受分叉点跨块合并带来的极小浮点归约差异，将严格 Bitwise 校验限定在整页对齐或单链对照下。MVP 阶段按同一 `loop_budget` 分组构树，避免异构循环轮次混入同一棵反传树。
   - **位置编码与掩码约束**：RoPE 采用原轨迹的 `position_ids`（普通一维情形为祖先段 token 总数加段内偏移，而非压缩树的节点层数）；Tree Attention 掩码同时约束祖先链可见性、本段内截至当前位置的因果关系、部分块边界以及模型自身的滑窗或稀疏规则（SWA 严格按 `祖先可见 ∧ (position_ids[q] - position_ids[k] < W)` 判窗，而非打包张量的物理下标差）；`ShortConv` 跨段采用父段末 `k - 1` 位置拼窗并在反传时 `scatter_add` 累加回父段；
   - **组优势映射与多通路反传**：标准 GRPO 优势先按同一训练组的完整奖励集合计算，各节点再按关联采样各自的 `(old_logprob, advantage, loss_mask, norm_weight)` 计算策略损失并汇总梯度；反传时，子分支可通过 Attention 的 `dK/dV`、分叉处预测下一 token 的父段末位 `logits`，以及 `ShortConv`/`SSM` 跨段边界状态向父节点回传梯度。同一份共享前向中已汇齐梯度的每个逻辑调用仅反传一次（消除跨分支重复反传；共享权重的多轮 Loop 在单次前向中执行的各轮仍有各自的反传贡献并累加权重梯度）。
