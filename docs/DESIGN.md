# 架构设计文档（DESIGN）

## 1. 业务背景与数值对齐目标

在稀土（如 Nd/Pr/La/Ce）多级混合澄清槽萃取分离产线中，PLC 采集卡按分片异步上报各萃取级的摩尔酸度、配分比、反萃率、相分离时间与界面浊度。现场控制模型需要根据级间残差持续微调各级有机相相比（O/A）与反萃酸流量，但在真实分布式采样链路中存在五类典型数值与状态风险：

1. **批处理形态差异引发漂移**：在线单条流、小微批、大合批、乱序重传及多分片并行归约若直接叠加浮点数，因浮点加法不满足结合律会产生级联误差。
2. **高基线偏移与退化统计桶**：当酸度或配分比带高背景偏置（如 `10^8 + delta`）时，直接求平方均值易产生严重有效位抵消；洗槽或空级导致方差为零或有效样本数为零时，易引发除零或 `NaN`。
3. **非活跃槽位泄漏**：处于洗槽、空置、传感器故障或微批补齐（padding）状态的样本若混入均值或梯度累积，会直接污染控制参数。
4. **第三相乳化极端得分溢出**：萃取槽发生乳化或界面污物突增时，异常评分跨越多个数量级，朴素指数归一化极易发生上溢（`OverflowError`/`inf`）或全下溢（`0/0`）。
5. **跨版本状态串扰与并发竞争**：规则参数换版、迟到分片撤回或并发写入检查点若缺乏乐观锁和缓冲区隔离，会导致旧版本微批梯度混入新版本参数更新。

## 2. 模块 DAG 分层与公开门面约束

7 个业务子包按严格 DAG 分层组织，任何子包只允许依赖更低层子包的 `contracts.py` 或 `service.py` 公开接口，零循环依赖、零公共杂项模块：

```text
Layer 0: mixer_stage_intake         (因果水位截断、洗槽/空级/填充掩码、规范排序去重)
            │
            ▼
Layer 1: acid_molar_align           (锚点中心化矩统计、高基线抗抵消、零方差/空桶保护)
            │
            ▼
Layer 2: cascade_shard_sum          (10**9 缩放定点整数归约、多分片合并、有界迟到撤回)
            │
            ├───────────────────────┐
            ▼                       ▼
Layer 3: emulsion_drift_gate     organic_ratio_step
         (乳化检测/平移指数归一/隔离)  (微批梯度累积/范数限幅/换版隔离)
            │                       │
            └───────────┬───────────┘
                        ▼
Layer 4: extract_ckpt_store         (SQLite WAL 规则版本库/幂等提交/乐观锁检查点回滚)
                        │
                        ▼
Layer 5: strip_order_probe          (五态数值对拍验证 + tracemalloc O(N) 基准)
```

顶层 `pipeline.py` 负责协调 7 个子包并维护线程安全的规则版本传播；当调用 `activate_rule_bundle()` 或 `rollback_version()` 时，新的 `rule_version` 原子同步至 `mixer_stage_intake`、`acid_molar_align`、`emulsion_drift_gate`、`cascade_shard_sum` 与 `organic_ratio_step`，同时清空未刷盘的旧版本微批梯度缓冲区。

## 3. 核心数值设计

### 3.1 `10**9` 定点整数分片归约

`cascade_shard_sum` 使用 `Decimal` 配合半偶数舍入将每条活跃特征确定性量化为 `10**9` 缩放整数。由于 Python 任意精度整数加法严格满足交换律和结合律且无上溢风险，逐条、微批、合批、乱序和多分片树形合并最终得到逐位一致的整型累加状态与 SHA-256 摘要，并支持对已提交迟到分片执行精确整数减法撤回。

### 3.2 有界流式内存模型

`CascadeShardSumService` 按萃取级号聚合状态，空间复杂度仅与萃取级数量 `S` 成正比；用于支持迟到撤回的批次增量保存在长度上限为 `max_retract_history` 的双端队列环中，超出窗口的早期增量自动淘汰（完整审计仍由 SQLite `stage_commits` 持久化），确保长时间流式运行内存保持有界而非随批次数二次增长。

### 3.3 SQLite WAL 事务与乐观锁

`extract_ckpt_store` 启用 `PRAGMA journal_mode=WAL` 与 `isolation_level=None`，所有写路径显式执行 `BEGIN IMMEDIATE`：
- 幂等写入：先查 `stage_commits(batch_key)`，重复重放直接返回既有提交回执，不重复累加。
- 乐观锁检查：校验调用方携带的 `expected_revision` 与 `cascade_checkpoints` 当前最大修订号一致后才递增落盘，冲突时抛出 `OptimisticLockError` 并回滚。

## 4. 二期演进挂钩设计

1. **动态异构微批拼包对齐**：可在 `mixer_stage_intake` 中扩展按级采样周期权重自适应切分微批的打包器，下游 `cascade_shard_sum` 的定点可加性天然保证任意拼包结果一致。
2. **双版本灰度影子回滚隔离**：可在 `RareStripPipeline` 中挂载并行影子 `CascadeShardSumService` + `OrganicRatioStepService` 实例，共享只读输入流，仅在通过偏差阈值校验后切换主版本。
3. **自适应离群分片降权与增量对账快照（已落地）**：`EmulsionDriftGateService` 在硬隔离之外新增按阶段独立的连续平滑降权曲线 `smooth_attenuation`（浊度/分相时间/严重度对数三条带取最小值，`smoothstep`/`linear` 可选），产出 `EmulsionGateDecision.control_weights`（绝对 `[0,1]` 权重，**不做跨阶段归一化**）；`OrganicRatioStepService.flush_step(control_weights=...)` 用同一权重同时缩放 O/A 与酸流步进，极端浊度/硬隔离级权重为 `0`，相邻级凭自身读数 Full authority 独立调节；零梯度稳态槽显式 `held_stages` 保持设定。`RareStripPipeline.submit_segment(..., shard_count, concurrent)` 与 HTTP `shard_count/concurrent_shards` 提供"整批 vs 并发拆批"的同段等价入口：分片经纯函数 `reduce_features` 并发归约、`merge_shard_deltas` 整数合并、单次闸门裁决、单次步进，配合步进服务内部 RLock 保证并发一致。未刷盘微批窗口（定点梯度和/计数/批次数）随每个检查点写入 `cascade_checkpoints.pending_json`，重开管线时 `restore_pending_state` 精确恢复，使预警期中断续跑与连续运行逐位一致；`tests/test_emulsion_warning_requirements.py` 与 `python -m rare_strip_accum warning-replay` 固化上述不变量。
4. **增量对账快照**：后续可在当前 `pending_json` 基础上增加窗口级差异摘要与增量检查点校验，进一步降低全量检查点序列化开销。
