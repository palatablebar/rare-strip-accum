# 接口与不变量规格说明（SPEC）

## 1. 数据契约规格

### 1.1 级间采样记录（`StageSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 采样全局唯一编号，用于批内规范去重 |
| `stage_id` | `int` | 混合澄清槽萃取级编号（`>= 0`） |
| `shard_id` | `str` | 上报分片编号（如 `shard-0`） |
| `sample_ts_ms` | `int` | 采样事件时间戳（毫秒） |
| `molar_acidity` | `float` | 级间水相摩尔酸度（mol/L） |
| `strip_rate` | `float` | 反萃率（合法区间 `[0.0, 1.0]`） |
| `partition_ratio` | `float` | 稀土配分比 |
| `oa_ratio` | `float` | 采样时刻有机相/水相体积比（O/A） |
| `phase_sep_sec` | `float` | 分相澄清时间（秒） |
| `turbidity_ntu` | `float` | 界面浊度（NTU） |
| `status` | `StageStatus` | `active` / `washing` / `idle` / `padding` / `sensor_fault` |
| `is_padding` | `bool` | 是否为微批补齐占位记录 |

### 1.2 持久化表结构（SQLite WAL）

- `extract_rules`：存储多版本规则包（`rule_version` 主键、`is_active` 激活标志及四段 JSON 规则）。
- `stage_commits`：存储批次提交审计与撤回增量（`batch_key` 主键、`status` 为 `COMMITTED` 或 `RETRACTED`、`delta_json` 为紧凑定点整数增量）。
- `cascade_checkpoints`：按单调递增 `revision` 保存每步提交、撤回或回滚后的权威状态摘要、定点累加器与 O/A 参数。

## 2. 必须满足的数值与状态不变量

1. **五态批处理等价性**：同一组样本无论以逐条（size=1）、微批（size=k）、合批（size=N）、任意乱序或多分片独立归约后合并输入，最终定点整数状态差异严格为 `0`，浮点控制参数最大绝对误差 `<= 1e-12`。
2. **掩码槽位零贡献**：`washing`、`idle`、`padding`、`sensor_fault`、`is_padding=True` 以及缺失哨兵值（`<= -999.0`）或非有限数对有效样本数、均值、方差、定点累加和及梯度步进贡献严格为 `0`。
3. **高基线与退化桶安全**：在 `10^8 + delta` 高基线偏移下，方差计算不发生有效位塌陷或负值；在全常量（零方差）或全掩码（空桶）场景下不抛出除零异常，不产生 `NaN` 或 `Inf`。
4. **极端乳化分值有界归一**：对任意有限严重度分值（包括 `-10000` 至 `+10000`），归一化风险权重恒满足有限性、非负性且总和等于 `1.0`（容差 `1e-12`）；超过乳化阈值的萃取级梯度更新权重强制置 `0`。
5. **因果时间水位围栏**：任何 `sample_ts_ms > watermark_ms + max_future_skew_ms` 的未来样本均被拦截进入隔离队列，禁止进入当期统计与梯度累积。
6. **幂等与乐观锁一致性**：相同 `batch_key` 重复提交返回 `is_duplicate_replay=True` 且不重复累加；过时 `expected_revision` 触发 `OptimisticLockError` 并完整回滚事务。
7. **换版与回滚缓冲区隔离**：切换规则版本或回滚至历史版本时，未刷盘的旧版本微批梯度缓冲必须立即丢弃计数并清零，严禁跨版本串扰。
8. **流式内存有界性**：连续处理长批次流时，内存中的撤回环规模严格受限于 `max_retract_history`，不保留全量历史样本明细。

## 3. HTTP 接口契约

- `GET /healthz` -> `200 OK`，返回 `status`、`service`、`rule_version`、`revision`。
- `GET /routes` -> `200 OK`，返回已注册路由清单 `routes`。
- `POST /api/v1/extract/stages` -> 请求体 `{batch_key, samples, watermark_ms?, force_flush?}`，返回 `200 OK` 含提交修订号、摘要与各阶段诊断，参数错误返回 `400`，乐观锁冲突返回 `409`。
- `GET /api/v1/extract/state` -> `200 OK`，返回实时状态快照。
- `GET /api/v1/extract/audit?limit=50` -> `200 OK`，返回审计列表与可用规则版本。
- `POST /api/v1/extract/rollback` -> 支持 `{action: "version_rollback", target_version}` 或 `{action: "retract", batch_key}`，不存在目标返回 `404`。
