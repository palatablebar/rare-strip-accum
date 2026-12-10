> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# rare-strip-accum — 稀土萃取槽级间酸度反萃率微批梯度累积与数值对齐引擎

面向稀土溶剂萃取混合澄清槽串级产线的纯 Python 3.11 标准库后端服务。针对多级萃取槽的摩尔酸度、配分比与反萃率采样微批，采用定点整数（`10**9` 缩放）累积器、锚点中心化矩估计、第三相乳化漂移围栏与 SQLite WAL 乐观锁检查点，实现逐条、微批、合批、乱序与多分片归约之间的确定性数值等价，以及安全可控的有机相相比（O/A）与反萃酸流量梯度微批更新。

## 本地运行与测试（纯 Python 3.11 标准库）

无需安装任何第三方依赖，直接使用系统 Python 3.11 即可运行全部单元测试与命令行工具：

```bash
# 运行全部单元测试（预期耗时 <= 0.6s）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机已安装 pytest，也可直接执行
pytest -q

# 运行端到端合成萃取槽演示，输出五态数值对齐与检查点摘要 JSON
PYTHONPATH=src python3 -m rare_strip_accum demo --stages 8 --per-stage 10

# 运行流式吞吐、P95 批延迟与 tracemalloc 内存基准
PYTHONPATH=src python3 -m rare_strip_accum bench --items 800 --batch-size 40

# 运行故障回放验证（五态等价、迟到分片撤回、重复提交幂等与换版回滚隔离）
PYTHONPATH=src python3 -m rare_strip_accum fault-replay

# 运行乳化预警控制回放（预警连续调权、极端浊度级间独立、整批/并发拆批等价、中断续跑一致）
PYTHONPATH=src python3 -m rare_strip_accum warning-replay

# 启动本地 HTTP API 服务
PYTHONPATH=src python3 -m rare_strip_accum serve --host 127.0.0.1 --port 8000
```

## 系统架构与模块职责

项目采用严格有向无环图（DAG）分层组织，7 个独立业务子包位于 `src/rare_strip_accum/` 下，跨模块依赖仅通过公开门面 `contracts.py` 与 `service.py` 交互：

1. `mixer_stage_intake`：混合澄清槽级间采样接入、因果时间水位截断（拦截未来窗口样本）、洗槽/空级/填充槽掩码与规范排序去重。
2. `acid_molar_align`：高基线摩尔酸度与配分比锚点中心化缩放，防止大偏置相减精度损失，并对零方差与全掩码空级提供安全保护。
3. `cascade_shard_sum`：基于 `10**9` 缩放定点整数累加器的串级分片归约引擎，满足严格交换律与结合律，支持有界环缓存下的迟到分片精确撤回。
4. `emulsion_drift_gate`：第三相乳化异常漂移检测，基于最大值平移指数归一化防止极端分值上下溢，并隔离乳化离群萃取级；在硬隔离之外提供按级独立的连续平滑预警降权曲线（`control_weights ∈ [0,1]`），让轻度乳化征兆期的 O/A 与酸流纠偏按预警强度连续衰减而非等待浊度回落，极端浊度级权重强制为 `0` 且不影响相邻下一级独立调节。
5. `organic_ratio_step`：有机相相比（O/A）与反萃酸流量微批梯度累积、L2 范数限幅、学习率衰减调度与规则版本切换隔离；刷新时按各级预警权重同比例缩放两类设定增量，零梯度稳态槽保持原设定，内部加锁支持并发拆批累积，并可从检查点恢复未刷盘窗口。
6. `extract_ckpt_store`：SQLite WAL 持久化存储（`extract_rules`、`stage_commits`、`cascade_checkpoints`，含 `pending_json` 微批窗口），通过 `BEGIN IMMEDIATE` 乐观锁实现幂等提交、撤回与版本回滚，支持预警期中断后续跑与连续运行逐位一致。
7. `strip_order_probe`：五态等价对拍验证器（逐条/微批/合批/乱序/多分片及填充不变性）与 `tracemalloc` 内存有界性基准工具。

顶层编排与接入文件位于 `src/rare_strip_accum/pipeline.py`、`http_api.py` 与 `cli.py`。`RareStripPipeline.submit_segment(...)` 与 HTTP `POST /api/v1/extract/stages` 的可选 `shard_count`/`concurrent_shards` 字段提供"同一段采样整批送入或并发拆批"的等价段提交入口。详见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP API 端点

服务基于标准库 `http.server.ThreadingHTTPServer` 实现，统一采用 JSON 请求与响应格式：

- `GET /healthz`：存活探针与当前生效规则版本、检查点修订号检查。
- `GET /routes`：返回所有已注册 API 路由清单。
- `POST /api/v1/extract/stages`：提交萃取槽级间采样批次（支持 `batch_key` 幂等重放、`watermark_ms` 因果水位及 `force_flush` 强制梯度步进；可选 `shard_count` + `concurrent_shards` 将同一段采样并发拆批归并，结果与整批一致；响应含各级乳化预警控制权重）。
- `GET /api/v1/extract/state`：查询当前固定点累积摘要、第三相乳化围栏状态、待累积微批缓存及各级 O/A 相比与反萃酸流量设定值。
- `GET /api/v1/extract/audit`：查询 `stage_commits` 幂等提交与撤回审计记录以及可用规则版本列表。
- `POST /api/v1/extract/rollback`：执行规则版本回滚（`action="version_rollback"` + `target_version`）或迟到分片精确撤回（`action="retract"` + `batch_key`）。

## 后续演进接口预留

核心框架在保持当前版本稳定运行的前提下，为二期工业现场扩展预留了三类演进挂钩（详细设计见 `docs/DESIGN.md`）：

- 动态异构微批拼包对齐：支持按萃取级采样频率差异自适应合并变长微批并保持定点累加等价。
- 双版本灰度影子回滚隔离：允许新旧规则版本在独立影子累加器中并行试算并输出差异审计报告。
- 自适应离群分片降权与增量对账快照：在乳化波动期对边缘异常萃取级执行平滑降权而非硬隔离，并支持增量检查点校验。

## 可选容器化部署

如需在容器环境中运行服务，可使用仓库根目录的单服务编排配置（对外映射端口 `18465 -> 8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18465/healthz
curl -s http://127.0.0.1:18465/routes
```
