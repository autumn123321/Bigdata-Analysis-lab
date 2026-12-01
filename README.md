# MovieLens 1M 治理与分析 Agent · 迭代一至三

## 迭代三网站与现场演示

在项目目录运行 `python scripts/start_graph.py`，打开终端打印的网址（默认 http://127.0.0.1:8766）。现有清洗与模型快照通过校验后，网站默认打开「知识图谱 · 迭代三」。按用户 344 查看评分边，再依次运行推荐、社区和链接排名。右侧表单直接在本机计算，左侧 Agent 使用项目配置的模型服务。

- [新增功能、算法与真实实验结果](docs/迭代三实现与实验记录.md)
- [现场演示顺序、可复制的提问与答辩讲稿](docs/迭代三演示与答辩指南.md)

运行 `python scripts/graph_demo.py --package` 可以复现三组双算法对照，并在 `deliverables/` 生成包含本轮源码、文档和结果的提交包。若本机还没有前两轮快照，先按下文完成清洗和分析训练。

本系统使用 **HDFS + YARN + Hadoop Streaming** 真实执行 MovieLens 三表检查、清洗和清洗前后五维评分；迭代二在清洗快照与 `T1/T2` 之上增加 **分类 / 聚类 / 降维**（各两种算法），封装为 Agent 可独立调用的工具。前端为 HTML/CSS/JavaScript。分析训练依赖本机或容器内的 `numpy` / `scikit-learn` / `joblib`。

详细算法与接口见 [docs/迭代二说明.md](docs/迭代二说明.md)。

## 启动与使用

组员首次使用请从[完整演示操作指南](完整演示操作指南.md)第 0 节开始：克隆 `lab2` 分支 → 启动已有 Docker → 检查仓库自带数据 → 配置模型 → 构建启动 → 完整演示。`ml-1m/` 已随代码提供，无需另行下载；真实 `.env` 不随仓库提供，需在本机填写。

1. 启动 Docker Desktop，使用 Linux 容器。
2. 检查仓库自带的原始数据位于 `ml-1m/ml-1m/{users,movies,ratings}.dat`，保持现有文件不变。
3. 首次使用把 `.env.example` 复制为 `.env`，在本机编辑：

```dotenv
LLM_BASE_URL=https://你的模型服务地址/v1
LLM_MODEL=你的模型名称
LLM_API_KEY=你的密钥
```

服务需兼容 **Chat Completions 的 tools / tool_calls**，仅支持普通文本对话但不支持工具调用的接口不满足要求。密钥不进入前端、镜像或提交包。后端每次请求重新读取 `.env`，修改后通常不需重启；若编辑器替换文件导致挂载未更新，请重新创建容器。

本机演示使用 DeepSeek 的 OpenAI 兼容接口。将以下非密钥配置填入 `.env`，并把自己的密钥填到 `LLM_API_KEY`。需要切换到 Pro 时，将 `LLM_MODEL` 改为 `deepseek-v4-pro`。

```dotenv
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_DISABLE_THINKING=1
```

`LLM_DISABLE_THINKING=1` 让 DeepSeek 在非思考模式下运行工具调用。其他兼容服务可将此项留空。

4. 在 lab2 目录打开 PowerShell：

```powershell
docker compose up -d --build
docker compose ps
```

也可以运行 `scripts/start.ps1`。首次下载和构建较慢，启动后等待容器 healthy。

5. 打开 <http://localhost:8765>，输入：

> 请使用默认规则清洗 MovieLens 1M，评估清洗前后的五维质量，并说明处理了什么、还有什么无法验证。

6. Agent 调用工具启动完整任务，页面自动刷新状态。完成后展示报告，并自动请求 Agent 解读。可以继续追问“为什么时效性没有提高？”“有哪些异常记录？”等。

7. **迭代二分析（需已有清洗完成任务）：**

```powershell
python scripts/train_analysis.py
```

或在网页点击「训练/重训」，或对 Agent 说「请训练分类、聚类和降维模型」。训练产物在 `runtime/analysis/current/`。随后可请求例如：

> 用两种分类算法预测用户 32 对电影 1193 是否高分，并对照验证集指标。

仅验证分析 API、不启 Hadoop 时，也可本机直接运行：`python app/server.py`（需已安装 sklearn）。

网页关闭不会终止已启动的 Hadoop 流程。刷新网页可以在任务列表中查看结果。模型未配置时会明确报错，不用固定回复模拟 Agent。

## 服务与停止

|入口|用途|
|---|---|
|http://localhost:8765|实验网页|
|http://localhost:9870|HDFS 管理页面|
|http://localhost:8088|YARN 应用与任务记录|

服务仅映射到本机回环地址。停止请运行 `docker compose stop` 或 `scripts/stop.ps1`。不要使用 `docker compose down -v`，它会移除 HDFS 数据卷。

## 结果在哪里

每次任务保存在 `runtime/runs/<任务标识>/`：

- `clean/*.dat`：清洗后的 UTF-8 三表，仍用 `::` 分隔，无表头。
- `report.md`、`report.json`：评估报告与结构化结果。
- `manifest.json`：数据和规则版本、SHA-256、T1/T2、编码和来源。
- `events.jsonl`：完整异常处置记录，含原记录、动作、原因和记录数量。
- `hadoop.log`、`jobs.json`、`execution.json`：真实执行日志和 YARN 应用标识。
- `rules.json`、`source/`：该次规则和 Hadoop 程序快照。
- `before-*.jsonl`、`after-*.jsonl`：Hadoop 原始输出，用于审计。

`runtime/registry/` 登记每次成功运行的版本。`runtime/sessions/` 保存对话和工具证据。失败任务也保留状态和日志，但不会生成占位报告。

## 开发验证

```powershell
python -m unittest discover -s tests -v
node --check app/ui.js
```

无模型时可由开发接口测试真实 Hadoop 管线：

```powershell
Invoke-RestMethod -Uri http://localhost:8765/api/run -Method Post -ContentType 'application/json' -Body '{}'
```

这只是工具集成测试，不等同于完成了自然语言 Agent 验收。正常演示从网页输入请求发起。

## 文档与提交

- [系统与工具接口](docs/系统与工具接口.md)
- [清洗规则与评分方案](docs/清洗规则与评分方案.md)
- [验收与提交清单](docs/验收与提交清单.md)
- [真实实验验证记录](docs/实验验证记录.md)

成功运行后可执行 `python scripts/verify_result.py <任务标识>` 独立核验，再执行 `python scripts/package_submission.py <任务标识>` 生成必交源码和证据压缩包。压缩包不含密钥、对话历史或原始/清洗数据文件；清洗数据保留在本机任务目录，可按老师要求另行提交。

必交源码、配置、运行脚本、相关文档，以及能说明实际运行结果的评估报告和版本记录。PPT 和视频不在本次交付范围。

原始数据来源：GroupLens Research。引用：F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015, DOI:10.1145/2827872。保留原数据 README；数据集再分发须遵守其许可，勿直接上传到公开代码仓库。
