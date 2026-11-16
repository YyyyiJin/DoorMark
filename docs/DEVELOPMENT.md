# tinyTrend 开发文档

这份文档写给要在 tinyTrend 上继续开发的人：怎么把项目跑起来、代码怎么组织、各模块之间怎么配合、改动时要注意什么。
架构图、账号与数据存储、API Key 的处理原则见 [system_design.md](system_design.md)，这里不重复，只补充开发时需要的细节。
项目用途和评估设计的概述见根目录 [README.md](../README.md)。

> 本文档里的命令都在 Python 3.13 + `requirements.txt` 的固定版本下验证过（17 个测试全部通过，约 15 秒）。

---

## 1. 项目一句话

一个 LLM Agent 预测儿童 6 个月和 12 个月后的身高、体重。它有两个入口，共用同一套 `backend/` 代码：

- **Web App**（FastAPI + 原生 JS，可装到手机桌面）：家长录入测量值、查看 WHO/CDC 百分位曲线和预测。
- **评估 Notebook**（`notebooks/evaluation.ipynb`）：在 Berkeley Growth Study 数据上测 Agent 的准确率，和简单基线对比。

因为两边 import 的是同一批模块，Notebook 测到的就是 App 里跑的那个 Agent。

---

## 2. 环境准备

```bash
git clone https://github.com/yyyyijin/tinytrend
cd tinytrend
python3.13 -m venv .venv && source .venv/bin/activate   # 建议用虚拟环境；提交结果时用的是 Python 3.13
pip install -r requirements.txt
cp .env.example .env                                    # 再在 .env 里填 API Key
```

- `requirements.txt` 里的版本都是固定的（生成已提交结果时的版本），升级依赖前先跑一遍测试。
- `.env` 已在 `.gitignore` 里，**永远不要提交**。App 和 Notebook 都会自动读取仓库根目录的 `.env`；
  shell 里已经 `export` 的变量优先于 `.env`（见 `backend/agent.py` 的 `load_dotenv()`）。
- 没有任何 Key 也能开发：App 会退回到"保持百分位"基线，测试全部用假客户端，不需要网络。

### 2.1 环境变量一览

| 变量 | 默认值 | 作用 | 在哪里读 |
|---|---|---|---|
| `TINYTREND_PROVIDER` | 空 | `anthropic` / `gemini` / `ollama`。为空时：有 Anthropic Key 用 Anthropic，否则有 Gemini Key 用 Gemini，否则 Ollama | `agent.provider()` |
| `GEMINI_API_KEY`（或 `GOOGLE_API_KEY`） | – | Gemini 的 Key，在 https://aistudio.google.com/apikey 申请，免费额度可用 | `agent.py` |
| `TINYTREND_GEMINI_MODEL` | `gemini-flash-latest` | Gemini 模型名。这个 Key 用不了时会自动换成一个可用的 flash 模型并打印提示 | `GeminiGrowthAgent` |
| `TINYTREND_GEMINI_RPM` | `8` | 每分钟最多请求数（免费 Key 限额低；付费 Key 可调到 60 等）。`<=0` 表示不限速 | `RateLimiter` |
| `TINYTREND_GEMINI_RETRIES` | `6` | 遇到 429/5xx 时的重试次数 | `GeminiGrowthAgent` |
| `TINYTREND_GEMINI_API_VERSION` | `v1beta` | google-genai 的 API 版本（函数调用和模型别名需要 v1beta） | `agent.py` |
| `ANTHROPIC_API_KEY`（或 `ANTHROPIC_AUTH_TOKEN`） | – | Claude 的 Key | `anthropic.Anthropic()` |
| `TINYTREND_MODEL` | `claude-opus-5-5` | Claude 模型 | `GrowthAgent` |
| `TINYTREND_EFFORT` | `medium` | Claude 的 effort（adaptive thinking） | `GrowthAgent` |
| `TINYTREND_OLLAMA_MODEL` | `qwen2.5:7b` | 本地 Ollama 模型，需要支持 tool calling | `OllamaGrowthAgent` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama 地址 | `OllamaGrowthAgent` |
| `TINYTREND_DB` | `backend/data/app.db` | SQLite 文件路径（测试里用它指向临时库） | `app.py` |

查看你的 Gemini Key 能用哪些模型：

```bash
cd backend && python agent.py --list-models
```

不带参数运行 `python agent.py` 会用当前 provider 对一个写死的小例子跑一次 tier 2 预测，并打印完整结果，适合确认 Key 和网络是否正常。

### 2.2 用本地 Ollama（免费）

```bash
ollama pull qwen2.5:7b            # 约 5 GB
export TINYTREND_PROVIDER=ollama
```

Ollama App 需要保持运行。7B 本地模型更慢、工具调用更容易出错，报告结果时要同时给出无效输出率和模型名。

---

## 3. 运行 App

**必须在 `backend/` 目录里启动**，因为后端模块之间是按顶层模块名互相 import 的（`import growth_ref`、`from agent import ...`），
不是一个 Python 包：

```bash
cd backend
uvicorn app:app --reload
```

然后打开 http://localhost:8000 。

> 常见错误：在仓库根目录运行 `uvicorn backend.app:app` 会报 `ModuleNotFoundError: No module named 'growth_ref'`。

- 首次启动会自动创建 `backend/data/app.db`（已 gitignore）。
- 注册一个账号，点 "load demo data" 会从 Berkeley 数据里导入两个孩子（真实测量值，名字和生日是编的，只取前 8 年）。
- 手机访问：`uvicorn app:app --host 0.0.0.0`，手机和电脑在同一网络下打开电脑的 IP:8000，用"添加到主屏幕"安装。
- 不想动自己的数据库时，可以 `TINYTREND_DB=/tmp/dev.db uvicorn app:app --reload`。

### 3.1 用 curl 快速自测

```bash
curl -s localhost:8000/api/status          # {"llm_available": ..., "provider": ..., "model": ...}
curl -s -c /tmp/c -H 'Content-Type: application/json' \
     -d '{"username":"devtest","password":"12345678"}' localhost:8000/api/auth/signup
curl -s -b /tmp/c -X POST localhost:8000/api/demo
curl -s -b /tmp/c -H 'Content-Type: application/json' \
     -d '{"method":"keep_z"}' localhost:8000/api/children/1/forecast
```

### 3.2 API 列表

除 `/api/status`、`/api/reference`、`/api/accuracy` 和注册/登录外，所有接口都需要登录 Cookie（`tt_session`），
并且只能访问自己账号下的数据；访问别人的孩子返回 404（不暴露 id 是否存在）。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/auth/signup` | 注册并登录。`{username, password}`；用户名 3-32 位 `[a-z0-9_.@-]`，不区分大小写；密码至少 8 位 |
| POST | `/api/auth/login` | 登录 |
| POST | `/api/auth/logout` | 退出，删除服务端会话 |
| GET | `/api/auth/me` | 当前用户名 |
| PATCH | `/api/auth/me` | 改用户名/密码，需要 `current_password`；改密码会让其他设备下线 |
| GET | `/api/status` | 当前 provider、模型、是否可用 |
| GET / POST | `/api/children` | 列出 / 新建孩子 `{name, sex: male\|female, birth_date}` |
| PUT / DELETE | `/api/children/{cid}` | 修改 / 删除孩子（测量记录级联删除） |
| GET / POST | `/api/children/{cid}/records` | 列出 / 新增测量 `{date, height_cm?, weight_kg?}`，返回带月龄和百分位的完整列表 |
| PUT / DELETE | `/api/records/{rid}` | 修改 / 删除测量 |
| POST | `/api/children/{cid}/forecast` | 预测 `{method: "agent"\|"keep_z", tier: 0-3}`，目标为最后一次测量的月龄 +6、+12 个月 |
| GET | `/api/reference` | 百分位曲线 `?sex=&measure=height\|weight&start=&end=`（月） |
| GET | `/api/accuracy` | 读取 `results/latest_summary.json`，给 App 的 Accuracy 页用 |
| POST | `/api/demo` | 导入两个演示孩子 |

预测接口的返回里有 `notice` 字段：没有可用模型或 Agent 输出无效时，会返回 `keep_z` 基线结果并在 `notice` 里说明原因，
前端据此把该 Agent 标成失败，而不是画一条重复的线。

校验规则：测量日期不能早于生日、月龄不能超过 240（20 岁，参考表的上限）；身高 30-230 cm，体重 0.5-250 kg；
预测目标超过 240 月会返回 422。

---

## 4. 目录结构

```
backend/
  app.py              FastAPI 服务：账号、会话、孩子/测量 CRUD、预测、静态文件
  agent.py            三个 provider 的 Agent 类 + provider 选择 + .env 读取
  tools.py            给 Agent 的工具 schema、分层 TIERS、run_tool() 执行器、submit_forecast 输出 schema
  growth_ref.py       LMS z 分数计算、WHO/CDC 参考切换、百分位曲线、身高/BMI 分类、生长异常标记（纯函数）
  baselines.py        keep_z / keep_z_mean3 / z_trend 三个非 LLM 基线
  data_prep.py        重新下载 Berkeley 数据并生成 LMS 表（可逐字节复现 data/ 下的文件）
  data/
    berkeley.csv      Berkeley Growth Study（136 个孩子，0-21 岁）
    lms_tables.json   WHO 2006 + CDC 2000 LMS 参数
    app.db            运行时生成的 SQLite（gitignored）
  evaluation/
    tasks.py          从 Berkeley 构造"隐藏未来"的预测任务，dev/test 划分，噪声与打乱历史对照
    runner.py         跑基线和 Agent，结果按行追加到 JSONL（可断点续跑）
    metrics.py        MAE、z-MAE、偏差、命中率、无效率、按孩子 bootstrap 的置信区间、分类准确率、工具使用统计
  tests/              离线测试（假客户端替代真实 API）
frontend/             index.html / app.js / style.css，Chart.js 已放在 vendor/，没有构建步骤
notebooks/
  evaluation.ipynb    评估 Notebook（由 scripts/make_notebook.py 生成，提交的版本带运行输出）
results/
  <RUN_NAME>/         每次评估一份：summary.csv、paired.csv、classification.csv、adult_height.csv、figures/
                      以及 *.jsonl 原始预测（jsonl 已 gitignore）
  latest_summary.json App Accuracy 页读取的汇总
scripts/
  make_notebook.py    生成 notebooks/evaluation.ipynb
  paper_results.py    生成论文用的表格、数字和图
  build_paper.py      report.md -> report.pdf
paper/                论文源文件和生成物（见 paper/README.md）
docs/                 设计文档、本文档、截图
```

---

## 5. 核心模块说明

### 5.1 growth_ref.py：所有数值计算的唯一来源

- LMS 方法：`compute_zscore()`、`value_from_zscore()`、`lms()`；年龄单位都是**月**。
- 参考切换：`< 24` 月用 WHO，`>= 24` 月用 CDC（`SWITCH_AGE_M = 24.0`）；也可以显式传 `reference="who"|"cdc"`。
- 有效范围 0-240 月，超出或参数非法时抛 `GrowthRefError`（`ValueError` 的子类）。
- 工具和基线都调用这里的函数，所以不同方法之间的准确率差异不可能来自算术实现不同。**不要在别处另写一套 z 分数计算。**

### 5.2 tools.py：工具与分层

| Tier | 可用工具 |
|---|---|
| 0 | 无计算工具（只有 `submit_forecast`） |
| 1 | `compute_zscore`、`value_from_zscore` |
| 2 | tier 1 + `get_reference_curve` |
| 3 | tier 2 + `check_growth_flags`（评估时按分类准确率打分，而不是 MAE） |

- 每个 tier 都带 `submit_forecast`，它是 Agent **唯一**的输出通道（`strict: true`）。
- 没有任何工具会直接返回预测值，Agent 必须自己判断孩子会怎么长，这正是要评估的东西。
- `run_tool(name, args, tier)` 会拒绝不在当前 tier 的工具，返回 `(json_text, is_error)`，异常被转成错误 JSON 回给模型，不会让循环崩掉。
- App 前端只提供 tier 0/1/2 的 Agent（见 `frontend/app.js` 的 `METHODS`）；后端接口接受 0-3。

### 5.3 agent.py：Agent 循环

三个类接口相同：`forecast(sex, records, target_ages, language) -> AgentResult`。

| 类 | Provider | 说明 |
|---|---|---|
| `GrowthAgent` | anthropic | `client.beta.messages.create`，adaptive thinking，`max_tokens=16000`；`use_fallbacks=True` 时启用服务端拒答回退（只在 App 里开，评估里关，保证每个被打分的答案都来自被测模型） |
| `GeminiGrowthAgent` | gemini | google-genai SDK，关闭自动函数调用；全局限速 + 429/5xx 重试；404 时自动换可用模型一次 |
| `OllamaGrowthAgent` | ollama | 标准库 HTTP 调 `/api/chat`，`num_ctx=16384`，无额外依赖 |

共同的循环规则（改动时三个类要保持一致）：

1. 同样的 `SYSTEM_PROMPT` 和 `format_user_prompt()`。
2. 最多 `MAX_TURNS = 12` 轮。
3. 模型调用工具 → 执行 → 把结果回传；调用 `submit_forecast` → `_validate()` 后结束。
4. 模型没调用任何工具就停下时，追加一次提示"Please call submit_forecast now"，第二次再这样就判为无效（`no submit_forecast call`）。
5. `_validate()`：每个目标月龄（±0.6 月）都要有一条，身高 30-230 cm，体重 1-250 kg。

`AgentResult.error` 的前缀有约定：`api error`、`connection error`、`ollama error` 表示**基础设施错误**（不是模型的错），
评估时不计分、下次运行自动重试，连续 5 次就停止运行（`runner.MAX_CONSECUTIVE_INFRA_ERRORS`）。
其他错误（`invalid forecast: ...`、`no submit_forecast call`、`too many turns`、`refusal`、`max_tokens`）算作模型的无效输出，计入无效率。

`make_agent(tier, use_fallbacks)` 按 `provider()` 选类；`has_credentials()` 判断当前 provider 是否可用（Ollama 会实际探测 `/api/tags`）。

### 5.4 baselines.py

| 方法 | 规则 |
|---|---|
| `keep_z`（主基线） | 最后一次测量的 z 分数保持不变 |
| `keep_z_mean3` | 最近 3 次 z 的平均值保持不变 |
| `z_trend` | 最近 3 次 z 的线性趋势外推，斜率减半，z 截断在 ±4 |

L < 0 的 LMS 曲线 z 有上界 `1/(-L·S)`，外推时会截在其 95% 以内，避免算出无穷大。App 在没有模型或 Agent 输出无效时使用 `keep_z`。

### 5.5 app.py 与数据库

表结构见 [system_design.md](system_design.md#accounts-and-data-storage)。开发时要知道的几点：

- 没有 ORM，直接用 `sqlite3`；`init_db()` 在 import 时执行，用 `CREATE TABLE IF NOT EXISTS`，并给旧库补 `children.user_id` 列。
  **加字段时照这个模式写**：在 `init_db()` 里先 `PRAGMA table_info` 检查再 `ALTER TABLE`，不要求删库重建。
- 月龄和百分位不入库，每次读取时由 `_records()` 用生日和测量日期现算（每月按 30.4375 天）。
- 每个涉及孩子的查询都要带 `user_id` 过滤；新增接口时用 `Depends(current_user)` 和 `_child(con, cid, user)`。
- 根路径 `/` 会给 `app.js`、`style.css` 加上按文件修改时间生成的 `?v=` 版本号，`/` 和 `/static/*` 都带 `Cache-Control: no-cache`，
  所以改了前端文件刷新即可，不会混用旧缓存。

### 5.6 frontend/

- 纯 HTML/CSS/JS，没有打包工具，改完刷新页面即可。Chart.js 4.4.1 放在 `frontend/vendor/`。
- 所有请求走 `app.js` 顶部的 `api()` 封装。
- 打开孩子时先请求 `keep_z` 基线（无需模型，立即返回）；AI 版本从下拉框勾选，每勾一个发一次请求、加一条彩色虚线。
- 新增一个可选方法：在 `METHODS` 数组里加一项 `{id, label, body: {method, tier}, color, agent}`。

---

## 6. 评估

### 6.1 运行 Notebook

用 Jupyter 打开 `notebooks/evaluation.ipynb` 全部运行。第 0 节选择 `PROVIDER`，第 1 节是配置：

| 配置 | 默认 | 含义 |
|---|---|---|
| `RUN_NAME` | `f"{PROVIDER}_run1"` | 结果目录 `results/<RUN_NAME>/`；换模型就换名字，避免结果混在一起 |
| `SPLIT` | `"dev"` | 调提示词/工具用 dev，最终数字只在 test 上跑一次 |
| `MAX_CHILDREN` | `10` | 成本控制，`None` = 全部 |
| `TIERS` | `[0, 1, 2, 3]` | 要跑的 tier |
| `REPS` | `1` | 每个任务重复次数（最终跑用 3） |
| `RUN_LLM_CONTROLS` | `False` | 是否也用 Agent 跑噪声/打乱历史对照 |
| `WORKERS` | anthropic 4，gemini 2，其他 1 | 并发数 |

- 运行前会打印需要多少次 Agent 调用；第 3b 节先在一个任务上试跑并估算费用/时间。
- 标 **CHECK** 的单元格会打印 `PASS` 或直接停止。
- 可以断点续跑：已经写进 `results/<RUN_NAME>/*.jsonl` 的 (method, rep, task) 会跳过；基础设施错误不会写入，下次自动重试。
- 运行结束会覆盖 `results/latest_summary.json`，App 的 Accuracy 页显示的就是它。

### 6.2 修改 Notebook

**`scripts/make_notebook.py` 是 Notebook 的源文件**，不要直接在 Jupyter 里改单元格再提交：

```bash
python scripts/make_notebook.py      # 重新生成 notebooks/evaluation.ipynb（不含输出）
```

注意：仓库里提交的 Notebook 带着一次运行的输出，重新生成会清空输出。只改代码时可以先生成、确认测试通过，再在 Jupyter 里跑一遍保存输出后提交。
`tests/test_notebook.py` 会按字符串替换 `PROVIDER     = "gemini"`、`RUN_NAME     = f"{PROVIDER}_run1"` 等配置行，
**改这些行的写法时要同步改测试**（测试会断言 `RUN_NAME` 行被替换，防止写进真实结果目录）。

### 6.3 任务构造要点（evaluation/tasks.py）

- 截断年龄：0.75、1.25、4、7、10、12、14、16 岁；预测截断后约 6 和 12 个月的真实随访（容差 ±1.2 月）。
- 跨越 24 月（WHO→CDC 切换）的任务默认排除，作为单独的难子集（`include_crossing=True`，额外截断 1.5、1.75 岁）。
- dev/test 按孩子 id 的哈希划分，30% / 70%（`split_of()`），保证同一个孩子不会同时出现在两边。
- 补充实验：`build_adult_tasks()` 预测 18 岁身高。

### 6.4 论文

见 [paper/README.md](../paper/README.md)：

```bash
python scripts/paper_results.py                 # 只用基线（不需要 Key）
python scripts/paper_results.py --run <run>     # 加入 results/<run>/ 下的 Agent 结果
python scripts/build_paper.py                   # 需要 pandoc 和 Chromium
```

`paper/tables.md`、`paper/numbers.json`、`paper/figures/` 都是生成物，不要手改。

---

## 7. 测试

```bash
cd backend && python -m pytest -q tests
```

- 不需要任何 API Key 和网络：`tests/fake_client.py` 里的 `FakeClient`、`FakeGeminiClient`、`FakeOllamaHttp` 模拟三个 provider。
  假 Agent 的行为是"算最后一次的 z → 目标年龄用同一个 z → 提交"，所以有工具时它的结果应当**等于 `keep_z`**，测试就是这样校验 Agent 循环的。
- `test_all.py`：LMS 计算、和 `rcpchgrowth` 的一致性、tier 权限、无效输出、端到端评估流水线、provider 切换、基础设施错误不计分、限速器、Gemini 换模型。
- `test_accounts.py`：注册登录、账号隔离、旧库迁移、编辑账号/孩子/记录（用 `TINYTREND_DB` 指向临时库）。
- `test_notebook.py`：用假客户端把整个 Notebook 执行一遍，结束后删除临时结果并恢复 `latest_summary.json`。需要名为 `python3` 的 Jupyter kernel（`ipykernel` 已在依赖里）。

提交前至少跑一遍完整测试。

---

## 8. 常见开发任务

### 8.1 新增一个工具

1. 在 `growth_ref.py` 里实现纯函数，非法输入抛 `GrowthRefError`。
2. 在 `tools.py` 的 `TOOL_SPECS` 加 JSON schema（`additionalProperties: false`），在 `run_tool()` 加分支。
   返回值必须是 **JSON 对象（dict）**：Gemini 会把它 `json.loads` 后作为 function response，列表或纯数字会出错。
3. 决定放进哪个 tier。改动已有 tier 会让旧结果不可比；更稳妥的是新增一个 tier（如 4），
   同时放宽 `app.py` 里 `ForecastIn.tier` 的 `le=3` 上限，并在 Notebook 配置和 `paper_results.py` 里加上它。
4. 工具不能直接给出预测值，否则就不是在评估 Agent 的判断。
5. 在 `test_all.py` 补测试（至少覆盖 tier 权限和一个计算值）。

### 8.2 新增一个模型 provider

1. 在 `agent.py` 写一个类，构造参数 `tier`，方法 `forecast(sex, records, target_ages, language) -> AgentResult`，
   复用 `SYSTEM_PROMPT`、`format_user_prompt()`、`tools_for_tier()`、`run_tool()`、`_validate()`，并遵守第 5.3 节的循环规则。
2. 网络/服务端错误要以统一前缀写入 `res.error`。如果用新前缀，要**同时**加到
   `evaluation/runner.py` 和 `evaluation/metrics.py` 两处的 `INFRA_ERROR_PREFIXES`（这两处是重复定义）。
3. 更新 `PROVIDERS`、`provider()`、`has_credentials()`、`current_model()`、`make_agent()`。
4. 在 `tests/fake_client.py` 写假客户端，在 `test_all.py` 加一个"有工具时等于 keep_z"的测试。
5. 更新 `.env.example`、README 的 provider 表、`scripts/make_notebook.py` 第 0 节（`PROVIDER` 说明、`WORKERS`）以及本文档 2.1 节。

### 8.3 新增一个基线

在 `baselines.py` 的 `predict_baseline()` 加分支并加入 `BASELINES`，`run_baselines()` 会自动跑；
需要在 App 或 Accuracy 页显示的话，再改 `frontend/app.js` 的 `METHODS` / `METHOD_NAME`。

### 8.4 更新数据

```bash
cd backend && python data_prep.py
```

会重新下载 Berkeley（来自 CRAN 的 sitar GitHub 镜像）并从 `rcpchgrowth` 生成 LMS 表，结果应与提交的文件逐字节一致。
如果出现差异，说明上游数据或 `rcpchgrowth` 版本变了，所有已有结果都要重跑。

---

## 9. 部署与限制

- 目前定位是**本机或小范围（课堂、家庭局域网）使用**，走明文 HTTP。
- 公网部署前至少要补：HTTPS 和 Cookie 的 `Secure` 标记、登录限流、找回密码。
- SQLite 单文件，适合单进程；不要用多 worker 同时写。备份就是复制 `app.db`（或 `TINYTREND_DB` 指向的文件）。
- API Key 只放在运行服务器/Notebook 的机器上，从不发给浏览器，也不写入数据库、日志或 Notebook 输出。
- Agent 请求较慢（Gemini 免费额度按 8 次/分钟限速，一次预测可能有多轮调用），前端会显示已用时间；基线结果总是立即返回。
- 参考表只覆盖 0-20 岁。预测结果仅用于课程项目，不构成医疗建议。

---

## 10. 常见问题

| 现象 | 原因 / 解决 |
|---|---|
| `ModuleNotFoundError: No module named 'growth_ref'` | 没在 `backend/` 目录里启动，见第 3 节 |
| App 提示 "No model available for provider 'ollama'" | 没配 Key 时默认 Ollama 且 Ollama 没运行；在 `.env` 里填 Key 并设 `TINYTREND_PROVIDER` |
| Gemini 一直 429 | 免费额度限制；调低 `TINYTREND_GEMINI_RPM`，或等配额恢复，Notebook 可直接重跑续上 |
| "Gemini model '...' is not available for this key" | 自动换了模型；用 `python agent.py --list-models` 查看并设置 `TINYTREND_GEMINI_MODEL` |
| 评估中途停止，提示连续 5 次 API/服务端错误 | 检查网络/Key/Ollama，已完成的部分已保存，重跑该单元格即可继续 |
| 改了前端没生效 | 一般不会（有版本号和 no-cache）；确认改的是 `frontend/` 下的文件且服务器在运行 |
