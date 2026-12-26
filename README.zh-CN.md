# agent-trace-viz

**在本地查看和调试智能体的运行记录。** 沿着一条提示词追踪模型和工具调用，改写问题后单步重放，或对比两次完整运行，找出为什么答案没变，耗时和 Token 用量却增加了。浏览器和命令行都能直接读取 JSONL 文件。

[English](README.md) · [快速开始](#快速开始) · [接入你的智能体](#接入你的智能体) · [隐私与限制](#隐私与限制) · [参与贡献](#参与贡献) · [MIT 许可](LICENSE)

![离线重放博物馆问答。把“几点闭馆”改成“最晚几点入馆”，对比页显示回复从 18:00 变为 17:30。](docs/images/replay-diff-zh-CN.gif)

*博物馆示例中的回复、耗时、Token 用量和费用都是预设的。[单独打开动图](docs/images/replay-diff-zh-CN.gif) · [查看文字步骤](docs/replay.md#中文操作)*

## 快速开始

需要 Python 3.10 或更高版本。以下命令适用于 macOS 和 Linux。已有[源码](docs/quickstart.md#install-from-a-checkout)时，在仓库根目录跳过前两行即可。

```bash
git clone https://github.com/newyoung-zhao/agent-trace-viz-oss.git
cd agent-trace-viz-oss
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
agent-trace-viz doctor
agent-trace-viz demo museum.jsonl --replay --lang zh-CN --open
```

`doctor` 输出中的 `viewer ready` 表示查看器已就绪，框架适配器可以按需安装。浏览器会打开 `127.0.0.1:3737`。安装完成后，演示可完全离线运行，无需 API 密钥、数据库或 Node.js。

1. 在**时间线**点**重放**。访客原本问的是闭馆时间，记录中的回答是 **18:00**。
2. 点**换个示例问题**，改问最晚入馆时间。保留**本地演示**，点**开始本地演示**。
3. **对比**页左侧是原记录，右侧是新文件。回复变成了 **17:30**。勾选**只看变化**，就能单独查看改动的模型调用。

在同一端口启动另一个查看器前，先按 Ctrl+C 停止当前服务。演示默认不会覆盖已有文件，下次可直接执行 `agent-trace-viz museum.jsonl`。

<details>
<summary>在命令行重现同一次改动</summary>

生成 `museum.jsonl` 后执行以下命令。

```bash
agent-trace-viz replay museum.jsonl --span answer --prompt "最晚几点入馆？只回答时间。" -o entry.jsonl --lang zh-CN
agent-trace-viz diff museum.jsonl entry.jsonl --changed-only --lang zh-CN
```

如果只用命令行，生成演示时可省略 `--open`。每次重放请使用新的输出文件名。

</details>

**单步重放能验证什么？** 只有选中的模型调用会得到新回复。其他步骤包括后续回答都从原记录复制，工具不会再次执行。博物馆示例预设了两组问答。对其他提示词，本地演示会回显修改后的输入，不调用模型。要验证改动是否影响后续决策，请重新运行整个智能体并记录结果。

## 答案没变，为什么慢了？

两个版本的虚构博物馆助手给出了相同的开馆时间，第二版却更慢，也更费 Token。生成两份记录，看看它多做了什么。

```bash
python examples/05_compare_runs.py --output-dir comparison
agent-trace-viz diff comparison/05_before.jsonl comparison/05_after.jsonl --changed-only --lang zh-CN
agent-trace-viz analyze comparison/05_after.jsonl --lang zh-CN
agent-trace-viz comparison/
```

按 **6** 进入**对比**，A 选 `hours_a_before`，B 选 `hours_b_after`。查看 **Plan lookup** 里的系统提示词，第二版要求对同一天的开放时间重复查询三次。多出来的工具结果还进入了最后一次模型调用的上下文。

[配对规则](docs/concepts/comparison.md)介绍了如何根据父步骤、工具参数和提示词匹配重复调用。配对有歧义时，请结合前后步骤判断。如果两步之间只有耗时不同，勾选**只看变化**后就看不到这组记录。此时可回到**时间线**排查耗时。

## 读懂运行记录

| 想解决的问题 | 从哪里看 |
| --- | --- |
| 时间花在哪一步？ | **时间线**展示总耗时和自身耗时，**分析**会标出慢步骤与重复调用。 |
| 工具收到了什么参数？ | 在**调用树**中沿父子关系找到工具步骤，展开事件。**搜索**可查找已记录的正文、错误和笔记。 |
| 哪些调用最费 Token？ | 在**用量**中查看 Token 和费用分布，在**原始数据**中核对统一格式的记录。 |
| 运行到哪一步了？ | 采集器把已完成的步骤追加到 JSONL 文件后，可在**实时**中跟踪。 |

要追查从哪一次开始变慢，可以打开存放同类运行记录的目录。下面的离线示例会生成一组虚构的天气查询记录。

```bash
python examples/07_run_trends.py --output-dir history
agent-trace-viz history/
```

在**分析 → 运行趋势**里切换耗时、Token 用量、费用和步骤错误率。点击柱子查看某次运行，或点**对比首尾两次运行**检查当前范围内的变化。缺少用量时，图上会留空。[趋势统计](docs/concepts/trends.md)会排除重放副本。

## 接入你的智能体

按所用框架选择接入方式，安装命令都在仓库根目录执行。

| 来源 | 接入方式 |
| --- | --- |
| [LangChain](docs/integrations/langchain.md) | `python -m pip install ".[langchain]"` · [回调示例](examples/01_langchain_hello.py) |
| [LangGraph](docs/integrations/langgraph.md) | `python -m pip install ".[langchain,langgraph]"` · [图执行示例](examples/02_langgraph_agent.py) |
| [LlamaIndex Core](docs/integrations/llamaindex.md) | `python -m pip install ".[llamaindex]"` · [回调示例](examples/06_llamaindex.py) |
| [OpenTelemetry GenAI](docs/integrations/opentelemetry.md) | 用 `agent-trace-viz import-otel traces.json -o imported` 导入本地 OTLP/JSON 或 JSONL 文件，再执行 `agent-trace-viz imported/`。 |

以现有的 LangChain 应用为例，沿用你已有的 `chain` 和 `inputs`。每次运行新建一个采集器，写入单独的文件。

```python
from uuid import uuid4

from agent_trace_viz import TraceCollector

collector = TraceCollector(f"traces/{uuid4().hex}.jsonl", capture_content=False)
try:
    result = chain.invoke(inputs, config={"callbacks": [collector]})
finally:
    collector.close_incomplete()
```

执行 `agent-trace-viz traces/` 查看记录。上例保留耗时、状态和可获取的 Token 用量，省略消息正文。重放需要已记录的文本，请确认允许保存对话和工具数据后再开启正文采集。自定义采集方式可参考[记录格式](docs/concepts/data-model.md)。

## 导出与分享

```bash
agent-trace-viz export museum.jsonl --format html --lang zh-CN -o report.html
agent-trace-viz export museum.jsonl --format markdown -o report.md
agent-trace-viz sanitize museum.jsonl -o review.jsonl
```

用浏览器打开单个 HTML 文件即可离线阅读。大型报告每页显示 50 步。点击“末页”，展开最后一步，就能分段阅读长回复或查看步骤 JSON，每段最多 4,096 个字符。分页阅读需要启用 JavaScript，浏览器需支持 `DecompressionStream`。小报告无需脚本。[命令行导出](docs/quickstart.md#inspect-and-export-without-a-browser)还支持 JSON 和 CSV。

**分享前请在本地检查文件。** HTML 和 JSON 可能包含完整对话，CSV 和 Markdown 也可能暴露步骤名、错误和分析结果。单独生成的 `review.jsonl` 会去掉消息正文并替换标识符，但调用结构、相对耗时和 Token 用量仍可能泄露业务信息。此前导出的文件不会随之改变。

首次打开[大型记录](docs/concepts/large-traces.md)时，查看器会扫描文件，在内存中建立索引，按需读取消息。对比会先对齐两次完整运行，再分页展示结果。在“事件”里可以跳到长回复的末段，或只复制当前段落。“原始数据”会标明预览范围，主动加载完整 JSON 可能占用更多内存。

## 隐私与限制

- **本地访问。** 查看器监听 `127.0.0.1`，没有用户认证。请在可信设备上使用，避免将端口暴露到公网。打开单个文件时，只能浏览该记录和本次会话创建的重放副本。打开目录时可读取直接存放在其中的 JSONL 文件。添加笔记会改写原记录。
- **联网与费用。** 安装后，查看、分析、导入、导出和本地重放都能离线使用。接入采集器的应用仍会按自身逻辑发起请求。[在线重放](docs/replay.md#optional-live-request)可能将对话历史和工具结果发送给 DeepSeek 并产生费用。查看器需要启用 `--allow-deepseek`、配置密钥并手动提交。命令行使用 `replay --provider deepseek` 时会直接发起请求。
- **费用估算。** 费用取自记录中上报的金额或[本地价格表](agent_trace_viz/data/pricing.yaml)。缺少用量或价格时，合计金额可能偏低。对比前请先检查数据是否完整，可用 `ATV_PRICING_FILE` 指定自定义价格表。

## 参与贡献

欢迎反馈问题、补充框架接入示例或改进文档。报告问题时，请附上复现命令、预期结果和最小的虚构记录。请勿在公开讨论中附上真实运行记录。安全问题请按[安全指引](SECURITY.md#reporting-a-problem)私下报告。

[贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [CI 工作流](.github/workflows/ci.yml) · [更新日志](CHANGELOG.md) · [MIT 许可](LICENSE)
