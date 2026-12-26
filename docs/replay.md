# Replay one model request

Replay a captured conversation with one change. The original file stays intact. All examples here use fictional data and run locally unless you explicitly enable a live request.

## Follow the README walkthrough

```bash
agent-trace-viz demo museum.jsonl --replay --lang en --open
```

Open **Replay** in the timeline. The original question asks when the museum closes. Select **Try another question**, then **Run local demo**. The viewer compares the two questions, the answers (18:00 and 17:30), and the simulated step metrics. Turn on **Changes only** to hide the unchanged parent and tool. **Reset edits** restores the original input before submission.

To repeat the same change in a terminal, stop the viewer and run

```bash
agent-trace-viz replay museum.jsonl --span answer --prompt "When is last entry? Give only the time." -o entry.jsonl
agent-trace-viz diff museum.jsonl entry.jsonl --changed-only
```

### 中文操作

```bash
agent-trace-viz demo museum-cn.jsonl --replay --lang zh-CN --open
```

在时间线点**重放**，查看上次回复。点**换个示例问题**，确认问题改为“最晚几点入馆？只回答时间。”选择本地演示，点**开始本地演示**。对比页会标出提示词和回复的变化，勾选**只看变化**即可隐藏未变的两步。按 Ctrl+C 停止查看器后，可用以下命令重现同一改动。

```bash
agent-trace-viz replay museum-cn.jsonl --span answer --prompt "最晚几点入馆？只回答时间。" -o entry-cn.jsonl --lang zh-CN
agent-trace-viz diff museum-cn.jsonl entry-cn.jsonl --changed-only --lang zh-CN
```

These two preset exchanges and their metrics are fictional. The script only matches the museum sample with its original system message and one of its two exact questions. Custom edits fall back to the local echo. The live provider never uses scripted replies.

## Preview another recording

```bash
python examples/05_compare_runs.py --output-dir comparison
agent-trace-viz comparison/
```

1. Select `hours_a_before` and open **Write answer**. Choose **Replay**.
2. Review the conversation and replace the user turn with “Give the Saturday opening time in one sentence.” History and tool results are read-only.
3. Pick **Local demo**. The preview echoes the editable turns so changes can be inspected without a network call. The preview has no model token usage.
4. The viewer writes a new recording and opens **Compare**. Review the highlighted prompt, reply and selected step's metrics. Swap the two sides to reverse the comparison. The original remains unchanged.

## CLI

```bash
agent-trace-viz replay comparison/05_before.jsonl --span answer --prompt "Only the Saturday opening time, please." -o comparison/new.jsonl
agent-trace-viz diff comparison/05_before.jsonl comparison/new.jsonl --changed-only
```

Use the span ID shown in step details. Replace the last user message with `--prompt` or `--prompt-file` and the last existing system instruction with `--system`. The viewer lets you edit several specific turns. An existing destination is never replaced. The viewer stores a new `replay_*.jsonl` next to the recording. Reopen the directory to compare previous replays in a later session.

## Optional live request

Set `DEEPSEEK_API_KEY` in the process environment through your usual secret manager. The application does not read a project environment file. Restart the viewer with the following command.

```bash
agent-trace-viz open comparison/ --allow-deepseek
```

The default selection remains local. Selecting DeepSeek and clicking send makes a paid [Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/) request to the official endpoint. The CLI sends immediately with `--provider deepseek`. Review the complete conversation first. Use only data you are allowed to send. The key stays on the server side of the viewer.

The request uses `deepseek-flash`, temperature zero, thinking disabled and a 1,024-token output cap. It uses the selected input messages. Earlier assistant tool calls become text containing tool names and arguments. Tool outputs are labeled as recorded context. The request excludes the answer being replaced, unrelated steps, notes, arbitrary headers and tool definitions. No tools run. A provider error leaves the source intact and triggers no automatic retry. If the recording changes during editing, reopen the editor to review the new input.

## Interpret the result

Only one step is re-executed. Its new duration, reply and reported usage apply to this request. Pricing uses the replay time. The other steps, including subsequent answers, remain copied from the source. Their timings may overlap the updated step. Whole-recording totals describe that combined snapshot. They cannot predict a fresh end-to-end agent run. To see downstream decisions, run your agent again and [compare the recordings](concepts/comparison.md).

Disabled content capture, sanitized copies, missing user turns, batched requests and unsupported multimodal inputs cannot be replayed. For older successful records without an explicit input boundary, the last assistant message is treated as the original answer. Verify the preview before sending. Each conversation supports up to 128 turns and 64,000 characters in total. See the [security guide](../SECURITY.md) before sharing any file.
