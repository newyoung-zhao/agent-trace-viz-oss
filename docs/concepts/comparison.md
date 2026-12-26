# Comparing two runs

Open a directory containing both traces and choose **Compare**, or run

```sh
agent-trace-viz diff before.jsonl after.jsonl --changed-only
```

Omit `--changed-only` to include pairs whose recorded content agrees.

## How calls pair

Comparison starts at the roots, including spans with missing parents. It then pairs children only under matching parents. Each span can pair once. Unmatched spans appear in `only_in_a` or `only_in_b`.

| `match_basis` | Why the calls paired |
| --- | --- |
| `replay` | A one-to-one `atv.replay_of` reference identifies the other run and span. The operation must agree. The name or model may change. |
| `step` | One call on each side shares the operation and tool or step name. Generated names such as `chat <model>` allow model changes. |
| `arguments` | Repeated tool calls share arguments. JSON object key order and formatting can differ. |
| `prompt` | Repeated model calls share recorded system, user and tool message content. |
| `order` | Calls pair by start time, with file order breaking ties. |

For example, if two weather calls swap order, each city still pairs with itself. Repeated model calls can follow matching prompts when both runs contain overlapping calls or when a call was inserted or removed. Equal-length serial sequences keep their order so prompt edits stay visible.

`ambiguous: true` flags repeated inputs or multiple calls with missing inputs. The first occurrence pairs first. Check the surrounding steps before deciding which retry changed.

## Reading a change

`changed_fields` lists every differing group. `diff_type` gives the first in priority order — status, error, prompt, tool arguments, tool result, response, model, token usage, then other attributes or structure. If all agree, the label is `identical`.

`similarity` is the fraction of compared groups that agree. Groups absent from both spans are skipped. Four matching groups out of five give 0.8. The score is computed after pairing and measures only recorded data.

Timing and transient call IDs do not affect the score. If an identical step got slower, inspect **Timeline** and compare the runs’ wall-clock durations. Adding parallel child durations can double-count overlapping time.

The diff API includes original span data. Before sharing traces, use `agent-trace-viz sanitize` on each file and review the copies. Removing content limits matching by arguments and prompts.
