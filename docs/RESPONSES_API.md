# OpenAI Responses API

`seppia serve` exposes an OpenAI-compatible **Responses API** alongside Chat Completions.
It runs on the same engine, KV cache and speculative drafter, so an agent can use either API
interchangeably.

```
POST /v1/responses          create a response
GET  /v1/responses/{id}     read a stored response
```

## Request

```json
{
  "model": "qwen4-35b-a3b",
  "input": "Summarise the attached log",
  "instructions": "You are a careful SRE assistant.",
  "tools": [{"type": "function", "name": "read_file",
             "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                            "required": ["path"]}}],
  "tool_choice": "auto",
  "parallel_tool_calls": true,
  "max_output_tokens": 1200,
  "reasoning": {"effort": "high"},
  "text": {"format": {"type": "json_schema", "name": "summary",
                      "schema": {"type": "object", "properties": {"title": {"type": "string"}}}}},
  "previous_response_id": "resp_...",
  "store": true,
  "truncation": "auto",
  "background": false,
  "metadata": {"session": "s-42"},
  "stream": false
}
```

| Field | Behaviour |
| --- | --- |
| `input` | string or items array (`message`, `function_call`, `function_call_output`) |
| `instructions` | prepended as a system turn |
| `tools` / `tool_choice` | OpenAI tool schema; `auto`, `none`, `required`, `{"type":"function","name":…}` |
| `parallel_tool_calls` | `false` keeps a single tool call in the answer |
| `reasoning.effort` | `xhigh` (default), `high`, `low`, `off` (mapped to the model's effort levels) |
| `text.format = json_schema` | schema is added to the system instruction; the reply is plain JSON |
| `previous_response_id` | continues a stored conversation without resending history |
| `store` | `true` (default) keeps up to 32 responses / 64 MiB, LRU-evicted |
| `truncation: "auto"` | drops the oldest messages when the prompt exceeds the context |
| `background: true` | returns `status: "queued"` immediately; poll `GET /v1/responses/{id}` |
| `metadata` | echoed back on the response |

## Response

```json
{
  "id": "resp_...",
  "object": "response",
  "status": "completed",
  "model": "qwen4-35b-a3b",
  "output": [
    {"id": "rs_...", "type": "reasoning",
     "summary": [{"type": "summary_text", "text": "…"}]},
    {"id": "msg_...", "type": "message", "status": "completed", "role": "assistant",
     "content": [{"type": "output_text", "text": "…", "annotations": []}]},
    {"id": "fc_...", "type": "function_call", "status": "completed",
     "call_id": "call_...", "name": "read_file", "arguments": "{\"path\":\"/var/log/app.log\"}"}
  ],
  "output_text": "…",
  "usage": {
    "input_tokens": 812,
    "output_tokens": 96,
    "total_tokens": 908,
    "input_tokens_details": {"cached_tokens": 768},
    "output_tokens_details": {"reasoning_tokens": 64}
  }
}
```

`status` is `completed`, `incomplete` (with `incomplete_details.reason = "max_output_tokens"`) or
`failed`. `usage.input_tokens_details.cached_tokens` reports how many prompt tokens the engine
reused from its checkpoint cache.

## Streaming

With `"stream": true` the server emits standard Responses events:

```
response.created          response.in_progress
response.output_item.added
response.content_part.added
response.output_text.delta / .done
response.reasoning_summary_text.delta / .done
response.function_call_arguments.delta / .done
response.output_item.done
response.completed | response.failed
```

## Notes

- Reasoning is on by default at the model's maximum effort. Give `max_output_tokens` headroom
  (roughly 800–1200 for short tasks, ~2000 for tables) or set `reasoning.effort` to `low`/`off`.
- `json_schema` is enforced through the prompt, not by constrained decoding: validate the reply
  if the downstream contract is strict.
- Chat Completions stays unchanged; both APIs share the same KV cache, so mixing them in one
  conversation keeps prefix reuse.