# Anthropic Messages API

`seppia serve` speaks the Anthropic Messages API next to the OpenAI endpoints, so clients such as
Claude Code can use a local model without a proxy.

```
POST /v1/messages                 create a message (streaming or not)
POST /v1/messages/count_tokens    token count for a prompt
```

## Request

```json
{
  "model": "qwen4-35b-a3b",
  "max_tokens": 1024,
  "system": [{"type": "text", "text": "You are a careful assistant.", "cache_control": {"type": "ephemeral"}}],
  "messages": [
    {"role": "user", "content": "Read /var/log/app.log and summarise the errors."},
    {"role": "assistant", "content": [
      {"type": "text", "text": "Let me read it."},
      {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "/var/log/app.log"}}
    ]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_1", "content": "…log lines…"}
    ]}
  ],
  "tools": [{"name": "read_file", "description": "Read a file",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                              "required": ["path"]}}],
  "tool_choice": {"type": "auto"},
  "temperature": 0.2,
  "stop_sequences": ["</answer>"],
  "stream": false
}
```

Supported: `system` (string or blocks), `messages` with `text`, `image`, `tool_use` and
`tool_result` blocks, `tools` (`input_schema`), `tool_choice` (`auto` / `any` / `tool` / `none`),
`max_tokens`, `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`, `metadata` (ignored),
`thinking` (`{"type": "enabled"}` keeps reasoning visible as `thinking` blocks).

## Response

```json
{
  "id": "msg_...",
  "type": "message",
  "role": "assistant",
  "model": "qwen4-35b-a3b",
  "content": [
    {"type": "text", "text": "The log has three timeout errors."},
    {"type": "tool_use", "id": "call_...", "name": "read_file", "input": {"path": "/etc/hosts"}}
  ],
  "stop_reason": "tool_use",
  "stop_sequence": null,
  "usage": {"input_tokens": 812, "output_tokens": 96}
}
```

`stop_reason` maps to `end_turn`, `tool_use` or `max_tokens`. Reasoning is returned as a
`thinking` block when `thinking` is enabled in the request.

## Streaming

`"stream": true` emits the Anthropic event sequence:

```
message_start
ping
content_block_start / content_block_delta (text_delta, thinking_delta, input_json_delta) / content_block_stop
message_delta   (stop_reason + output_tokens)
message_stop
```

## Token counting

`POST /v1/messages/count_tokens` renders the same prompt (system + tools + messages) through the
model's chat template and returns `{"input_tokens": N}`.

## Notes

- `cache_control` markers are accepted and ignored; prefix reuse is automatic inside the engine.
- Claude Code sends `anthropic-version`; the header is not validated.
- Images use Anthropic `source` blocks (`base64` or `url`) and are translated to the engine's
  image input when the model has vision.