#ifndef SEPPIA_FUZZ_TARGET
#error "Define SEPPIA_FUZZ_TARGET(id, corpus_dir, entry_fn) before including fuzz_registry.inc"
#endif

SEPPIA_FUZZ_TARGET(gguf, "gguf", fuzz_gguf_corpus)
SEPPIA_FUZZ_TARGET(safetensors, "safetensors", fuzz_safetensors_corpus)
SEPPIA_FUZZ_TARGET(binary_containers, "pack_v3", fuzz_binary_containers_corpus)
SEPPIA_FUZZ_TARGET(jinja, "jinja", fuzz_jinja_corpus)
SEPPIA_FUZZ_TARGET(pyjson, "pyjson", fuzz_pyjson_corpus)
SEPPIA_FUZZ_TARGET(json, "json", fuzz_json_corpus)
SEPPIA_FUZZ_TARGET(http_sse, "http", fuzz_http_sse_corpus)
SEPPIA_FUZZ_TARGET(bpe, "bpe", fuzz_bpe_corpus)
SEPPIA_FUZZ_TARGET(grammar, "grammar", fuzz_grammar_corpus)
SEPPIA_FUZZ_TARGET(chat_tool, "chat", fuzz_chat_tool_corpus)
SEPPIA_FUZZ_TARGET(image_exif, "image_exif", fuzz_image_exif_corpus)
SEPPIA_FUZZ_TARGET(cli_config, "cli_config", fuzz_cli_config_corpus)
SEPPIA_FUZZ_TARGET(disk_kv, "disk_kv", fuzz_disk_kv_corpus)
