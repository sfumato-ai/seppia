#!/usr/bin/env python3
from __future__ import annotations

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX = ROOT / "web" / "index.html"


class _HtmlSnapshotParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[dict[str, object]] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: ("" if v is None else v) for k, v in attrs}
        if tag == "script":
            self._in_script = True
            self._script_buf = []
            return
        if "id" in attr_map or "data-ico" in attr_map or "data-i18n" in attr_map or tag == "html":
            self.elements.append({"tag": tag, "attrs": attr_map})

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._script_buf))
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)


def _find_js_runtime() -> list[str]:
    for name in ("node", "bun"):
        exe = shutil.which(name)
        if exe:
            return [exe]
    raise RuntimeError("No JavaScript runtime found in PATH (expected 'node' or 'bun')")


def _parse_web_index(html_text: str | None = None) -> tuple[list[dict[str, object]], str]:
    raw = WEB_INDEX.read_text(encoding="utf-8") if html_text is None else html_text
    parser = _HtmlSnapshotParser()
    parser.feed(raw)
    app_scripts = [s for s in parser.scripts if "function apiMessages" in s]
    if len(app_scripts) != 1:
        raise AssertionError(f"Expected 1 main app script containing apiMessages, found {len(app_scripts)}")
    return parser.elements, app_scripts[0]


_HARNESS_JS = r"""
'use strict';
const fs = require('fs');
const payloadPath = process.argv[2];
const spec = JSON.parse(fs.readFileSync(payloadPath, 'utf8'));

function camelDataKey(attr) {
  return attr.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}

function matchesSelector(el, sel) {
  if (!el || el._isText) return false;
  if (sel.startsWith('[') && sel.endsWith(']')) {
    const key = sel.slice(1, -1);
    return el.attributes.has(key);
  }
  const parts = sel.split('.');
  const tag = parts[0];
  const classes = parts.slice(1);
  if (tag && el.tagName !== tag.toUpperCase()) return false;
  for (const c of classes) {
    if (!el.classList.contains(c)) return false;
  }
  return true;
}

class MockElement {
  constructor(tag, attrs = {}) {
    this.tagName = String(tag).toUpperCase();
    this.id = '';
    this.attributes = new Map();
    this.dataset = {};
    this.style = {};
    this._classes = new Set();
    this.children = [];
    this.parentNode = null;
    this._text = '';
    this._html = '';
    this._listeners = new Map();
    this.value = '';
    this.disabled = false;
    this.open = false;
    this.placeholder = '';
    this.title = '';
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientHeight = 100;
    this.files = [];

    const self = this;
    this.classList = {
      add(...cls) { for (const c of cls) if (c) self._classes.add(c); },
      remove(...cls) { for (const c of cls) self._classes.delete(c); },
      contains(c) { return self._classes.has(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (self._classes.has(c)) { self._classes.delete(c); return false; }
          self._classes.add(c); return true;
        }
        if (force) { self._classes.add(c); return true; }
        self._classes.delete(c); return false;
      },
    };

    for (const [k, v] of Object.entries(attrs)) {
      this.setAttribute(k, v);
    }
  }

  get className() { return [...this._classes].join(' '); }
  set className(v) {
    this._classes.clear();
    for (const part of String(v || '').split(/\s+/)) {
      if (part) this._classes.add(part);
    }
  }

  get textContent() {
    if (this.children.length) {
      return this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
    }
    if (this._text) return this._text;
    if (this._html) return this._html.replace(/<[^>]+>/g, '');
    return '';
  }
  set textContent(v) {
    this.children = [];
    this._html = '';
    this._text = v == null ? '' : String(v);
  }

  get innerHTML() { return this._html; }
  set innerHTML(v) {
    this.children = [];
    this._text = '';
    this._html = v == null ? '' : String(v);
  }

  setAttribute(k, v) {
    const val = String(v);
    this.attributes.set(k, val);
    if (k === 'id') this.id = val;
    else if (k === 'class') this.className = val;
    else if (k === 'value') this.value = val;
    else if (k.startsWith('data-')) this.dataset[camelDataKey(k)] = val;
  }

  getAttribute(k) {
    if (k === 'class') return this.className;
    if (k === 'id') return this.id || null;
    return this.attributes.has(k) ? this.attributes.get(k) : null;
  }

  append(...nodes) {
    for (const n of nodes) {
      if (n == null || n === false) continue;
      if (typeof n === 'string' || typeof n === 'number') {
        this.children.push(String(n));
      } else {
        if (n.parentNode) n.remove();
        n.parentNode = this;
        this.children.push(n);
      }
    }
  }

  appendChild(node) { this.append(node); return node; }

  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx !== -1) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }

  contains(target) {
    if (target === this) return true;
    for (const c of this.children) {
      if (typeof c !== 'string' && c.contains(target)) return true;
    }
    return false;
  }

  addEventListener(ev, fn) {
    if (!this._listeners.has(ev)) this._listeners.set(ev, []);
    this._listeners.get(ev).push(fn);
  }

  dispatchEvent(ev) {
    const e = Object.assign({
      type: '',
      target: this,
      currentTarget: this,
      preventDefault() {},
      stopPropagation() {},
    }, ev);
    for (const fn of (this._listeners.get(e.type) || [])) {
      fn(e);
    }
  }

  click() { this.dispatchEvent({ type: 'click' }); }
  focus() {}

  closest(sel) {
    let cur = this;
    while (cur) {
      if (matchesSelector(cur, sel)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (typeof c === 'string') continue;
        if (matchesSelector(c, sel)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }

  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function createStorage(initial = {}, quotaFailSubstr = {}) {
  const store = new Map(Object.entries(initial));
  const events = [];
  return {
    getItem(k) { return store.has(k) ? store.get(k) : null; },
    setItem(k, v) {
      const s = String(v);
      const needle = quotaFailSubstr[k];
      if (needle && s.includes(needle)) {
        events.push({ op: 'quota_throw', key: k });
        const err = new Error('QuotaExceededError');
        err.name = 'QuotaExceededError';
        throw err;
      }
      store.set(k, s);
      events.push({ op: 'set', key: k });
    },
    removeItem(k) { store.delete(k); },
    _dump() { return Object.fromEntries(store.entries()); },
    _events: events,
  };
}

function makeSseResponse(plan, signal) {
  if (plan.httpError) {
    return {
      ok: false,
      status: plan.httpError.status || 500,
      text: async () => plan.httpError.body || JSON.stringify({ error: { message: 'Server error' } }),
    };
  }
  const encoder = new TextEncoder();
  const chunks = (plan.rawChunks || (plan.frames || []).map((f) => 'data: ' + (typeof f === 'string' ? f : JSON.stringify(f)) + '\n\n'))
    .map((s) => encoder.encode(s));
  let idx = 0;
  let paused = false;
  const pauseAfter = typeof plan.pauseAfterChunk === 'number' ? plan.pauseAfterChunk : -1;

  return {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          read() {
            if (signal && signal.aborted) {
              const err = new Error('The operation was aborted.');
              err.name = 'AbortError';
              return Promise.reject(err);
            }
            if (pauseAfter >= 0 && idx === pauseAfter && !paused) {
              paused = true;
              return new Promise((_, reject) => {
                const onAbort = () => {
                  const err = new Error('The operation was aborted.');
                  err.name = 'AbortError';
                  reject(err);
                };
                if (signal && signal.aborted) onAbort();
                else if (signal) signal.addEventListener('abort', onAbort);
              });
            }
            if (idx >= chunks.length) return Promise.resolve({ done: true, value: undefined });
            const value = chunks[idx++];
            return Promise.resolve({ done: false, value });
          },
        };
      },
    },
  };
}

function bootInstance(storage, chatPlans) {
  const byId = new Map();
  const allEls = [];
  const root = new MockElement('html', { 'data-theme': 'dark' });

  for (const item of spec.elements) {
    if (item.tag === 'html') {
      for (const [k, v] of Object.entries(item.attrs)) root.setAttribute(k, v);
      continue;
    }
    const el = new MockElement(item.tag, item.attrs);
    allEls.push(el);
    if (el.id) byId.set(el.id, el);
  }

  const missingIds = [];
  const docListeners = new Map();
  const doc = {
    documentElement: root,
    hidden: false,
    cookie: '',
    getElementById(id) {
      if (!byId.has(id)) {
        missingIds.push(id);
        return null;
      }
      return byId.get(id);
    },
    createElement(tag) { return new MockElement(tag); },
    querySelectorAll(sel) { return allEls.filter((el) => matchesSelector(el, sel)); },
    addEventListener(ev, fn) {
      if (!docListeners.has(ev)) docListeners.set(ev, []);
      docListeners.get(ev).push(fn);
    },
  };

  const capturedRequests = [];
  let chatPlanIdx = 0;
  let inFlightChats = 0;

  globalThis.window = globalThis;
  globalThis.__SEPPIA_I18N__ = undefined;
  globalThis.document = doc;
  globalThis.localStorage = storage;
  globalThis.location = { origin: 'http://127.0.0.1:8080', href: 'http://127.0.0.1:8080/' };
  Object.defineProperty(globalThis, 'navigator', {
    value: { clipboard: { writeText: async () => {} } },
    configurable: true,
    writable: true,
  });
  globalThis.setInterval = () => 1;
  globalThis.clearInterval = () => {};
  globalThis.setTimeout = (fn) => { fn(); return 1; };
  globalThis.clearTimeout = () => {};
  globalThis.FileReader = class {
    readAsDataURL() { this.result = ''; if (this.onload) this.onload(); }
  };

  globalThis.fetch = async (url, init = {}) => {
    if (url === '/v1/stats') {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          model: 'test-model',
          has_vision: true,
          queue: { running: 0, waiting: 0 },
          kv: { max_tokens: 32768, used_tokens: 0, format: 'fp8' },
          gpu: { name: 'Mock GPU', vram_used_bytes: 0, vram_total_bytes: 24 * 1073741824 },
          system: { cpu_name: 'Mock CPU', ram_used_bytes: 0, ram_total_bytes: 64 * 1073741824 },
        }),
      };
    }
    if (url === '/health') {
      return { ok: true, status: 200, json: async () => ({ model: 'test-model' }) };
    }
    if (url === '/v1/chat/completions') {
      const parsed = JSON.parse(init.body);
      capturedRequests.push(parsed);
      const plan = chatPlans[chatPlanIdx++] || { frames: [] };
      inFlightChats++;
      try {
        return makeSseResponse(plan, init.signal);
      } finally {
        inFlightChats--;
      }
    }
    return { ok: false, status: 404, text: async () => 'not found' };
  };

  (new Function(spec.script))();

  const tick = () => new Promise((r) => setImmediate(r));
  async function waitIdle() {
    for (let i = 0; i < 400; i++) {
      await tick();
      const promptEl = doc.getElementById('prompt-input');
      const stopEl = doc.getElementById('stop-btn');
      if (inFlightChats === 0 && !promptEl.disabled && stopEl.classList.contains('hidden')) {
        await tick();
        return;
      }
    }
    throw new Error('Timed out waiting for WebUI stream to become idle');
  }

  async function waitUntil(pred, label) {
    for (let i = 0; i < 400; i++) {
      await tick();
      if (pred()) return;
    }
    throw new Error('Timed out waiting for condition: ' + label);
  }

  async function sendText(text) {
    const ta = doc.getElementById('prompt-input');
    ta.value = text;
    doc.getElementById('send-btn').click();
    await waitIdle();
  }

  function clickThinkToggle() {
    doc.getElementById('think-btn').click();
  }

  function setSystemPrompt(text) {
    const el = doc.getElementById('param-system');
    el.value = text;
    el.dispatchEvent({ type: 'input' });
  }

  function findButtons(rootEl, label) {
    return rootEl.querySelectorAll('button').filter((b) => b.textContent.trim() === label);
  }

  return {
    doc,
    capturedRequests,
    missingIds,
    waitIdle,
    waitUntil,
    sendText,
    clickThinkToggle,
    setSystemPrompt,
    findButtons,
    storage,
  };
}

async function runScenario() {
  const storage = createStorage(spec.initialStorage || {}, spec.quotaFailSubstr || {});
  const chatPlans = spec.chatPlans || [];
  let app = bootInstance(storage, chatPlans);
  await app.waitIdle();

  const out = {
    requests: [],
    domChecks: {},
    missingIds: [...app.missingIds],
    storageEvents: [],
    finalStorage: {},
  };

  for (const step of spec.steps) {
    if (step.op === 'send') {
      await app.sendText(step.text);
    } else if (step.op === 'toggle_think') {
      app.clickThinkToggle();
    } else if (step.op === 'set_system') {
      app.setSystemPrompt(step.text);
    } else if (step.op === 'edit_user') {
      const users = app.doc.getElementById('chat-col').querySelectorAll('article.msg-user');
      const target = users[step.userIndex];
      if (!target) throw new Error('User message not found at index ' + step.userIndex);
      const editBtn = app.findButtons(target, 'Edit')[0];
      if (!editBtn) throw new Error('Edit button not found');
      editBtn.click();
      const box = target.querySelector('.edit-box');
      const ta = box.querySelector('textarea');
      ta.value = step.newText;
      const saveBtn = app.findButtons(box, 'Save & run')[0];
      if (!saveBtn) throw new Error('Save & run button not found');
      saveBtn.click();
      await app.waitIdle();
    } else if (step.op === 'regen') {
      const assts = app.doc.getElementById('chat-col').querySelectorAll('article.msg-asst');
      const target = assts[step.asstIndex];
      if (!target) throw new Error('Assistant message not found at index ' + step.asstIndex);
      const regenBtn = app.findButtons(target, 'Regenerate')[0];
      if (!regenBtn) throw new Error('Regenerate button not found');
      regenBtn.click();
      await app.waitIdle();
    } else if (step.op === 'send_and_abort') {
      const ta = app.doc.getElementById('prompt-input');
      ta.value = step.text;
      app.doc.getElementById('send-btn').click();
      await app.waitUntil(() => {
        const bodies = app.doc.getElementById('chat-col').querySelectorAll('.think-body');
        return bodies.some((b) => b.textContent.includes(step.waitForReasoning));
      }, 'partial reasoning rendered before abort');
      app.doc.getElementById('stop-btn').click();
      await app.waitIdle();
    } else if (step.op === 'reload') {
      out.requests.push(...app.capturedRequests);
      const remainingPlans = step.chatPlans || [];
      app = bootInstance(storage, remainingPlans);
      await app.waitIdle();
      out.missingIds.push(...app.missingIds);
    } else if (step.op === 'snapshot_dom') {
      const col = app.doc.getElementById('chat-col');
      out.domChecks[step.name] = {
        thinkPressed: app.doc.getElementById('think-btn').getAttribute('aria-pressed'),
        thinkBodies: col.querySelectorAll('.think-body').map((n) => n.textContent),
        thinkingHidden: col.querySelectorAll('details.thinking').map((n) => n.classList.contains('hidden')),
        errBoxes: col.querySelectorAll('.err-box').filter((n) => !n.classList.contains('hidden')).map((n) => n.textContent),
      };
    } else {
      throw new Error('Unknown step op: ' + step.op);
    }
  }

  out.requests.push(...app.capturedRequests);
  out.storageEvents = [...storage._events];
  out.finalStorage = storage._dump();
  process.stdout.write(JSON.stringify(out));
}

runScenario().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err) + '\n');
  process.exit(1);
});
"""


def _sse_turn(
    *,
    reasoning_chunks: list[str] | None = None,
    content_chunks: list[str] | None = None,
    tool_call_chunks: list[dict[str, object]] | None = None,
    pause_after_chunk: int | None = None,
) -> dict[str, object]:
    frames: list[object] = []
    for r in reasoning_chunks or []:
        frames.append({"choices": [{"delta": {"reasoning_content": r}}]})
    for c in content_chunks or []:
        frames.append({"choices": [{"delta": {"content": c}}]})
    for tc in tool_call_chunks or []:
        frames.append({"choices": [{"delta": {"tool_calls": [tc]}}]})
    frames.append({"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 8}})
    frames.append("[DONE]")
    plan: dict[str, object] = {"frames": frames}
    if pause_after_chunk is not None:
        plan["pauseAfterChunk"] = pause_after_chunk
    return plan


class WebUiReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.js_cmd = _find_js_runtime()
        cls.elements, cls.script = _parse_web_index()

    def _run_scenario(
        self,
        *,
        steps: list[dict[str, object]],
        chat_plans: list[dict[str, object]] | None = None,
        initial_storage: dict[str, str] | None = None,
        quota_fail_substr: dict[str, str] | None = None,
    ) -> dict[str, object]:
        spec = {
            "elements": self.elements,
            "script": self.script,
            "steps": steps,
            "chatPlans": chat_plans or [],
            "initialStorage": initial_storage or {},
            "quotaFailSubstr": quota_fail_substr or {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            harness_path = Path(tmp) / "harness.cjs"
            spec_path = Path(tmp) / "spec.json"
            harness_path.write_text(_HARNESS_JS, encoding="utf-8")
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            proc = subprocess.run(
                [*self.js_cmd, str(harness_path), str(spec_path)],
                capture_output=True,
                text=True,
                timeout=30,
                env={**os.environ, "NO_COLOR": "1"},
            )
            if proc.returncode != 0:
                self.fail(f"WebUI JS harness failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
            return json.loads(proc.stdout)

    def test_01_multi_turn_preserves_reasoning_when_thinking_enabled(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(
                    reasoning_chunks=["Step 1: ", "analyze.\n", "Step 2: solve."],
                    content_chunks=["Answer 1"],
                ),
                _sse_turn(reasoning_chunks=["Follow-up thought"], content_chunks=["Answer 2"]),
            ],
            steps=[
                {"op": "send", "text": "First question"},
                {"op": "snapshot_dom", "name": "after_t1"},
                {"op": "send", "text": "Follow-up"},
            ],
        )
        self.assertEqual(res["missingIds"], [])
        self.assertEqual(len(res["requests"]), 2)
        t2 = res["requests"][1]
        self.assertTrue(t2["enable_thinking"])
        self.assertEqual(
            t2["messages"],
            [
                {"role": "user", "content": "First question"},
                {
                    "role": "assistant",
                    "content": "Answer 1",
                    "reasoning_content": "Step 1: analyze.\nStep 2: solve.",
                },
                {"role": "user", "content": "Follow-up"},
            ],
        )
        self.assertEqual(res["domChecks"]["after_t1"]["thinkBodies"], ["Step 1: analyze.\nStep 2: solve."])

    def test_02_strips_reasoning_when_thinking_disabled_via_toggle(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["Deep chain of thought"], content_chunks=["Result 1"]),
                _sse_turn(content_chunks=["Result 2"]),
            ],
            steps=[
                {"op": "send", "text": "Turn 1"},
                {"op": "toggle_think"},
                {"op": "snapshot_dom", "name": "toggled_off"},
                {"op": "send", "text": "Continue without thinking"},
            ],
        )
        self.assertEqual(res["domChecks"]["toggled_off"]["thinkPressed"], "false")
        t2 = res["requests"][1]
        self.assertFalse(t2["enable_thinking"])
        self.assertEqual(t2["messages"][1], {"role": "assistant", "content": "Result 1"})
        self.assertNotIn("reasoning_content", t2["messages"][1])

    def test_03_toggle_off_then_back_on_non_destructively_restores_reasoning(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["Turn 1 thought"], content_chunks=["A1"]),
                _sse_turn(content_chunks=["A2"]),
                _sse_turn(reasoning_chunks=["Turn 3 thought"], content_chunks=["A3"]),
            ],
            steps=[
                {"op": "send", "text": "U1"},
                {"op": "toggle_think"},
                {"op": "send", "text": "U2"},
                {"op": "toggle_think"},
                {"op": "send", "text": "U3"},
            ],
        )
        t2_msgs = res["requests"][1]["messages"]
        self.assertNotIn("reasoning_content", t2_msgs[1])

        t3 = res["requests"][2]
        self.assertTrue(t3["enable_thinking"])
        self.assertEqual(
            t3["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "Turn 1 thought"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "A2"},
                {"role": "user", "content": "U3"},
            ],
        )
        self.assertNotIn("reasoning_content", t3["messages"][3])

    def test_04_multi_turn_three_turns_preserves_all_prior_reasoning_in_order(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["R1"], content_chunks=["A1"]),
                _sse_turn(reasoning_chunks=["R2"], content_chunks=["A2"]),
                _sse_turn(reasoning_chunks=["R3"], content_chunks=["A3"]),
                _sse_turn(reasoning_chunks=["R4"], content_chunks=["A4"]),
            ],
            steps=[
                {"op": "send", "text": "U1"},
                {"op": "send", "text": "U2"},
                {"op": "send", "text": "U3"},
                {"op": "send", "text": "U4"},
            ],
        )
        t4_msgs = res["requests"][3]["messages"]
        self.assertEqual(
            t4_msgs,
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
                {"role": "user", "content": "U3"},
                {"role": "assistant", "content": "A3", "reasoning_content": "R3"},
                {"role": "user", "content": "U4"},
            ],
        )
        for m in t4_msgs:
            if m["role"] == "user":
                self.assertNotIn("reasoning_content", m)

    def test_05_streaming_accumulation_across_split_sse_chunks_and_unicode(self) -> None:
        f1 = 'data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": "  思考过程 🧠: "}}]}) + '\n\n'
        f2 = 'data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": "第一步\n第二步  "}}]}) + '\n\n'
        f3 = 'data: ' + json.dumps({"choices": [{"delta": {"content": "结论"}}]}) + '\n\n'
        f4 = 'data: [DONE]\n\n'
        full = f1 + f2 + f3 + f4
        raw_chunks = [full[:17], full[17:53], full[53:95], full[95:140], full[140:]]

        res = self._run_scenario(
            chat_plans=[
                {"rawChunks": raw_chunks},
                _sse_turn(content_chunks=["ok"]),
            ],
            steps=[
                {"op": "send", "text": "测试"},
                {"op": "send", "text": "继续"},
            ],
        )
        asst = res["requests"][1]["messages"][1]
        self.assertEqual(asst.get("reasoning_content"), "  思考过程 🧠: 第一步\n第二步  ")
        self.assertEqual(asst["content"], "结论")

    def test_06_empty_and_whitespace_only_reasoning_omitted(self) -> None:
        seeded_sessions = [
            {
                "id": "s1",
                "title": "Edge cases",
                "updatedAt": 1000,
                "messages": [
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a_empty", "reasoning": "", "error": None},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "a_ws", "reasoning": "   \n\t \r\n ", "error": None},
                    {"role": "user", "content": "u3"},
                    {"role": "assistant", "content": "a_null", "reasoning": None, "error": None},
                    {"role": "user", "content": "u4"},
                    {"role": "assistant", "content": "a_missing", "error": None},
                ],
            }
        ]
        res = self._run_scenario(
            initial_storage={
                "seppia.settings.v1": json.dumps({"enableThinking": True}),
                "seppia.sessions.v1": json.dumps(seeded_sessions),
            },
            chat_plans=[
                _sse_turn(reasoning_chunks=["   \n\t  "], content_chunks=["a_stream_ws"]),
                _sse_turn(content_chunks=["done"]),
            ],
            steps=[
                {"op": "send", "text": "u5"},
                {"op": "send", "text": "u6"},
            ],
        )
        t6_msgs = res["requests"][1]["messages"]
        assts = [m for m in t6_msgs if m["role"] == "assistant"]
        self.assertEqual([m["content"] for m in assts], ["a_empty", "a_ws", "a_null", "a_missing", "a_stream_ws"])
        for m in assts:
            self.assertNotIn("reasoning_content", m)

    def test_07_edit_user_message_preserves_prior_turn_reasoning_and_truncates_later_turns(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["R1"], content_chunks=["A1"]),
                _sse_turn(reasoning_chunks=["R2"], content_chunks=["A2"]),
                _sse_turn(reasoning_chunks=["R2_edited"], content_chunks=["A2_edited"]),
                _sse_turn(content_chunks=["A2_edited_no_think"]),
            ],
            steps=[
                {"op": "send", "text": "U1"},
                {"op": "send", "text": "U2"},
                {"op": "edit_user", "userIndex": 1, "newText": "Edited U2"},
                {"op": "toggle_think"},
                {"op": "edit_user", "userIndex": 1, "newText": "Edited U2 no think"},
            ],
        )
        edit_on = res["requests"][2]
        self.assertTrue(edit_on["enable_thinking"])
        self.assertEqual(
            edit_on["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
                {"role": "user", "content": "Edited U2"},
            ],
        )
        edit_off = res["requests"][3]
        self.assertFalse(edit_off["enable_thinking"])
        self.assertEqual(
            edit_off["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Edited U2 no think"},
            ],
        )
        self.assertNotIn("reasoning_content", edit_off["messages"][1])

    def test_08_regenerate_assistant_turn_preserves_earlier_reasoning_and_respects_toggle(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["R1"], content_chunks=["A1"]),
                _sse_turn(reasoning_chunks=["R2"], content_chunks=["A2"]),
                _sse_turn(reasoning_chunks=["R2_v2"], content_chunks=["A2_v2"]),
                _sse_turn(content_chunks=["A2_v3"]),
            ],
            steps=[
                {"op": "send", "text": "U1"},
                {"op": "send", "text": "U2"},
                {"op": "regen", "asstIndex": 1},
                {"op": "toggle_think"},
                {"op": "regen", "asstIndex": 1},
            ],
        )
        regen_on = res["requests"][2]
        self.assertTrue(regen_on["enable_thinking"])
        self.assertEqual(
            regen_on["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
                {"role": "user", "content": "U2"},
            ],
        )
        regen_off = res["requests"][3]
        self.assertFalse(regen_off["enable_thinking"])
        self.assertEqual(
            regen_off["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "U2"},
            ],
        )
        self.assertNotIn("reasoning_content", regen_off["messages"][1])

    def test_09_tool_calls_combined_with_reasoning_on_and_off(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(
                    reasoning_chunks=["Need to check weather."],
                    tool_call_chunks=[
                        {"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":'}},
                        {"index": 0, "function": {"arguments": '"Rome"}'}},
                    ],
                ),
                _sse_turn(content_chunks=["It is sunny."]),
                _sse_turn(content_chunks=["Confirmed."]),
            ],
            steps=[
                {"op": "send", "text": "Weather in Rome?"},
                {"op": "send", "text": "Tool result: 24C sunny"},
                {"op": "toggle_think"},
                {"op": "send", "text": "Thanks"},
            ],
        )
        expected_calls = [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Rome"}'}}
        ]
        t2_asst = res["requests"][1]["messages"][1]
        self.assertEqual(
            t2_asst,
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Need to check weather.",
                "tool_calls": expected_calls,
            },
        )
        t3_asst = res["requests"][2]["messages"][1]
        self.assertEqual(
            t3_asst,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": expected_calls,
            },
        )
        self.assertNotIn("reasoning_content", t3_asst)

    def test_10_errored_assistant_turn_excluded_even_with_reasoning(self) -> None:
        seeded_sessions = [
            {
                "id": "s1",
                "title": "Errors",
                "updatedAt": 1000,
                "messages": [
                    {"role": "user", "content": "U1"},
                    {"role": "assistant", "content": "A1", "reasoning": "Valid R1", "error": None},
                    {"role": "user", "content": "U_bad"},
                    {"role": "assistant", "content": "broken", "reasoning": "Error R_bad", "error": "HTTP 500"},
                ],
            }
        ]
        res = self._run_scenario(
            initial_storage={
                "seppia.settings.v1": json.dumps({"enableThinking": True}),
                "seppia.sessions.v1": json.dumps(seeded_sessions),
            },
            chat_plans=[
                {"httpError": {"status": 500, "body": json.dumps({"error": {"message": "Internal failure"}})}},
                _sse_turn(content_chunks=["Recovered"]),
            ],
            steps=[
                {"op": "send", "text": "U2_fail"},
                {"op": "snapshot_dom", "name": "after_http_500"},
                {"op": "send", "text": "U3_ok"},
            ],
        )
        self.assertEqual(res["domChecks"]["after_http_500"]["errBoxes"], ["HTTP 500", "Internal failure"])
        t_ok = res["requests"][1]
        self.assertEqual(
            t_ok["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "Valid R1"},
                {"role": "user", "content": "U_bad"},
                {"role": "user", "content": "U2_fail"},
                {"role": "user", "content": "U3_ok"},
            ],
        )

    def test_11_aborted_stream_with_partial_reasoning_committed_and_handled_cleanly(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(
                    reasoning_chunks=["Partial plan...", " never reached"],
                    content_chunks=["never reached"],
                    pause_after_chunk=1,
                ),
                _sse_turn(content_chunks=["After abort on"]),
                _sse_turn(content_chunks=["After abort off"]),
            ],
            steps=[
                {"op": "send_and_abort", "text": "Solve hard problem", "waitForReasoning": "Partial plan..."},
                {"op": "send", "text": "Keep going"},
                {"op": "toggle_think"},
                {"op": "send", "text": "Now concise"},
            ],
        )
        t2_asst = res["requests"][1]["messages"][1]
        self.assertEqual(
            t2_asst,
            {"role": "assistant", "content": "", "reasoning_content": "Partial plan..."},
        )
        t3_asst = res["requests"][2]["messages"][1]
        self.assertEqual(t3_asst, {"role": "assistant", "content": ""})
        self.assertNotIn("reasoning_content", t3_asst)

    def test_12_localstorage_reload_persistence_preserves_reasoning_and_thinking_setting(self) -> None:
        res = self._run_scenario(
            chat_plans=[
                _sse_turn(reasoning_chunks=["Persisted thought"], content_chunks=["A1"]),
            ],
            steps=[
                {"op": "send", "text": "U1"},
                {
                    "op": "reload",
                    "chatPlans": [_sse_turn(reasoning_chunks=["T2 thought"], content_chunks=["A2"])],
                },
                {"op": "send", "text": "U2"},
                {"op": "toggle_think"},
                {
                    "op": "reload",
                    "chatPlans": [_sse_turn(content_chunks=["A3"])],
                },
                {"op": "send", "text": "U3"},
            ],
        )
        t2 = res["requests"][1]
        self.assertTrue(t2["enable_thinking"])
        self.assertEqual(
            t2["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1", "reasoning_content": "Persisted thought"},
                {"role": "user", "content": "U2"},
            ],
        )
        t3 = res["requests"][2]
        self.assertFalse(t3["enable_thinking"])
        self.assertEqual(
            t3["messages"],
            [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "A2"},
                {"role": "user", "content": "U3"},
            ],
        )
        self.assertNotIn("reasoning_content", t3["messages"][1])
        self.assertNotIn("reasoning_content", t3["messages"][3])

    def test_13_localstorage_quota_fallback_strips_images_but_keeps_reasoning(self) -> None:
        seeded_sessions = [
            {
                "id": "s1",
                "title": "With image",
                "updatedAt": 1000,
                "messages": [
                    {"role": "user", "content": "Inspect", "images": ["data:image/png;base64,QUFB"]},
                ],
            }
        ]
        res = self._run_scenario(
            initial_storage={
                "seppia.settings.v1": json.dumps({"enableThinking": True}),
                "seppia.sessions.v1": json.dumps(seeded_sessions),
            },
            quota_fail_substr={"seppia.sessions.v1": "data:image/png"},
            chat_plans=[
                _sse_turn(reasoning_chunks=["Important reasoning"], content_chunks=["Seen"]),
            ],
            steps=[
                {"op": "send", "text": "Confirm"},
                {
                    "op": "reload",
                    "chatPlans": [_sse_turn(content_chunks=["After reload"])],
                },
                {"op": "send", "text": "Next"},
            ],
        )
        self.assertIn({"op": "quota_throw", "key": "seppia.sessions.v1"}, res["storageEvents"])
        saved = json.loads(res["finalStorage"]["seppia.sessions.v1"])
        self.assertEqual(saved[0]["messages"][0]["images"], [])
        self.assertEqual(saved[0]["messages"][2]["reasoning"], "Important reasoning")
        reloaded_req = res["requests"][1]
        asst_msgs = [m for m in reloaded_req["messages"] if m["role"] == "assistant"]
        self.assertEqual(asst_msgs[0].get("reasoning_content"), "Important reasoning")

    def test_14_system_prompt_and_multimodal_user_messages_coexist_with_assistant_reasoning(self) -> None:
        seeded_sessions = [
            {
                "id": "s1",
                "title": "Vision",
                "updatedAt": 1000,
                "messages": [
                    {"role": "user", "content": "Describe", "images": ["data:image/png;base64,AAAA"]},
                    {"role": "assistant", "content": "A cat.", "reasoning": "Inspecting pixels", "error": None},
                ],
            }
        ]
        res = self._run_scenario(
            initial_storage={
                "seppia.settings.v1": json.dumps({"enableThinking": True}),
                "seppia.sessions.v1": json.dumps(seeded_sessions),
            },
            chat_plans=[_sse_turn(content_chunks=["Orange tabby."])],
            steps=[
                {"op": "set_system", "text": "  Be concise.  "},
                {"op": "send", "text": "What color?"},
            ],
        )
        req = res["requests"][0]
        self.assertEqual(
            req["messages"],
            [
                {"role": "system", "content": "Be concise."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "text", "text": "Describe"},
                    ],
                },
                {"role": "assistant", "content": "A cat.", "reasoning_content": "Inspecting pixels"},
                {"role": "user", "content": "What color?"},
            ],
        )
        self.assertNotIn("reasoning_content", req["messages"][0])
        self.assertNotIn("reasoning_content", req["messages"][1])

    def test_15_legacy_stored_reasoning_content_field_and_corrupted_values_handled(self) -> None:
        seeded_sessions = [
            {
                "id": "s1",
                "title": "Legacy",
                "updatedAt": 1000,
                "messages": [
                    {"role": "user", "content": "U1"},
                    {"role": "assistant", "content": "A1", "reasoning_content": "Imported trace", "error": None},
                    {"role": "user", "content": "U2"},
                    {"role": "assistant", "content": "A2", "reasoning": 12345, "error": None},
                    {"role": "user", "content": "U3"},
                    {
                        "role": "assistant",
                        "content": "A3",
                        "reasoning": "",
                        "reasoning_content": "Fallback trace",
                        "error": None,
                    },
                ],
            }
        ]
        res = self._run_scenario(
            initial_storage={
                "seppia.settings.v1": json.dumps({"enableThinking": True}),
                "seppia.sessions.v1": json.dumps(seeded_sessions),
            },
            chat_plans=[
                _sse_turn(content_chunks=["ok1"]),
                _sse_turn(content_chunks=["ok2"]),
            ],
            steps=[
                {"op": "send", "text": "U4"},
                {"op": "toggle_think"},
                {"op": "send", "text": "U5"},
            ],
        )
        self.assertEqual(res["missingIds"], [])
        t_on = res["requests"][0]["messages"]
        self.assertEqual(t_on[1], {"role": "assistant", "content": "A1", "reasoning_content": "Imported trace"})
        self.assertEqual(t_on[3], {"role": "assistant", "content": "A2"})
        self.assertNotIn("reasoning_content", t_on[3])
        self.assertEqual(t_on[5], {"role": "assistant", "content": "A3", "reasoning_content": "Fallback trace"})

        t_off = res["requests"][1]["messages"]
        for m in t_off:
            if m["role"] == "assistant":
                self.assertNotIn("reasoning_content", m)

    def test_16_admin_memory_view_render_and_synth_map(self) -> None:
        admin_html = (ROOT / "web" / "admin.html").read_text(encoding="utf-8")
        for needle in ("view-memory", "mem-ledger", "layer-grid", "renderMem", "synthMap"):
            self.assertIn(needle, admin_html)
        self.assertNotIn("pk.host.entries", admin_html)
        self.assertNotIn("pk.disk.entries", admin_html)

        parser = _HtmlSnapshotParser()
        parser.feed(admin_html)
        scripts = [s for s in parser.scripts if "function synthMap" in s and "function renderMem" in s]
        self.assertEqual(len(scripts), 1)
        src = scripts[0]
        start = src.index("function synthMap(s)")
        end = src.index("function applyStats(s)")
        snippet = src[start:end]

        js = (
            "const KC = { weights: 'c-ac', moe_cache: 'c-ok', scratch: 'c-wn', kv: 'c-cy', drafter: 'c-in', moe_spill: 'c-wn', ple: 'c-in' };\n"
            "const gb = (b) => `${(b / (1024 ** 3)).toFixed(1)}G`;\n"
            "const nodes = {};\n"
            "const mk = (tag, cls) => ({ tag, cls, children: [], innerHTML: '', textContent: '', classList: { toggle() {} }, append(...a) { this.children.push(...a); }, appendChild(a) { this.children.push(a); } });\n"
            "const $ = (id) => (nodes[id] ||= mk('div', ''));\n"
            "const tx = (id, v) => { $(id).textContent = v; };\n"
            "const ih = (id, v) => { $(id).innerHTML = v; };\n"
            "const led = (el, n, segs) => { el.led = { n, segs }; };\n"
            "const rows = [];\n"
            "const addRow = (tb, cols) => { rows.push(cols); };\n"
            + snippet + "\n"
            "const sFull = { gpu: { name: 'RTX 4090', vram_total_bytes: 24 * (1024 ** 3), vram_used_bytes: 20 * (1024 ** 3) },\n"
            "  memory_map: {\n"
            "    tiers: [\n"
            "      { tier: 'vram', label: 'GPU 0 · RTX 4090', total_bytes: 24 * (1024 ** 3), used_bytes: 20 * (1024 ** 3), floor_bytes: 512 * (1024 ** 2) },\n"
            "      { tier: 'pinned_ram', label: 'Host RAM', total_bytes: 64 * (1024 ** 3), used_bytes: 28 * (1024 ** 3), pinned_bytes: 16 * (1024 ** 3) },\n"
            "      { tier: 'disk', label: 'NVMe L3', total_bytes: 8 * (1024 ** 3), used_bytes: 1 * (1024 ** 3) },\n"
            "    ],\n"
            "    segments: [\n"
            "      { tier: 'vram', kind: 'moe_cache', owner: 'moe.cache', label: 'MoE Hot', used_bytes: 14 * (1024 ** 3), reserved_bytes: 14 * (1024 ** 3), slots_used: 242, slots_max: 256 },\n"
            "      { tier: 'disk', kind: 'kv', owner: 'tier.l3', label: 'KV L3', used_bytes: 1 * (1024 ** 3), reserved_bytes: 8 * (1024 ** 3), slots_used: 3, slots_max: 0 },\n"
            "    ],\n"
            "    layers: [{ l: 0, gpu: 242, total: 256 }, { l: 1, gpu: 241, total: 256 }],\n"
            "  } };\n"
            "renderMem(sFull);\n"
            "const synth = synthMap({\n"
            "  gpu: { name: 'RTX', vram_total_bytes: 16 * (1024 ** 3), vram_used_bytes: 8 * (1024 ** 3) },\n"
            "  kv: { format: 'fp8', bytes: 1 * (1024 ** 3), mapped_pages: 64, reserved_pages: 256 },\n"
            "  system: { ram_total_bytes: 32 * (1024 ** 3), ram_used_bytes: 12 * (1024 ** 3) },\n"
            "  parking: { host: { used_bytes: 512 * (1024 ** 2), budget_bytes: 2 * (1024 ** 3), slots_used: 7 },\n"
            "             disk: { used_bytes: 1 * (1024 ** 3), budget_bytes: 4 * (1024 ** 3), slots_used: 5 } },\n"
            "});\n"
            "console.log(JSON.stringify({ rows, layerCount: nodes['layer-grid'].children.length, layer0: nodes['layer-grid'].children[0].innerHTML, synth }));\n"
        )
        runtime = _find_js_runtime()
        proc = subprocess.run([*runtime, "-e", js], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        self.assertEqual(out["layerCount"], 2)
        self.assertIn("242/256", out["layer0"])
        self.assertEqual(len(out["rows"]), 2)
        self.assertEqual(out["rows"][0][5], "242/256")
        synth_l2 = [seg for seg in out["synth"]["segments"] if seg["owner"] == "tier.l2"][0]
        synth_l3 = [seg for seg in out["synth"]["segments"] if seg["owner"] == "tier.l3"][0]
        self.assertEqual(synth_l2["slots_used"], 7)
        self.assertEqual(synth_l3["slots_used"], 5)

    def test_17_hud_and_admin_spec_draft_k_display(self) -> None:
        _, index_src = _parse_web_index()
        idx_start = index_src.index("function applyStats(s)")
        idx_end = index_src.index("async function pollStats()")
        idx_snippet = index_src[idx_start:idx_end]

        admin_html = (ROOT / "web" / "admin.html").read_text(encoding="utf-8")
        parser = _HtmlSnapshotParser()
        parser.feed(admin_html)
        admin_scripts = [s for s in parser.scripts if "function applyStats(s)" in s]
        self.assertEqual(len(admin_scripts), 1)
        adm_src = admin_scripts[0]
        adm_start = adm_src.index("function applyStats(s)")
        adm_end = adm_src.index("function applySample(s)")
        adm_snippet = adm_src[adm_start:adm_end]

        cases = [
            (
                "active_spec",
                {
                    "model": "m",
                    "queue": {"running": 1, "waiting": 0},
                    "drafter": {"kind": "dflash2"},
                    "live": {"decode_tok_s": 180.0, "spec_draft_k": 15, "spec_tokens_per_round": 3.4},
                    "last_request": {"spec_rounds": 2, "spec_tokens_per_round": 2.0, "spec_draft_tokens_per_round": 7.0},
                },
                {"accept": "accept 3.4× · draft 15", "hidden": False, "hwSpec": "dflash2 · 3.40/rnd · draft 15", "adminSpec": "3.40 tok/rnd · draft 15"},
            ),
            (
                "active_draft_only",
                {
                    "model": "m",
                    "queue": {"running": 1, "waiting": 0},
                    "drafter": {"kind": "dflash2"},
                    "live": {"decode_tok_s": 150.0, "spec_draft_k": 8, "spec_tokens_per_round": 0.0},
                    "last_request": {},
                },
                {"accept": "draft 8", "hidden": False, "hwSpec": "dflash2 · draft 8", "adminSpec": "draft 8"},
            ),
            (
                "active_plain_pause",
                {
                    "model": "m",
                    "queue": {"running": 1, "waiting": 0},
                    "drafter": {"kind": "dflash2"},
                    "live": {"decode_tok_s": 110.0, "spec_draft_k": 0, "spec_tokens_per_round": 2.5},
                    "last_request": {"spec_rounds": 4, "spec_tokens_per_round": 2.5, "spec_draft_tokens_per_round": 7.0},
                },
                {"accept": "draft 0 · plain", "hidden": False, "hwSpec": "dflash2 · draft 0 · plain", "adminSpec": "draft 0 · plain"},
            ),
            (
                "idle_last_request",
                {
                    "model": "m",
                    "queue": {"running": 0, "waiting": 0},
                    "drafter": {"kind": "dflash2"},
                    "live": {"decode_tok_s": 0.0, "spec_draft_k": 0, "spec_tokens_per_round": 0.0},
                    "last_request": {"spec_rounds": 4, "spec_tokens_per_round": 2.75, "spec_draft_tokens_per_round": 7.5},
                },
                {"accept": "accept 2.8× · draft 7.5", "hidden": False, "hwSpec": "dflash2 · 2.75/rnd · draft 7.5", "adminSpec": "2.75 tok/rnd · draft 7.5"},
            ),
            (
                "idle_legacy_no_dpr",
                {
                    "model": "m",
                    "queue": {"running": 0, "waiting": 0},
                    "drafter": {"kind": "mtp"},
                    "live": {},
                    "last_request": {"spec_rounds": 4, "spec_tokens_per_round": 2.75, "spec_draft_tokens_per_round": 0.0},
                },
                {"accept": "accept 2.8×", "hidden": False, "hwSpec": "mtp · 2.75/rnd", "adminSpec": "2.75 tok/rnd"},
            ),
            (
                "no_drafter",
                {
                    "model": "m",
                    "queue": {"running": 1, "waiting": 0},
                    "drafter": {"kind": "none"},
                    "live": {"decode_tok_s": 90.0, "spec_draft_k": 0, "spec_tokens_per_round": 0.0},
                    "last_request": {},
                },
                {"accept": "", "hidden": True, "hwSpec": "off", "adminSpec": "spec off"},
            ),
        ]

        js = (
            "const cases = " + json.dumps(cases) + ";\n"
            "function makeNode() { const cl = new Set(); return { textContent: '', innerHTML: '', title: '', style: {}, dataset: {}, className: '', classList: { toggle(c, f) { if (f === undefined) { cl.has(c) ? cl.delete(c) : cl.add(c); } else if (f) cl.add(c); else cl.delete(c); }, contains(c) { return cl.has(c); } } }; }\n"
            "function runIndex(payload) {\n"
            "  const nodes = {}; const $ = (id) => (nodes[id] ||= makeNode());\n"
            "  const txt = (id, v) => { $(id).textContent = v; };\n"
            "  let lastStats = null, model = '', hasVision = false, controller = null, hudLive = false, hudLastTurn = null, serverDefaults = {};\n"
            "  const emptyMetaEl = makeNode();\n"
            "  const setStatus = () => {}; const shortGpu = (v) => v || '—'; const shortCpu = (v) => v || '—';\n"
            "  const setBar = () => {}; const fmtGbPair = () => ''; const fmtTok = (v) => String(v); const fmtBytes = (v) => String(v);\n"
            "  const updateHudDecode = () => {}; const syncSettings = () => {}; const renderConnect = () => {};\n"
            "  $('connect-modal').classList.toggle('hidden', true);\n"
            + idx_snippet + "\n"
            "  applyStats(payload);\n"
            "  return { accept: $('hud-accept').textContent, hidden: $('hud-accept').classList.contains('hidden'), hwSpec: $('hw-spec').textContent };\n"
            "}\n"
            "function runAdmin(payload) {\n"
            "  const nodes = {}; const $ = (id) => (nodes[id] ||= makeNode());\n"
            "  const tx = (id, v) => { $(id).textContent = v; };\n"
            "  const ih = (id, v) => { $(id).innerHTML = v; };\n"
            "  const gb = (b) => `${(b / (1024 ** 3)).toFixed(1)}G`;\n"
            "  const led = () => {}; const renderMem = () => {}; const updCore = () => {};\n"
            "  const document = { querySelectorAll: () => [] };\n"
            "  const frozen = false, draining = false;\n"
            + adm_snippet + "\n"
            "  applyStats(payload);\n"
            "  return { adminSpec: $('m-spec').textContent };\n"
            "}\n"
            "const results = {};\n"
            "for (const [name, payload] of cases) {\n"
            "  results[name] = Object.assign(runIndex(payload), runAdmin(payload));\n"
            "}\n"
            "console.log(JSON.stringify(results));\n"
        )
        runtime = _find_js_runtime()
        proc = subprocess.run([*runtime, "-e", js], capture_output=True, text=True, check=True)
        got = json.loads(proc.stdout)
        for name, _, expected in cases:
            self.assertEqual(got[name], expected, msg=f"case={name}")


if __name__ == "__main__":
    unittest.main()
