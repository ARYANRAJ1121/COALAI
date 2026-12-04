/* COALAI console — client logic. No framework, no inline handlers, no innerHTML. */
(() => {
  "use strict";

  const KEY_STORAGE = "coalai.console.apiKey";
  const STATUS_INTERVAL_MS = 30000;
  const STICK_THRESHOLD_PX = 80;

  const $ = (id) => document.getElementById(id);
  const els = {
    connectForm: $("connect-form"),
    apiKey: $("api-key"),
    remember: $("remember"),
    model: $("model"),
    modelLabel: $("model-label"),
    stream: $("stream"),
    clear: $("clear"),
    thread: $("thread"),
    empty: $("empty"),
    composer: $("composer"),
    input: $("input"),
    send: $("send"),
    stop: $("stop"),
    status: $("status"),
    statusText: $("status-text"),
    toast: $("toast"),
    loadModels: $("load-models"),
  };

  const state = {
    connected: false,
    busy: false,
    history: [],
    controller: null,
    stickToBottom: true,
    toastTimer: null,
  };

  // ── Helpers ─────────────────────────────────────────────

  class HttpError extends Error {}

  async function readJson(res) {
    try {
      return await res.json();
    } catch {
      return {};
    }
  }

  function errorMessage(body, res) {
    if (res.status === 401) return "That API key was rejected.";
    if (res.status === 403) return "This key is not allowed to do that.";
    if (res.status === 429) return "Rate limit reached. Wait a moment and try again.";
    if (res.status === 402) return "Budget limit reached for this key.";
    const msg = body && body.error && body.error.message;
    return msg || `Request failed (${res.status}).`;
  }

  function apiKey() {
    return els.apiKey.value.trim();
  }

  function authHeaders() {
    return { Authorization: `Bearer ${apiKey()}` };
  }

  function toast(message, kind = "info") {
    els.toast.textContent = message;
    els.toast.dataset.kind = kind;
    els.toast.hidden = false;
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => { els.toast.hidden = true; }, 4000);
  }

  function setStatus(kind, text) {
    els.status.dataset.state = kind;
    els.statusText.textContent = text;
  }

  // ── Gateway status ──────────────────────────────────────

  async function checkStatus() {
    try {
      const res = await fetch("/ready", { cache: "no-store" });
      const body = await readJson(res);
      if (res.ok && body.status === "ready") {
        setStatus("ok", "Online");
      } else {
        setStatus("down", "Degraded");
      }
    } catch {
      setStatus("down", "Offline");
    }
  }

  // ── Connection and models ───────────────────────────────

  function setConnected(on) {
    state.connected = on;
    els.model.disabled = !on;
    els.input.disabled = !on;
    updateSendState();
  }

  async function connect(event) {
    event.preventDefault();
    const key = apiKey();
    if (!key) {
      toast("Enter your API key to connect.", "error");
      els.apiKey.focus();
      return;
    }

    els.loadModels.disabled = true;
    els.loadModels.textContent = "Connecting…";
    try {
      const res = await fetch("/v1/models", { headers: authHeaders(), cache: "no-store" });
      const body = await readJson(res);
      if (!res.ok) throw new HttpError(errorMessage(body, res));

      const models = Array.isArray(body.data) ? body.data : [];
      populateModels(models);
      setConnected(models.length > 0);
      if (models.length === 0) {
        toast("Connected, but this key has no models available.", "error");
      } else {
        toast(`Connected · ${models.length} model${models.length === 1 ? "" : "s"} available.`);
        if (els.remember.checked) sessionStorage.setItem(KEY_STORAGE, key);
        els.input.focus();
      }
    } catch (err) {
      setConnected(false);
      populateModels([]);
      toast(err instanceof HttpError ? err.message : "Could not reach the gateway.", "error");
    } finally {
      els.loadModels.disabled = false;
      els.loadModels.textContent = state.connected ? "Reconnect" : "Connect";
    }
  }

  function populateModels(models) {
    els.model.replaceChildren();
    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No models available";
      els.model.append(opt);
    }
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.id;
      els.model.append(opt);
    }
    syncModelLabel();
  }

  function syncModelLabel() {
    els.modelLabel.textContent = els.model.value ? els.model.value : "No model selected";
  }

  // ── Conversation rendering ──────────────────────────────

  function removeEmptyState() {
    if (els.empty && els.empty.isConnected) els.empty.remove();
  }

  function addMessage(role, text) {
    removeEmptyState();
    const row = document.createElement("div");
    row.className = `message ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const content = document.createElement("div");
    content.className = "content";
    content.textContent = text;
    bubble.append(content);
    row.append(bubble);
    els.thread.append(row);
    scrollIfSticking(true);
    return { row, bubble, content };
  }

  function setMeta(message, pills) {
    let meta = message.bubble.querySelector(".meta");
    if (!meta) {
      meta = document.createElement("div");
      meta.className = "meta";
      message.bubble.append(meta);
    }
    meta.replaceChildren();
    for (const label of pills) {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = label;
      meta.append(pill);
    }
  }

  function markError(message, text) {
    message.row.classList.add("error");
    message.content.textContent = text;
    message.content.classList.remove("typing");
  }

  function scrollIfSticking(force = false) {
    if (force || state.stickToBottom) {
      els.thread.scrollTop = els.thread.scrollHeight;
    }
  }

  els.thread.addEventListener("scroll", () => {
    const distance = els.thread.scrollHeight - els.thread.scrollTop - els.thread.clientHeight;
    state.stickToBottom = distance < STICK_THRESHOLD_PX;
  });

  // ── Sending ─────────────────────────────────────────────

  function updateSendState() {
    const hasText = els.input.value.trim().length > 0;
    els.send.disabled = !state.connected || state.busy || !hasText || !els.model.value;
  }

  function setBusy(on) {
    state.busy = on;
    els.stop.hidden = !on;
    els.clear.disabled = on;
    els.input.disabled = on || !state.connected;
    updateSendState();
  }

  async function send() {
    const text = els.input.value.trim();
    const model = els.model.value;
    if (!text || !model || state.busy || !state.connected) return;

    els.input.value = "";
    autosize();
    state.history.push({ role: "user", content: text });
    addMessage("user", text);

    const reply = addMessage("assistant", "");
    reply.content.classList.add("typing");
    state.stickToBottom = true;

    const body = {
      model,
      messages: state.history.slice(),
      stream: els.stream.checked,
    };

    state.controller = new AbortController();
    setBusy(true);
    let partial = "";
    try {
      if (body.stream) {
        partial = await streamReply(body, reply, state.controller.signal);
      } else {
        partial = await bufferedReply(body, reply, state.controller.signal);
      }
      state.history.push({ role: "assistant", content: partial });
    } catch (err) {
      if (err.name === "AbortError") {
        // Keep whatever streamed before the stop so the next turn has that context.
        const partialText = reply.content.textContent;
        if (partialText) {
          state.history.push({ role: "assistant", content: partialText });
        } else {
          reply.content.textContent = "Stopped.";
        }
      } else {
        // Drop the failed user turn so a retry starts from a clean history,
        // and put the text back so the user can resend without retyping.
        state.history.pop();
        if (!els.input.value) {
          els.input.value = text;
          autosize();
        }
        markError(reply, err instanceof HttpError ? err.message : "Could not reach the gateway.");
      }
    } finally {
      reply.content.classList.remove("typing");
      state.controller = null;
      setBusy(false);
      els.input.focus();
      scrollIfSticking();
    }
  }

  async function bufferedReply(body, reply, signal) {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
      cache: "no-store",
    });
    const data = await readJson(res);
    if (!res.ok) throw new HttpError(errorMessage(data, res));

    const content = (data.choices && data.choices[0] && data.choices[0].message?.content) || "";
    reply.content.textContent = content;

    const usage = data.usage || {};
    const pills = [];
    if (usage.prompt_tokens != null) pills.push(`${usage.prompt_tokens} in`);
    if (usage.completion_tokens != null) pills.push(`${usage.completion_tokens} out`);
    const reason = data.coalai && data.coalai.routing_reason;
    if (reason) pills.push(reason);
    if (pills.length) setMeta(reply, pills);
    return content;
  }

  async function streamReply(body, reply, signal) {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
      cache: "no-store",
    });
    if (!res.ok) {
      const data = await readJson(res);
      throw new HttpError(errorMessage(data, res));
    }
    if (!res.body) throw new HttpError("This browser cannot read streamed responses.");

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let text = "";
    let finished = false;

    try {
      while (!finished) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (!line.startsWith("data:")) continue;

          const payload = line.slice(5).trim();
          if (payload === "[DONE]") {
            finished = true;
            break;
          }
          let chunk;
          try {
            chunk = JSON.parse(payload);
          } catch {
            continue;
          }
          if (chunk.error) throw new HttpError(chunk.error.message || "The stream failed.");

          const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta?.content;
          if (delta) {
            text += delta;
            reply.content.textContent = text;
            scrollIfSticking();
          }
        }
      }
    } finally {
      reader.cancel().catch(() => {});
    }

    if (!text) {
      throw new HttpError("The model returned no text. Try again or pick another model.");
    }
    setMeta(reply, [`${els.model.value}`, "streamed"]);
    return text;
  }

  // ── Input behaviour ─────────────────────────────────────

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = `${Math.min(els.input.scrollHeight, 200)}px`;
  }

  els.input.addEventListener("input", () => {
    autosize();
    updateSendState();
  });

  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!els.send.disabled) send();
    }
  });

  els.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });

  els.stop.addEventListener("click", () => {
    if (state.controller) state.controller.abort();
  });

  els.clear.addEventListener("click", () => {
    if (state.busy) return;
    state.history = [];
    els.thread.replaceChildren(els.empty);
    els.input.focus();
  });

  els.model.addEventListener("change", () => {
    syncModelLabel();
    updateSendState();
  });

  els.connectForm.addEventListener("submit", connect);

  els.remember.addEventListener("change", () => {
    if (!els.remember.checked) sessionStorage.removeItem(KEY_STORAGE);
  });

  // ── Boot ────────────────────────────────────────────────

  function boot() {
    const saved = sessionStorage.getItem(KEY_STORAGE);
    if (saved) {
      els.apiKey.value = saved;
      els.remember.checked = true;
      connect(new Event("submit", { cancelable: true }));
    }
    checkStatus();
    setInterval(checkStatus, STATUS_INTERVAL_MS);
    updateSendState();
  }

  boot();
})();
