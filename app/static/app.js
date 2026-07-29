const apiBaseInput = document.getElementById("apiBase");
const sessionIdInput = document.getElementById("sessionId");
const statusInput = document.getElementById("status");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const messagesEl = document.getElementById("messages");
const replayOutput = document.getElementById("replayOutput");
const replayMeta = document.getElementById("replayMeta");
const replayBtn = document.getElementById("replayBtn");
const healthBtn = document.getElementById("healthBtn");
const newSessionBtn = document.getElementById("newSessionBtn");

const baseFromLocation = `${window.location.protocol}//${window.location.host}`;
const savedApiBase = localStorage.getItem("agent_api_base") || baseFromLocation;
apiBaseInput.value = savedApiBase;

let activeAssistantNode = null;

function setStatus(text) {
  statusInput.value = text;
}

function apiBase() {
  const value = (apiBaseInput.value || "").trim();
  return value.replace(/\/$/, "");
}

function appendMessage(role, content) {
  const node = document.createElement("article");
  node.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;
  node.textContent = content;
  messagesEl.appendChild(node);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return node;
}

function updateAssistantDelta(delta) {
  if (!activeAssistantNode) {
    activeAssistantNode = appendMessage("assistant", "");
  }
  activeAssistantNode.textContent += delta;
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function createSession() {
  setStatus("Creating session...");
  const response = await fetch(`${apiBase()}/sessions`, { method: "POST" });
  if (!response.ok) {
    throw new Error(`session_create_failed: ${response.status}`);
  }
  const payload = await response.json();
  sessionIdInput.value = payload.session_id;
  setStatus("Session ready");
}

async function ensureSession() {
  if (sessionIdInput.value.trim()) {
    return;
  }
  await createSession();
}

function parseSseChunk(chunkText) {
  const lines = chunkText.split(/\r?\n/);
  return lines
    .map((line) => line.trim())
    .filter((line) => line.startsWith("data: "))
    .map((line) => line.slice(6).trim())
    .filter(Boolean)
    .map((line) => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

async function streamChat(message) {
  activeAssistantNode = null;
  appendMessage("user", message);

  setStatus("Streaming...");
  const response = await fetch(`${apiBase()}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionIdInput.value.trim() || null,
      message,
    }),
  });

  if (!response.ok || !response.body) {
    const text = await response.text();
    throw new Error(`chat_stream_failed: ${response.status} ${text}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let done = false;
  let buffer = "";

  while (!done) {
    const result = await reader.read();
    done = result.done;
    if (result.value) {
      buffer += decoder.decode(result.value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";

      for (const part of parts) {
        const events = parseSseChunk(part);
        for (const event of events) {
          if (event.type === "session" && event.session_id) {
            sessionIdInput.value = event.session_id;
          }
          if (event.type === "assistant_delta" && event.content) {
            updateAssistantDelta(event.content);
          }
          if (event.type === "assistant_final") {
            activeAssistantNode = null;
          }
          if (event.type === "error") {
            throw new Error(event.message || "runtime_error");
          }
        }
      }
    }
  }

  setStatus("Idle");
}

async function loadReplay() {
  const sessionId = sessionIdInput.value.trim();
  if (!sessionId) {
    throw new Error("missing_session_id");
  }

  setStatus("Loading replay...");
  const response = await fetch(`${apiBase()}/sessions/${sessionId}/replay`);
  const payload = await response.json();

  if (!response.ok) {
    throw new Error(payload?.detail?.message || `replay_failed: ${response.status}`);
  }

  replayMeta.textContent = `messages=${payload.summary.message_count}, events=${payload.summary.event_count}, valid=${payload.valid}`;
  replayOutput.textContent = JSON.stringify(payload.summary, null, 2);
  setStatus("Idle");
}

async function checkHealth() {
  setStatus("Checking health...");
  const response = await fetch(`${apiBase()}/health`);
  if (!response.ok) {
    throw new Error(`health_failed: ${response.status}`);
  }
  const payload = await response.json();
  setStatus(payload.status === "ok" ? "Healthy" : "Unhealthy");
}

function setBusy(disabled) {
  for (const button of document.querySelectorAll("button")) {
    button.disabled = disabled;
  }
}

function setup() {
  apiBaseInput.addEventListener("change", () => {
    localStorage.setItem("agent_api_base", apiBase());
  });

  chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = messageInput.value.trim();
    if (!message) {
      return;
    }

    try {
      setBusy(true);
      await ensureSession();
      await streamChat(message);
      messageInput.value = "";
    } catch (error) {
      setStatus("Error");
      appendMessage("assistant", `Error: ${String(error.message || error)}`);
    } finally {
      setBusy(false);
    }
  });

  replayBtn.addEventListener("click", async () => {
    try {
      setBusy(true);
      await loadReplay();
    } catch (error) {
      setStatus("Error");
      replayOutput.textContent = String(error.message || error);
    } finally {
      setBusy(false);
    }
  });

  healthBtn.addEventListener("click", async () => {
    try {
      setBusy(true);
      await checkHealth();
    } catch (error) {
      setStatus("Error");
      appendMessage("assistant", `Error: ${String(error.message || error)}`);
    } finally {
      setBusy(false);
    }
  });

  newSessionBtn.addEventListener("click", async () => {
    try {
      setBusy(true);
      await createSession();
      replayOutput.textContent = "";
      replayMeta.textContent = "No replay loaded";
      appendMessage("assistant", "Started a new session.");
    } catch (error) {
      setStatus("Error");
      appendMessage("assistant", `Error: ${String(error.message || error)}`);
    } finally {
      setBusy(false);
    }
  });

  setStatus("Idle");
}

setup();
