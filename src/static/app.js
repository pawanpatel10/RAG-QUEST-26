const providerSelect = document.getElementById("provider-select");
const providerNote = document.getElementById("provider-note");
const modelGroup = document.getElementById("model-group");
const modelInput = document.getElementById("model-input");
const apikeyGroup = document.getElementById("apikey-group");
const apikeyInput = document.getElementById("apikey-input");
const indexPill = document.getElementById("index-pill");
const indexStats = document.getElementById("index-stats");
const rebuildBtn = document.getElementById("rebuild-btn");
const chatStream = document.getElementById("chat-stream");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const evidenceList = document.getElementById("evidence-list");
const evidenceCount = document.getElementById("evidence-count");
const toggleEvidenceBtn = document.getElementById("toggle-evidence-btn");
const closeDrawerBtn = document.getElementById("close-drawer-btn");
const appShell = document.querySelector(".app-shell");

let providersCache = [];
let chatHistory = [];

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInline(escapedLine) {
  let s = escapedLine;
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return s;
}

function renderFormattedAnswer(rawText) {
  const escaped = escapeHtml(rawText);
  const lines = escaped.split("\n");
  const out = [];
  let inUl = false;
  let inOl = false;
  let tableRows = [];

  function closeLists() {
    if (inUl) {
      out.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      out.push("</ol>");
      inOl = false;
    }
  }

  function flushTable() {
    if (!tableRows.length) return;
    let html = '<div class="md-table-wrap"><table class="md-table">';
    tableRows.forEach((cells, idx) => {
      if (idx === 1 && cells.every((c) => /^[:\-]+$/.test(c))) {
        return;
      }
      const tag = idx === 0 ? "th" : "td";
      html += "<tr>" + cells.map((c) => `<${tag}>${formatInline(c)}</${tag}>`).join("") + "</tr>";
    });
    html += "</table></div>";
    out.push(html);
    tableRows = [];
  }

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();

    if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
      closeLists();
      const cells = trimmed
        .slice(1, -1)
        .split("|")
        .map((c) => c.trim());
      tableRows.push(cells);
      continue;
    } else {
      flushTable();
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      closeLists();
      const cls = headingMatch[1].length <= 2 ? "ans-h3" : "ans-h4";
      out.push(`<div class="${cls}">${formatInline(headingMatch[2])}</div>`);
      continue;
    }

    if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
      if (inOl) {
        out.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        out.push('<ul class="ans-list">');
        inUl = true;
      }
      out.push(`<li>${formatInline(trimmed.slice(2))}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) {
        out.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        out.push('<ol class="ans-list">');
        inOl = true;
      }
      out.push(`<li>${formatInline(olMatch[1])}</li>`);
      continue;
    }

    closeLists();
    if (trimmed !== "") {
      out.push(`<p class="ans-p">${formatInline(trimmed)}</p>`);
    }
  }

  flushTable();
  closeLists();
  return out.join("");
}

function getEnabledSources() {
  return Array.from(document.querySelectorAll('.checkbox-list input[type="checkbox"]:checked')).map(
    (el) => el.value
  );
}

function updateProviderUI() {
  const selected = providersCache.find((p) => p.id === providerSelect.value);
  if (!selected) return;
  modelInput.value = selected.default_model;
  if (selected.id === "extractive") {
    providerNote.textContent = selected.notes;
    modelGroup.classList.add("hidden");
    apikeyGroup.classList.add("hidden");
  } else if (selected.id === "ollama") {
    providerNote.textContent = selected.notes;
    modelGroup.classList.remove("hidden");
    apikeyGroup.classList.add("hidden");
  } else if (selected.configured_in_env) {
    providerNote.textContent = "Using API key configured in .env.";
    modelGroup.classList.remove("hidden");
    apikeyGroup.classList.add("hidden");
    apikeyInput.value = "";
  } else {
    providerNote.textContent = selected.notes;
    modelGroup.classList.remove("hidden");
    apikeyGroup.classList.remove("hidden");
    apikeyInput.placeholder = "Paste free API key (or set in .env)";
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.index_ready && data.manifest) {
      indexPill.textContent = "Ready";
      indexPill.className = "status-dot ready";
      indexStats.textContent = `${data.manifest.total_chunks} chunks · ${data.manifest.unique_files} files`;
    } else {
      indexPill.textContent = "Not built";
      indexPill.className = "status-dot warn";
      indexStats.textContent = "0 chunks";
    }
  } catch (err) {
    indexPill.textContent = "Offline";
    indexPill.className = "status-dot err";
  }
}

async function loadProviders() {
  try {
    const res = await fetch("/api/providers");
    const data = await res.json();
    providersCache = data.providers || [];
    providerSelect.innerHTML = providersCache
      .map((p) => {
        const extra = p.id === "ollama" && !p.available ? " (Not running)" : "";
        return `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}${extra}</option>`;
      })
      .join("");
    providerSelect.value = data.default_provider || "extractive";
    updateProviderUI();
  } catch (err) {
    providerNote.textContent = "Failed to load providers.";
  }
}

function renderEvidenceDrawer(evidence) {
  const list = evidence || [];
  evidenceCount.textContent = String(list.length);
  if (!list.length) {
    evidenceList.innerHTML = `<p class="empty-note">No matching source excerpts for this turn.</p>`;
    return;
  }
  evidenceList.innerHTML = list
    .map(
      (ev) => `
      <div class="evidence-card">
        <div class="ev-head">
          <span class="ev-cit">${escapeHtml(ev.citation_id)}</span>
          <span class="ev-score">${escapeHtml(ev.source_type)} · ${Number(ev.score).toFixed(2)}</span>
        </div>
        <div class="ev-title">${escapeHtml(ev.title)}</div>
        <div class="ev-body">${escapeHtml(ev.text)}</div>
      </div>
    `
    )
    .join("");
}

function removeWelcomeCard() {
  const card = chatStream.querySelector(".welcome-card");
  if (card) card.remove();
}

function appendUserMessage(text) {
  removeWelcomeCard();
  const div = document.createElement("div");
  div.className = "msg msg-user";
  div.innerHTML = `<div class="msg-user-bubble">${escapeHtml(text)}</div>`;
  chatStream.appendChild(div);
  chatStream.scrollTop = chatStream.scrollHeight;
}

function appendAssistantMessage(data) {
  const v = data.verification || {};
  let statusCls = "partial";
  let statusLabel = "Partially grounded";
  if (v.status === "verified") {
    statusCls = "verified";
    statusLabel = `Verified (${Math.round((v.grounding_score || 1) * 100)}%)`;
  } else if (v.status === "abstained") {
    statusCls = "";
    statusLabel = "Abstained";
  } else if (v.status === "unverified") {
    statusCls = "unverified";
    statusLabel = "Unverified";
  }

  const div = document.createElement("div");
  div.className = "msg msg-assistant";
  const evCount = (data.evidence || []).length;
  div.innerHTML = `
    <div class="msg-body">${renderFormattedAnswer(data.answer || "")}</div>
    <div class="msg-footer">
      <span class="verify-tag ${statusCls}">${statusLabel}</span>
      <button type="button" class="link-btn inspect-sources-btn">${evCount} source${evCount === 1 ? "" : "s"}</button>
    </div>
  `;

  const inspectBtn = div.querySelector(".inspect-sources-btn");
  inspectBtn.addEventListener("click", () => {
    renderEvidenceDrawer(data.evidence || []);
    appShell.classList.remove("drawer-collapsed");
  });

  chatStream.appendChild(div);
  chatStream.scrollTop = chatStream.scrollHeight;
}

async function sendQuestion(question) {
  const q = question.trim();
  if (!q) return;

  appendUserMessage(q);
  questionInput.value = "";
  questionInput.style.height = "auto";
  sendBtn.disabled = true;
  sendBtn.textContent = "...";

  try {
    const payload = {
      question: q,
      provider: providerSelect.value,
      api_key: apikeyInput.value.trim() || null,
      model: modelInput.value.trim() || null,
      enabled_sources: getEnabledSources(),
      history: chatHistory.slice(-4),
    };
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Request failed");
    }
    chatHistory.push({ role: "user", content: q });
    chatHistory.push({ role: "assistant", content: data.answer });
    appendAssistantMessage(data);
    renderEvidenceDrawer(data.evidence || []);
  } catch (err) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `<p class="ans-p" style="color:var(--err);">${escapeHtml(err.message)}</p>`;
    chatStream.appendChild(div);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Send";
  }
}

providerSelect.addEventListener("change", updateProviderUI);

rebuildBtn.addEventListener("click", async () => {
  rebuildBtn.disabled = true;
  rebuildBtn.textContent = "Building...";
  try {
    const res = await fetch("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_comms: true, force: true }),
    });
    if (!res.ok) throw new Error("Ingest failed");
    await loadHealth();
  } catch (err) {
    alert(err.message);
  } finally {
    rebuildBtn.disabled = false;
    rebuildBtn.textContent = "Rebuild Index";
  }
});

toggleEvidenceBtn.addEventListener("click", () => {
  appShell.classList.toggle("drawer-collapsed");
});

closeDrawerBtn.addEventListener("click", () => {
  appShell.classList.add("drawer-collapsed");
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(questionInput.value);
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = Math.min(questionInput.scrollHeight, 140) + "px";
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion(questionInput.value);
  }
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendQuestion(btn.dataset.q);
  });
});

loadHealth();
loadProviders();
