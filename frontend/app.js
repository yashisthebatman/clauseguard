"use strict";

const $ = (s) => document.querySelector(s);
const state = { fy: "2025-26", status: "active", meta: null, streaming: false };

function segmented(groupId, attr, fallback) {
  const group = $(groupId);
  group.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    group.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state[attr] = btn.dataset[attr === "fy" ? "fy" : "status"];
  });
  return fallback;
}
segmented("#fy-group", "fy", "2025-26");
segmented("#status-group", "status", "active");

function setSegmented(groupId, attr, value) {
  const group = $(groupId);
  let found = false;
  group.querySelectorAll("button").forEach((b) => {
    const on = b.dataset[attr] === value;
    b.classList.toggle("active", on);
    if (on) found = true;
  });
  if (found) state[attr === "fy" ? "fy" : "status"] = value;
}

document.querySelectorAll(".example").forEach((el) => {
  el.addEventListener("click", () => {
    $("#question").value = el.textContent.trim();
    updateCharCount();
    if (el.dataset.fy) setSegmented("#fy-group", "fy", el.dataset.fy);
    if (el.dataset.status) setSegmented("#status-group", "status", el.dataset.status);
    if (el.dataset.docType) $("#doc-type").value = el.dataset.docType;
    $("#question").focus();
  });
});

function updateCharCount() {
  $("#char-count").textContent = `${$("#question").value.length} / 2000`;
}
$("#question").addEventListener("input", updateCharCount);
updateCharCount();

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function renderAnswer(raw, citations, streaming) {
  const verified = new Set((citations || [])
    .filter((c) => c.verified)
    .map((c) => `${c.source_file}|${c.section_ref}|p.${c.page_number}`));
  let html = escapeHtml(raw);
  // light markdown: tables + paragraphs
  html = html.replace(/(\|.+\|\n\|[-| ]+\|\n(?:\|.+\|\n?)+)/g, (block) => {
    const rows = block.trim().split("\n").map((r) => r.split("|").slice(1, -1).map((c) => c.trim()));
    const [head, , ...body] = rows;
    const thead = "<tr>" + head.map((c) => `<th>${c}</th>`).join("") + "</tr>";
    const tbody = body.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("");
    return `<table><thead>${thead}</thead><tbody>${tbody}</tbody></table>`;
  });
  html = html.replace(/\[([^\]|]+)\|\s*([^\]|]+?)\s*\|\s*p\.?\s*(\d+)\s*\]/g, (m, src, sec, page) => {
    const key = `${src.trim()}|${sec.trim()}|p.${page}`;
    const ok = verified.has(key) || !citations;
    return `<button type="button" class="cite${ok ? "" : " bad"}" data-src="${escapeAttr(src.trim())}" data-sec="${escapeAttr(sec.trim())}">${escapeHtml(sec.trim())} · p.${page}</button>`;
  });
  html = html.split(/\n{2,}/).map((p) => (p.trim().startsWith("<table") ? p : `<p>${p}</p>`)).join("");
  $("#answer-body").innerHTML = html + (streaming ? '<span class="caret"></span>' : "");
  $("#sheet").classList.remove("sheet-empty");
  bindCitationClicks();
}

function bindCitationClicks() {
  document.querySelectorAll(".cite").forEach((el) => {
    el.addEventListener("click", () => {
      const cards = [...document.querySelectorAll(".chunk-card")];
      cards.forEach((c) => c.classList.remove("highlight"));
      const match = cards.find((c) =>
        c.dataset.source === el.dataset.src.trim() && c.dataset.section.toLowerCase() === el.dataset.sec.trim().toLowerCase());
      const target = match || cards.find((c) => c.dataset.source === el.dataset.src.trim());
      if (target) {
        target.classList.add("highlight");
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
  });
}

function bar(label, value, max, cls) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return `<span class="lab">${label}</span><span class="bar ${cls}"><i style="width:${pct.toFixed(1)}%"></i></span><span class="val">${value.toFixed(3)}</span>`;
}

function renderChunks(chunks) {
  const wrap = $("#chunks");
  $("#inspector-count").textContent = chunks.length
    ? `${chunks.length} passage${chunks.length > 1 ? "s" : ""} after reranking`
    : "nothing retrieved";
  if (!chunks.length) { wrap.innerHTML = ""; return; }
  const maxBm25 = Math.max(...chunks.map((c) => c.bm25_score), 0.0001);
  const maxDense = Math.max(...chunks.map((c) => c.dense_score), 0.0001);
  const maxRrf = Math.max(...chunks.map((c) => c.rrf_score), 0.0001);
  const maxRerank = Math.max(...chunks.map((c) => c.rerank_score), 0.0001);
  wrap.innerHTML = chunks.map((c, i) => `
    <article class="chunk-card" data-source="${escapeAttr(c.source_file)}" data-section="${escapeAttr(c.section_ref)}">
      <div class="chunk-top">
        <span class="chunk-section">${i + 1}. ${escapeHtml(c.section_ref)}</span>
        <span class="tags">
          <span class="tag">FY ${escapeHtml(c.effective_fy)}</span>
          <span class="tag ${c.status === "superseded" ? "superseded" : ""}">${escapeHtml(c.status)}</span>
          <span class="tag">${escapeHtml(c.chunk_type)}</span>
          <span class="tag">p.${c.page_number}</span>
          <span class="tag">${escapeHtml(c.source_file)}</span>
        </span>
      </div>
      <p class="chunk-text">${escapeHtml(c.text)}</p>
      <div class="scores">
        ${bar("rerank", c.rerank_score, maxRerank, "rerank")}
        ${bar("BM25", c.bm25_score, maxBm25, "bm25")}
        ${bar("dense", c.dense_score, maxDense, "")}
        ${bar("RRF", c.rrf_score, maxRrf, "")}
      </div>
    </article>`).join("");
}

function renderMeta(meta) {
  const el = $("#meta-strip");
  if (!meta) { el.classList.add("hidden"); return; }
  el.classList.remove("hidden");
  const items = [
    `confidence <b>${meta.confidence.toFixed(3)}</b>`,
    `latency <b>${meta.latency_ms.toFixed(0)} ms</b>`,
    `provider <b>${meta.provider}</b>`,
    meta.cache_hit ? `<span class="warn">cache hit</span>` : `cache <b>miss</b>`,
    `tokens <b>${meta.prompt_tokens}/${meta.completion_tokens}</b>`,
    `citations <b>${meta.citations.filter((c) => c.verified).length}/${meta.citations.length} verified</b>`,
  ];
  if (meta.hallucinated_citations) items.push(`<span class="warn">${meta.hallucinated_citations} hallucinated stripped</span>`);
  if (meta.abstained) items.push(`<span class="warn">abstained — evidence insufficient</span>`);
  el.innerHTML = items.map((i) => `<span>${i}</span>`).join("");
  $("#cite-tip").classList.toggle("hidden", !(meta.citations && meta.citations.length));
  $("#stamp").classList.toggle("hidden", !meta.abstained);
  $("#provider-label").textContent = `${meta.provider} · ${meta.model || ""}`;
}

async function ask() {
  const query = $("#question").value.trim();
  if (query.length < 3 || state.streaming) return;
  state.streaming = true;
  const btn = $("#ask");
  btn.disabled = true; btn.textContent = "Retrieving…";
  $("#stamp").classList.add("hidden");
  $("#meta-strip").classList.add("hidden");
  const body = {
    query,
    effective_fy: state.fy,
    status: state.status,
    doc_type: $("#doc-type").value === "all" ? null : $("#doc-type").value,
    use_cache: true,
  };
  try {
    const resp = await fetch("/query/stream", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok || !resp.body) throw new Error("stream unavailable");
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", deltaText = "", done = false;
    while (!done) {
      const { value, value: chunk, done: streamDone } =
        await reader.read().catch(() => ({ done: true }));
      buffer += decoder.decode(chunk, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const ev of events) {
        const lines = ev.split("\n");
        const name = (lines.find((l) => l.startsWith("event:")) || "").slice(6).trim();
        const dataLine = lines.find((l) => l.startsWith("data:"));
        if (!dataLine) continue;
        const data = JSON.parse(dataLine.slice(5).trim());
        if (name === "token") {
          deltaText = data.delta;
          renderAnswer(deltaText, null, true);
        } else if (name === "meta") {
          state.meta = data;
          renderAnswer(data.answer, data.citations, false);
          renderChunks(data.chunks);
          renderMeta(data);
        } else if (name === "error") {
          throw new Error(data.error);
        }
      }
      if (streamDone) done = true;
    }
    if (!state.meta) throw new Error("no answer received");
  } catch (err) {
    // Fallback: plain /query
    try {
      const resp = await fetch("/query", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      state.meta = data;
      renderAnswer(data.answer, data.citations, false);
      renderChunks(data.chunks);
      renderMeta(data);
    } catch (e2) {
      $("#answer-body").innerHTML = `<p>Could not reach the ClauseGuard API. Start it with <b>make serve</b> and try again.</p>`;
    }
  } finally {
    state.streaming = false;
    state.meta = state.meta || null;
    btn.disabled = false; btn.textContent = "Ask with citations";
  }
}

$("#ask").addEventListener("click", ask);
$("#question").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") ask();
});

async function loadHealth() {
  try {
    const h = await (await fetch("/health")).json();
    $("#health-dot").classList.add("ok");
    $("#health-label").textContent = `${h.documents_indexed} documents indexed`;
    $("#provider-label").textContent = h.provider;
    const m = await (await fetch("/metrics")).json();
    $("#footer-metrics").textContent =
      `queries ${m.counters.queries_total || 0} · abstention rate ${(m.abstention_rate * 100).toFixed(0)}% · p95 ${m.latency_ms.p95} ms`;
  } catch {
    $("#health-label").textContent = "API offline — run make serve";
  }
}
loadHealth();

/* ---------- document upload ---------- */
const fileInput = $("#upload-file");
fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  $("#upload-label").textContent = f ? f.name : "Choose a file…";
});

function uploadMsg(text, cls) {
  const el = $("#upload-status-msg");
  el.textContent = text;
  el.className = "upload-status" + (cls ? " " + cls : "");
}

async function loadUploads() {
  const wrap = $("#my-documents");
  try {
    const data = await (await fetch("/documents/uploads")).json();
    const uploads = data.uploads || [];
    if (!uploads.length) { wrap.innerHTML = ""; return; }
    wrap.innerHTML = uploads.map((u) => `
      <div class="my-doc">
        <span>
          <span class="name">${escapeHtml(u.original_filename || u.doc_id)}</span><br/>
          <span class="sub">FY ${escapeHtml(u.effective_fy || "")} · ${escapeHtml(u.doc_type || "")} · ${escapeHtml((u.uploaded_at || "").slice(0, 10))}</span>
        </span>
        <button type="button" class="del" data-docid="${escapeAttr(u.doc_id)}">Delete</button>
      </div>`).join("");
  } catch {
    wrap.innerHTML = "";
  }
}

$("#my-documents").addEventListener("click", async (e) => {
  const btn = e.target.closest(".del");
  if (!btn) return;
  btn.disabled = true;
  try {
    await fetch(`/documents/${encodeURIComponent(btn.dataset.docid)}`, { method: "DELETE" });
    uploadMsg("Document deleted.", "ok");
    await loadUploads();
    loadHealth();
  } catch {
    uploadMsg("Delete failed — is the API running?", "err");
    btn.disabled = false;
  }
});

$("#upload-btn").addEventListener("click", async () => {
  const f = fileInput.files[0];
  if (!f) { uploadMsg("Choose a file first.", "err"); return; }
  const btn = $("#upload-btn");
  btn.disabled = true; btn.textContent = "Indexing…";
  uploadMsg("", "");
  const form = new FormData();
  form.append("file", f);
  form.append("effective_fy", $("#upload-fy").value.trim() || "2025-26");
  form.append("doc_type", $("#upload-type").value);
  form.append("status", $("#upload-status").value);
  try {
    const resp = await fetch("/documents/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `Upload failed (${resp.status})`);
    uploadMsg(`Indexed "${f.name}" — ${data.chunks} chunk${data.chunks === 1 ? "" : "s"} added. You can ask about it now.`, "ok");
    fileInput.value = "";
    $("#upload-label").textContent = "Choose a file…";
    await loadUploads();
    loadHealth();
  } catch (err) {
    uploadMsg(err.message || "Upload failed.", "err");
  } finally {
    btn.disabled = false; btn.textContent = "Upload & index";
  }
});
loadUploads();
