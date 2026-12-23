#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for AmpereXceed-Dense (`axd serve`).
// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte raw string literal limit).
#include <string>
#include <string_view>

namespace axd::server {

inline const std::string& webui_playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<title>AmpereXceed-Dense WebUI</title>
<style>
:root{
  --bg:#0b0f17;--bg2:#101623;--panel:#131b2b;--panel2:#192338;--border:#24324c;
  --txt:#e6edf7;--muted:#8fa2bf;--acc:#38bdf8;--acc2:#2563eb;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;
  --code-bg:#0a0f19;--user-bg:#172554;--user-bd:#1e3a8a;--shadow:0 6px 24px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f7fb;--bg2:#eaf0f8;--panel:#ffffff;--panel2:#f1f5f9;--border:#d5dfed;
  --txt:#0f172a;--muted:#52637d;--acc:#0284c7;--acc2:#2563eb;--ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --code-bg:#f8fafc;--user-bg:#dbeafe;--user-bd:#93c5fd;--shadow:0 4px 18px rgba(15,23,42,.08);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100dvh;background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;overflow:hidden}
.app{display:flex;height:100dvh;width:100%}
.sidebar{width:260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:transform .2s ease}
.side-top{padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px;align-items:center}
.chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.chat-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px;color:var(--txt)}
.chat-item:hover{background:var(--panel2)}
.chat-item.active{background:var(--panel2);border-color:var(--acc)}
.chat-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-del{background:none;border:none;color:var(--muted);padding:2px 5px;border-radius:4px;font-size:13px;cursor:pointer}
.chat-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px;flex-wrap:wrap}
.main{flex:1;display:flex;flex-direction:column;min-width:0;height:100dvh}
header{padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace;display:inline-flex;align-items:center;gap:5px}
.pill.ok{color:var(--ok)}
.pill.warn{color:var(--warn)}
.pill.err{color:var(--err)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.kv-bar{width:64px;height:6px;background:var(--bg);border-radius:999px;overflow:hidden;border:1px solid var(--border);display:inline-block;vertical-align:middle}
.kv-fill{height:100%;background:var(--acc);width:0%;transition:width .3s}
button{background:var(--acc2);color:#fff;border:none;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px}
button:hover{filter:brightness(1.08)}
button:disabled{opacity:.5;cursor:not-allowed}
button.sec{background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
button.danger{background:var(--err);color:#fff}
button.icon-btn{padding:6px 9px;background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
select,input[type=number],input[type=password],input[type=text]{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12.5px}
.body-wrap{flex:1;display:flex;min-height:0;position:relative}
#chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:520px;padding:24px}
.empty h2{margin:0 0 8px;color:var(--txt);font-size:19px}
.msg{padding:13px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);word-break:break-word;box-shadow:var(--shadow)}
.msg.user{align-self:flex-end;background:var(--user-bg);border-color:var(--user-bd);max-width:86%}
.msg.assistant{align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-act{background:none;border:1px solid var(--border);color:var(--muted);padding:2px 7px;border-radius:5px;font-size:11px;cursor:pointer}
.msg-act:hover{color:var(--txt);border-color:var(--acc)}
.md p{margin:0 0 8px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3{margin:10px 0 6px;line-height:1.3}.md h1{font-size:18px}.md h2{font-size:16px}.md h3{font-size:14.5px}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}
.md blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--acc);color:var(--muted);background:var(--bg2);border-radius:0 6px 6px 0}
.md code{background:var(--code-bg);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-bar{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace}
.code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Consolas,monospace}
.code-wrap pre code{background:none;border:none;padding:0}
.md table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.md th{background:var(--panel2)}
details.think{margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--bg2);padding:6px 10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;border-top:1px dashed var(--border);padding-top:6px}
.toolcall{font-size:12px;color:var(--acc);background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;margin-top:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:12px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
.img-strip{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.img-thumb{position:relative;border:1px solid var(--border);border-radius:8px;overflow:hidden;width:64px;height:64px;background:var(--bg2)}
.img-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.img-thumb button{position:absolute;top:2px;right:2px;padding:0 5px;font-size:11px;border-radius:999px;background:rgba(0,0,0,.75);color:#fff}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.msg-imgs img{max-height:160px;max-width:240px;border-radius:8px;border:1px solid var(--border)}
.settings{width:300px;background:var(--panel);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:none;flex-direction:column;gap:11px;flex-shrink:0}
.settings.open{display:flex}
.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.field label{display:flex;justify-content:space-between;align-items:center}
.field textarea{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:7px 9px;font:12px/1.45 ui-monospace,Consolas,monospace;min-height:66px;resize:vertical}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
footer{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:7px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
#promptBox{flex:1;background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;resize:none;min-height:46px;max-height:200px}
#promptBox.dragover{border-color:var(--acc);box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.banner{background:rgba(245,158,11,.15);border-bottom:1px solid var(--warn);color:var(--warn);padding:7px 16px;font-size:12.5px;display:none;text-align:center}
.banner.show{display:block}
.mobile-only{display:none}
@media(max-width:860px){
  .mobile-only{display:inline-flex}
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:30;transform:translateX(-100%);box-shadow:var(--shadow)}
  .sidebar.open{transform:translateX(0)}
  .settings{position:fixed;right:0;top:0;bottom:0;z-index:30;box-shadow:var(--shadow)}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <button id="newChatBtn" style="flex:1">+ New Chat</button>
      <button class="icon-btn mobile-only" id="closeSideBtn">&times;</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="side-foot">
      <button class="sec" id="exportMdBtn" style="flex:1">Export .md</button>
      <button class="sec" id="exportJsonBtn" style="flex:1">Export .json</button>
    </div>
  </aside>
  <div class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn mobile-only" id="menuBtn">&#9776;</button>
        <span class="brand">AmpereXceed-Dense</span>
        <select id="modelSelect" title="Model"></select>
        <span class="pill" id="statusPill"><span class="dot"></span><span id="statusTxt">connecting...</span></span>
      </div>
      <div class="hdr-right">
        <span class="pill" id="kvPill" title="KV Pool"><span id="kvTxt">KV --</span> <span class="kv-bar"><span class="kv-fill" id="kvFill"></span></span></span>
        <button class="icon-btn" id="langBtn">KO/EN</button>
        <button class="icon-btn" id="themeBtn">Theme</button>
        <button class="icon-btn" id="settingsBtn">Settings</button>
      </div>
    </header>
    <div class="banner" id="loadBanner"></div>
    <div class="body-wrap">
      <main id="chat"></main>
      <aside class="settings" id="settingsPane">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong data-i18n="settings">Settings</strong>
          <button class="icon-btn" id="closeSettingsBtn">&times;</button>
        </div>
        <div class="field"><label data-i18n="systemPrompt">System Prompt</label><textarea id="sysPrompt" placeholder="You are a helpful assistant."></textarea></div>
        <div class="field-grid">
          <div class="field"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.0"/></div>
          <div class="field"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="131072" value="4096"/></div>
          <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"/></div>
          <div class="field"><label>Top-K</label><input id="topK" type="number" step="1" min="0" max="1000" value="0"/></div>
          <div class="field"><label>Min-P</label><input id="minP" type="number" step="0.01" min="0" max="0.99" value="0.0"/></div>
          <div class="field"><label>Repeat Pen.</label><input id="repPen" type="number" step="0.05" min="0.5" max="2.5" value="1.0"/></div>
          <div class="field"><label>Seed</label><input id="seedBox" type="number" placeholder="auto"/></div>
          <div class="field"><label>Reasoning</label>
            <select id="reasonSel">
              <option value="auto" selected>auto</option><option value="low">low</option>
              <option value="medium">medium</option><option value="high">high</option>
              <option value="xhigh">xhigh</option><option value="none">none</option>
            </select>
          </div>
        </div>
        <div class="field"><label>API Key (Bearer / x-api-key)</label><input id="apiKey" type="password" placeholder="optional"/></div>
        <div class="field"><label data-i18n="jsonSchema">JSON Schema (Structured Outputs)</label>
          <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}'></textarea>
        </div>
      </aside>
    </div>
    <footer>
      <div class="composer">
        <div class="img-strip" id="imgStrip"></div>
        <div id="editBanner" style="display:none;align-items:center;justify-content:space-between;gap:8px;padding:6px 10px;border-radius:8px;border:1px solid var(--accent);background:var(--bg3);font-size:12px;color:var(--fg)">
          <span id="editBannerTxt"></span>
          <button class="sec" id="cancelEditBtn" style="padding:3px 9px;font-size:11px">Cancel</button>
        </div>
        <div class="comp-row">
          <input id="imgFile" type="file" accept="image/*" multiple style="display:none"/>
          <button class="sec" id="attachBtn" title="Attach image">Img</button>
          <textarea id="promptBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </footer>
  </div>
</div>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
const I18N = {
  en: {
    newChat: "+ New Chat", settings: "Settings", systemPrompt: "System Prompt",
    jsonSchema: "JSON Schema (Structured Outputs)", send: "Send", stop: "Stop",
    placeholder: "Message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)",
    emptyTitle: "AmpereXceed-Dense Local Playground",
    emptyDesc: "Zero-dependency Ampere inference UI with OpenAI / Anthropic / Ollama APIs, Paged KV prefix cache, Vision paste/drop, and live telemetry.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    editingMsg: "Editing message (sending will replace subsequent turns)", cancelEdit: "Cancel",
    storageFull: "Browser storage is full — older chats were NOT deleted; export/delete old chats to save new ones.",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "AmpereXceed-Dense 로컬 플레이그라운드",
    emptyDesc: "OpenAI / Anthropic / Ollama API, Paged KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 실시간 속도를 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    editingMsg: "메시지 편집 중 (전송 시 이후 대화가 새 응답으로 대체됩니다)", cancelEdit: "취소",
    storageFull: "브라우저 저장 공간이 가득 찼습니다 — 기존 대화는 삭제하지 않았습니다. 오래된 대화를 내보내거나 정리하세요.",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

let lang = localStorage.getItem("axd_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("axd_theme") || "dark";
const CHAT_PREFIX = "axd_chat_";
const CHAT_INDEX_KEY = "axd_chat_index";
const CHAT_MIGRATED_KEY = "axd_chat_migrated_v2";
let legacyMigrationBlocked = false;

function newChatId(){
  return "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
}
function newMsgId(){
  return "m_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
}
function ensureMsgIds(chat){
  if (!chat || !Array.isArray(chat.messages)) return;
  for (let i = 0; i < chat.messages.length; i++) {
    const m = chat.messages[i];
    if (m && typeof m === "object" && (typeof m.id !== "string" || !m.id)) {
      m.id = chat.id + "_m" + i;
    }
  }
}
function makeEmptyChat(){
  return { id: newChatId(), title: "", messages: [], deletedMsgIds: [], rev: 0, baseRev: 0, updatedAt: Date.now(), persisted: false };
}
function readChatIndex(){
  try {
    const raw = JSON.parse(localStorage.getItem(CHAT_INDEX_KEY) || "null");
    if (raw && typeof raw === "object") {
      return {
        order: Array.isArray(raw.order) ? raw.order.filter(x => typeof x === "string") : [],
        deleted: (raw.deleted && typeof raw.deleted === "object") ? raw.deleted : {}
      };
    }
  } catch {}
  return { order: [], deleted: {} };
}
function writeChatIndex(idx){
  localStorage.setItem(CHAT_INDEX_KEY, JSON.stringify(idx));
}
function normalizeChatObject(item, fallbackId){
  if (!item || typeof item !== "object" || !Array.isArray(item.messages)) return null;
  const cid = (typeof item.id === "string" && item.id) ? item.id : (fallbackId || newChatId());
  const rev = (typeof item.rev === "number") ? item.rev : 1;
  const delIds = Array.isArray(item.deletedMsgIds)
      ? item.deletedMsgIds.filter(x => typeof x === "string" && x)
      : [];
  const c = {
    id: cid,
    title: item.title || "",
    messages: item.messages.map(m => Object.assign({}, m)),
    deletedMsgIds: delIds,
    rev,
    baseRev: rev,
    updatedAt: (typeof item.updatedAt === "number") ? item.updatedAt : 0,
    persisted: true
  };
  ensureMsgIds(c);
  return c;
}
function readChatItem(id){
  try {
    const c = JSON.parse(localStorage.getItem(CHAT_PREFIX + id) || "null");
    return normalizeChatObject(c, id);
  } catch {}
  return null;
}
function readLegacyChatsArray(){
  try {
    const legacyRaw = localStorage.getItem("axd_chats");
    if (!legacyRaw) return [];
    const arr = JSON.parse(legacyRaw);
    if (!Array.isArray(arr)) return [];
    const out = [];
    for (let i = 0; i < arr.length; i++) {
      const n = normalizeChatObject(arr[i], "legacy_" + i);
      if (n) out.push(n);
    }
    return out;
  } catch {}
  return [];
}
// P1 #8 + CX R3 P0-1: Atomic all-or-nothing legacy migration with explicit `CHAT_MIGRATED_KEY` completion marker.
// NEVER overwrites or merges legacy `axd_chats` over an already-existing v2 per-chat key and NEVER uses text length
// for recency. On `QuotaExceededError`, rolls back only newly written v2 keys and keeps legacy `axd_chats` 100% readable!
function migrateLegacyChats(){
  if (localStorage.getItem(CHAT_MIGRATED_KEY) === "1") return true;
  const legacyRaw = localStorage.getItem("axd_chats");
  if (!legacyRaw) {
    try { localStorage.setItem(CHAT_MIGRATED_KEY, "1"); } catch {}
    return true;
  }
  const legacyList = readLegacyChatsArray();
  const prevIdxRaw = localStorage.getItem(CHAT_INDEX_KEY);
  const writtenKeys = [];
  try {
    const idx = readChatIndex();
    for (const item of legacyList) {
      if (idx.deleted[item.id]) continue;
      const key = CHAT_PREFIX + item.id;
      if (localStorage.getItem(key) === null) {
        const toStore = { id: item.id, title: item.title, messages: item.messages, rev: item.rev, updatedAt: item.updatedAt };
        localStorage.setItem(key, JSON.stringify(toStore));
        writtenKeys.push(key);
      }
      if (!idx.order.includes(item.id)) idx.order.push(item.id);
    }
    writeChatIndex(idx);
    localStorage.setItem(CHAT_MIGRATED_KEY, "1");
    localStorage.removeItem("axd_chats");
    legacyMigrationBlocked = false;
    return true;
  } catch {
    for (const k of writtenKeys) {
      try { localStorage.removeItem(k); } catch {}
    }
    try {
      if (prevIdxRaw === null) localStorage.removeItem(CHAT_INDEX_KEY);
      else localStorage.setItem(CHAT_INDEX_KEY, prevIdxRaw);
    } catch {}
    legacyMigrationBlocked = true;
    return false;
  }
}
function loadAllChatsFromStorage(){
  const idx = readChatIndex();
  const seen = new Set();
  const list = [];
  for (const id of idx.order) {
    if (idx.deleted[id] || seen.has(id)) continue;
    const c = readChatItem(id);
    if (c) { seen.add(id); list.push(c); }
  }
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k || !k.startsWith(CHAT_PREFIX)) continue;
      const id = k.slice(CHAT_PREFIX.length);
      if (idx.deleted[id] || seen.has(id)) continue;
      const c = readChatItem(id);
      if (c) { seen.add(id); list.push(c); }
    }
  } catch {}
  // P1 #8: If legacy migration has not completed (e.g. tight localStorage quota), continue reading
  // all unmigrated chats from `axd_chats` so zero legacy history is ever hidden or lost!
  if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1") {
    for (const lc of readLegacyChatsArray()) {
      if (idx.deleted[lc.id] || seen.has(lc.id)) continue;
      seen.add(lc.id);
      list.push(lc);
    }
  }
  return list;
}

migrateLegacyChats();
let chats = loadAllChatsFromStorage();
if (!chats.length) {
  const first = makeEmptyChat();
  chats = [first];
}
let activeChatId = chats[0].id;
let pendingImages = [];
let editingState = null; // { chatId, index }
let abortCtrl = null;
let serverInfo = { model: "default", loaded: false, loadedModel: "", vision: false, max_context: 4096 };

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
)HTML";

    static constexpr std::string_view kPart2b = R"HTML(function showStorageFullBanner(){
  const b = $("loadBanner");
  if (b) { b.textContent = t("storageFull"); b.classList.add("show"); }
}
// P1 #5: Serialize per-chat read-merge-write via Web Locks (`navigator.locks.request`) when available,
// with a deterministic per-chat promise queue fallback so two tabs can NEVER interleave getItem/setItem!
const _chatLockQueues = new Map();
function withChatLock(chatId, fn){
  const lockName = "axd_chat_" + chatId;
  if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function") {
    return navigator.locks.request(lockName, async () => await fn());
  }
  const prev = _chatLockQueues.get(lockName) || Promise.resolve();
  const next = prev.then(() => fn(), () => fn());
  _chatLockQueues.set(lockName, next.catch(() => {}));
  return next;
}
// P1 #6 + CX R3 P1-5: Parent-linked & tombstone-aware conflict-free message merge:
// 1) Any message whose `id` or `parentUserMsgId` is in `deletedIds` (removed by Edit/Regenerate) is DROPPED.
// 2) Stale assistant replies whose `parentUserMsgId` was deleted/edited away in another tab are DROPPED.
// 3) Concurrent new user prompts append at the end (never wedged before another tab's newer prompt).
// 4) Valid assistant replies insert immediately after their `parentUserMsgId`.
function mergeConcurrentMessages(remoteMsgs, localMsgs, touchedIds, deletedIds){
  const delSet = deletedIds instanceof Set
      ? deletedIds
      : new Set(Array.isArray(deletedIds) ? deletedIds : []);
  const merged = [];
  for (const rm of remoteMsgs) {
    if (!rm || typeof rm !== "object") continue;
    if (delSet.has(rm.id)) continue;
    if (rm.role === "assistant" && rm.parentUserMsgId && delSet.has(rm.parentUserMsgId)) continue;
    merged.push(Object.assign({}, rm));
  }
  const rebuildIndex = () => {
    const map = new Map();
    for (let k = 0; k < merged.length; k++) map.set(merged[k].id, k);
    return map;
  };
  let byId = rebuildIndex();
  const hasTouched = touchedIds && touchedIds.size > 0;
  for (let i = 0; i < localMsgs.length; i++) {
    const lm = localMsgs[i];
    if (!lm || typeof lm !== "object") continue;
    const mid = lm.id;
    if (delSet.has(mid)) continue;
    if (lm.role === "assistant" && lm.parentUserMsgId && delSet.has(lm.parentUserMsgId)) continue;
    if (byId.has(mid)) {
      if (hasTouched && touchedIds.has(mid)) {
        merged[byId.get(mid)] = Object.assign({}, lm);
      }
      continue;
    }
    if (hasTouched && !touchedIds.has(mid)) continue;
    if (lm.role === "assistant" && typeof lm.parentUserMsgId === "string" && lm.parentUserMsgId) {
      if (!byId.has(lm.parentUserMsgId)) {
        // Parent question was deleted or edited/replaced in another tab -> drop stale orphaned reply!
        continue;
      }
      let insertAt = byId.get(lm.parentUserMsgId) + 1;
      while (insertAt < merged.length && merged[insertAt].role === "assistant" &&
             merged[insertAt].parentUserMsgId === lm.parentUserMsgId) {
        insertAt++;
      }
      merged.splice(insertAt, 0, Object.assign({}, lm));
      byId = rebuildIndex();
      continue;
    }
    if (lm.role === "user") {
      merged.push(Object.assign({}, lm));
      byId = rebuildIndex();
      continue;
    }
    let insertAt = merged.length;
    if (i > 0 && localMsgs[i - 1] && byId.has(localMsgs[i - 1].id)) {
      insertAt = byId.get(localMsgs[i - 1].id) + 1;
    } else if (merged.length > 0) {
      continue;
    }
    merged.splice(insertAt, 0, Object.assign({}, lm));
    byId = rebuildIndex();
  }
  return merged;
}
// P1-15 + P1 #5/#6/#7 + CX R3 P1-5: Per-chat storage write with tombstone guard, `deletedMsgIds`,
// parent-linked merge, and structured result:
// Returns `{ ok: true }`, `{ ok: false, reason: "deleted" }`, or `{ ok: false, reason: "quota" }`.
// Commits `persisted=true`, `rev`, and `baseRev` ONLY AFTER `localStorage.setItem` succeeds!
function saveChat(chat, optsOrMove = false){
  if (!chat || !chat.id) return { ok: false, reason: "invalid" };
  const opts = (typeof optsOrMove === "object" && optsOrMove !== null)
      ? optsOrMove
      : { moveToFront: Boolean(optsOrMove) };
  const moveToFront = Boolean(opts.moveToFront);
  const allowCreate = Boolean(opts.allowCreate);
  const replaceMessages = Boolean(opts.replaceMessages);
  const touchedIds = opts.touchedMsgIds instanceof Set ? opts.touchedMsgIds : null;
  const removedMsgIds = Array.isArray(opts.removedMsgIds) ? opts.removedMsgIds : [];
  ensureMsgIds(chat);
  let wroteItemKey = false;
  let prevItemRaw = null;
  const itemKey = CHAT_PREFIX + chat.id;
  try {
    const idx = readChatIndex();
    if (idx.deleted[chat.id] && !allowCreate) {
      return { ok: false, reason: "deleted" };
    }
    const existing = readChatItem(chat.id);
    const baseRev = (typeof opts.baseRev === "number")
        ? opts.baseRev
        : ((typeof chat.baseRev === "number") ? chat.baseRev : (chat.rev || 0));
    let candidateMsgs = chat.messages.map(m => Object.assign({}, m));
    let candidateTitle = chat.title;
    const candidateDeletedSet = new Set();
    if (existing && Array.isArray(existing.deletedMsgIds)) {
      for (const did of existing.deletedMsgIds) candidateDeletedSet.add(did);
    }
    if (Array.isArray(chat.deletedMsgIds)) {
      for (const did of chat.deletedMsgIds) candidateDeletedSet.add(did);
    }
    for (const did of removedMsgIds) {
      if (typeof did === "string" && did) candidateDeletedSet.add(did);
    }
    if (replaceMessages && existing && Array.isArray(existing.messages)) {
      const keptIds = new Set(candidateMsgs.map(m => m && m.id).filter(Boolean));
      for (const em of existing.messages) {
        if (em && em.id && !keptIds.has(em.id)) candidateDeletedSet.add(em.id);
      }
    }
    if (!replaceMessages && existing && (existing.rev || 0) > baseRev) {
      candidateMsgs = mergeConcurrentMessages(existing.messages, candidateMsgs, touchedIds, candidateDeletedSet);
      if (!candidateTitle && existing.title) candidateTitle = existing.title;
    } else if (candidateDeletedSet.size > 0) {
      candidateMsgs = candidateMsgs.filter(m =>
        m && !candidateDeletedSet.has(m.id) &&
        !(m.role === "assistant" && m.parentUserMsgId && candidateDeletedSet.has(m.parentUserMsgId)));
    }
    let candidateDeletedList = Array.from(candidateDeletedSet);
    if (candidateDeletedList.length > 512) {
      candidateDeletedList = candidateDeletedList.slice(candidateDeletedList.length - 512);
    }
    const candidateRev = Math.max(chat.rev || 0, existing ? (existing.rev || 0) : 0) + 1;
    const candidateUpdatedAt = Date.now();
    const toStore = { id: chat.id, title: candidateTitle, messages: candidateMsgs, rev: candidateRev, updatedAt: candidateUpdatedAt };
    if (candidateDeletedList.length > 0) toStore.deletedMsgIds = candidateDeletedList;
    prevItemRaw = localStorage.getItem(itemKey);
    localStorage.setItem(itemKey, JSON.stringify(toStore));
    wroteItemKey = true;
    if (allowCreate) delete idx.deleted[chat.id];
    if (moveToFront) {
      idx.order = [chat.id, ...idx.order.filter(x => x !== chat.id)];
    } else if (!idx.order.includes(chat.id)) {
      idx.order.unshift(chat.id);
    }
    writeChatIndex(idx);
    // Commit in-memory persistence metadata ONLY AFTER both storage writes succeed!
    chat.messages = candidateMsgs;
    chat.deletedMsgIds = candidateDeletedList;
    chat.title = candidateTitle;
    chat.rev = candidateRev;
    chat.baseRev = candidateRev;
    chat.updatedAt = candidateUpdatedAt;
    chat.persisted = true;
    return { ok: true };
  } catch {
    if (wroteItemKey) {
      try {
        if (prevItemRaw === null) localStorage.removeItem(itemKey);
        else localStorage.setItem(itemKey, prevItemRaw);
      } catch {}
    }
    showStorageFullBanner();
    return { ok: false, reason: "quota" };
  }
}
function saveChatLocked(chat, optsOrMove = false){
  if (!chat || !chat.id) return Promise.resolve({ ok: false, reason: "invalid" });
  return withChatLock(chat.id, () => saveChat(chat, optsOrMove));
}
function deleteChatFromStorage(chatId){
  return withChatLock(chatId, () => {
    try {
      const idx = readChatIndex();
      idx.order = idx.order.filter(x => x !== chatId);
      idx.deleted[chatId] = Date.now();
      writeChatIndex(idx);
      localStorage.removeItem(CHAT_PREFIX + chatId);
    } catch {
      showStorageFullBanner();
    }
  });
}
function syncChatsFromStorage(){
  const idx = readChatIndex();
  const remoteList = loadAllChatsFromStorage();
  const remoteMap = new Map(remoteList.map(c => [c.id, c]));
  const localMap = new Map(chats.map(c => [c.id, c]));
  const merged = [];
  const added = new Set();
  const orderIds = [...idx.order];
  for (const c of remoteList) if (!orderIds.includes(c.id)) orderIds.push(c.id);
  for (const c of chats) if (!orderIds.includes(c.id)) orderIds.push(c.id);

  for (const id of orderIds) {
    if (added.has(id) || idx.deleted[id]) continue;
    const rc = remoteMap.get(id);
    const lc = localMap.get(id);
    if (rc && lc) {
      // CX R3 P1-5: Unmodified tab syncs by REPLACING with the newer remote record (never unioning stale
      // local messages back over remote edits/regenerations); only keep an actively streaming local chat in-place.
      if (abortCtrl && id === activeChatId) {
        merged.push(lc);
      } else if ((rc.rev || 0) > (lc.rev || 0) ||
                 ((rc.rev || 0) === (lc.rev || 0) && (rc.updatedAt || 0) > (lc.updatedAt || 0))) {
        if (editingState && editingState.chatId === id &&
            (editingState.index >= rc.messages.length ||
             (editingState.msgId && !rc.messages.some(m => m && m.id === editingState.msgId)))) {
          clearEditMode(true);
        }
        merged.push(rc);
      } else {
        merged.push(lc);
      }
      added.add(id);
    } else if (rc) {
      merged.push(rc);
      added.add(id);
    } else if (lc && (!lc.persisted || (abortCtrl && id === activeChatId))) {
      merged.push(lc);
      added.add(id);
    }
  }
  if (!merged.length) merged.push(makeEmptyChat());
  chats = merged;
  if (!chats.some(c => c.id === activeChatId)) {
    if (editingState && editingState.chatId === activeChatId) clearEditMode(true);
    activeChatId = chats[0].id;
  }
  renderSidebar();
  if (!abortCtrl) renderChat();
}

function clearEditMode(resetDraft = false){
  editingState = null;
  const eb = $("editBanner");
  if (eb) eb.style.display = "none";
  if (resetDraft) {
    promptEl.value = "";
    promptEl.style.height = "auto";
    pendingImages = [];
    renderImageStrip();
  }
}
function showEditMode(chatId, idx, msgId = null){
  editingState = { chatId, index: idx, msgId };
  $("editBannerTxt").textContent = t("editingMsg");
  $("cancelEditBtn").textContent = t("cancelEdit");
  $("editBanner").style.display = "flex";
}

function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = abortCtrl ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  if (editingState) {
    $("editBannerTxt").textContent = t("editingMsg");
    $("cancelEditBtn").textContent = t("cancelEdit");
  }
  renderChat();
}

function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("axd_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}
)HTML";

    static constexpr std::string_view kPart2c = R"HTML(function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderMarkdown(src){
  if (!src) return "";
  const blocks = [];
  let text = String(src).replace(/\r\n/g, "\n");
  text = text.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g, (_, langTag, code) => {
    const idx = blocks.length;
    blocks.push({ lang: langTag || "code", code });
    return "\x00CODEBLOCK_" + idx + "\x00";
  });
  const lines = text.split("\n");
  let out = "", inUl = false, inOl = false, inTbl = false;
  const closeLists = () => {
    if (inUl) { out += "</ul>"; inUl = false; }
    if (inOl) { out += "</ol>"; inOl = false; }
    if (inTbl) { out += "</tbody></table>"; inTbl = false; }
  };
  const inlineFmt = s => {
    let h = escHtml(s);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  };
  for (let i = 0; i < lines.length; i++){
    const ln = lines[i];
    const cbM = ln.match(/^\x00CODEBLOCK_(\d+)\x00$/);
    if (cbM){
      closeLists();
      const b = blocks[Number(cbM[1])];
      out += `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${cbM[1]}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(ln)){
      const cells = ln.trim().slice(1, -1).split("|").map(c => c.trim());
      if (!inTbl){
        closeLists();
        const nextLn = lines[i + 1] || "";
        const isHdr = /^\s*\|[\s:|-]+\|\s*$/.test(nextLn);
        out += "<table><thead><tr>" + cells.map(c => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTbl = true;
        if (isHdr) i++;
        continue;
      }
      out += "<tr>" + cells.map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      continue;
    }
    if (inTbl) closeLists();
    const hM = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hM){ closeLists(); out += `<h${hM[1].length}>${inlineFmt(hM[2])}</h${hM[1].length}>`; continue; }
    const bqM = ln.match(/^>\s?(.*)$/);
    if (bqM){ closeLists(); out += `<blockquote>${inlineFmt(bqM[1])}</blockquote>`; continue; }
    const ulM = ln.match(/^\s*[-*]\s+(.*)$/);
    if (ulM){
      if (inOl){ out += "</ol>"; inOl = false; }
      if (!inUl){ out += "<ul>"; inUl = true; }
      out += `<li>${inlineFmt(ulM[1])}</li>`;
      continue;
    }
    const olM = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (olM){
      if (inUl){ out += "</ul>"; inUl = false; }
      if (!inOl){ out += "<ol>"; inOl = true; }
      out += `<li>${inlineFmt(olM[1])}</li>`;
      continue;
    }
    if (!ln.trim()){ closeLists(); continue; }
    closeLists();
    out += `<p>${inlineFmt(ln)}</p>`;
  }
  closeLists();
  out = out.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
    const b = blocks[Number(idx)];
    return `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${idx}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
  });
  return { html: out, blocks };
}

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      navigator.clipboard?.writeText(b.code).then(() => {
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function renderSidebar(){
  const list = $("chatList");
  list.innerHTML = "";
  for (const c of chats){
    const item = document.createElement("div");
    item.className = "chat-item" + (c.id === activeChatId ? " active" : "");
    const title = document.createElement("span");
    title.className = "chat-title";
    title.textContent = c.title || (lang === "ko" ? "새 대화" : "New Chat");
    const del = document.createElement("button");
    del.className = "chat-del";
    del.innerHTML = "&times;";
    del.onclick = e => {
      e.stopPropagation();
      const deletingEdited = editingState && editingState.chatId === c.id;
      deleteChatFromStorage(c.id);
      chats = chats.filter(x => x.id !== c.id);
      if (!chats.length) {
        const fresh = makeEmptyChat();
        chats.push(fresh);
      }
      if (activeChatId === c.id) activeChatId = chats[0].id;
      if (deletingEdited) clearEditMode(true);
      renderSidebar(); renderChat();
    };
    item.onclick = () => {
      if (activeChatId !== c.id) clearEditMode(true);
      activeChatId = c.id;
      $("sidebar").classList.remove("open");
      renderSidebar(); renderChat();
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

function buildMsgNode(msg, idx){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span>${msg.role === "user" ? (lang==="ko"?"사용자":"User") : (msg.model || serverInfo.model)}</span>`;
  const acts = document.createElement("div");
  acts.className = "msg-actions";
  const cpBtn = document.createElement("button");
  cpBtn.className = "msg-act";
  cpBtn.textContent = t("copy");
  cpBtn.onclick = () => {
    navigator.clipboard?.writeText(msg.text || "").then(() => {
      cpBtn.textContent = t("copied");
      setTimeout(() => cpBtn.textContent = t("copy"), 1200);
    });
  };
  acts.appendChild(cpBtn);
  if (msg.role === "user"){
    const edBtn = document.createElement("button");
    edBtn.className = "msg-act";
    edBtn.textContent = t("edit");
    edBtn.onclick = () => {
      if (abortCtrl) return;
      promptEl.value = msg.text || "";
      pendingImages = (msg.images || []).slice();
      renderImageStrip();
      showEditMode(activeChat().id, idx, msg.id || null);
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (idx === activeChat().messages.length - 1){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = async () => {
      if (abortCtrl) return;
      clearEditMode(false);
      const c = activeChat();
      const preBaseRev = (typeof c.baseRev === "number") ? c.baseRev : (c.rev || 0);
      const removed = c.messages.pop();
      const removedIds = (removed && removed.id) ? [removed.id] : [];
      if (removedIds.length) {
        c.deletedMsgIds = Array.from(new Set([...(c.deletedMsgIds || []), ...removedIds]));
      }
      const saveRes = await saveChatLocked(c, {
        replaceMessages: true,
        allowCreate: !c.persisted,
        baseRev: preBaseRev,
        removedMsgIds: removedIds
      });
      if (!saveRes.ok && saveRes.reason === "deleted") {
        syncChatsFromStorage();
        return;
      }
      renderChat();
      const lastU = [...c.messages].reverse().find(x => x.role === "user");
      runAssistantTurn(lastU ? lastU.id : null);
    };
    acts.appendChild(rgBtn);
  }
  head.appendChild(acts);
  d.appendChild(head);

  if (msg.images && msg.images.length){
    const imRow = document.createElement("div");
    imRow.className = "msg-imgs";
    for (const src of msg.images){
      const img = document.createElement("img");
      img.src = src;
      imRow.appendChild(img);
    }
    d.appendChild(imRow);
  }

  let thinkDetails = null, thinkBody = null, thinkSum = null;
  if (msg.reasoning){
    thinkDetails = document.createElement("details");
    thinkDetails.className = "think";
    thinkSum = document.createElement("summary");
    thinkSum.textContent = t("thinking") + (msg.thinkSec ? ` (${msg.thinkSec.toFixed(1)}s)` : "");
    thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBody.textContent = msg.reasoning;
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);
    d.appendChild(thinkDetails);
  }

  const body = document.createElement("div");
  body.className = "md";
  if (msg.role === "assistant"){
    const r = renderMarkdown(msg.text || "");
    body.innerHTML = r.html;
    wireCopyButtons(body, r.blocks);
  } else {
    body.style.whiteSpace = "pre-wrap";
    body.textContent = msg.text || "";
  }
  d.appendChild(body);

  if (msg.tool_calls && msg.tool_calls.length){
    for (const tc of msg.tool_calls){
      const tcEl = document.createElement("div");
      tcEl.className = "toolcall";
      tcEl.textContent = "tool_call: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
      d.appendChild(tcEl);
    }
  }

  if (msg.meta){
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML =
      `<span><b>${msg.meta.toks.toFixed(1)} tok/s</b></span>` +
      `<span>E[&tau;] = <b>${msg.meta.tau.toFixed(2)}</b></span>` +
      `<span>TTFT = <b>${msg.meta.ttft.toFixed(0)} ms</b></span>` +
      `<span class="${msg.meta.cached>0?'hit':''}">KV: <b>${msg.meta.cached}/${msg.meta.prompt}</b></span>`;
    d.appendChild(m);
  }
  return { wrap: d, body, thinkDetails, thinkBody, thinkSum };
}

function renderChat(){
  chatEl.innerHTML = "";
  const c = activeChat();
  if (!c.messages.length){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => chatEl.appendChild(buildMsgNode(m, i).wrap));
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  const strip = $("imgStrip");
  strip.innerHTML = "";
  pendingImages.forEach((url, i) => {
    const box = document.createElement("div");
    box.className = "img-thumb";
    const img = document.createElement("img");
    img.src = url;
    const rm = document.createElement("button");
    rm.innerHTML = "&times;";
    rm.onclick = () => { pendingImages.splice(i, 1); renderImageStrip(); };
    box.appendChild(img);
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  for (const f of files){
    if (!f || !f.type.startsWith("image/")) continue;
    const r = new FileReader();
    r.onload = () => { pendingImages.push(r.result); renderImageStrip(); };
    r.readAsDataURL(f);
  }
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(async function refreshModelCatalog(defaultModel){
  const ms = $("modelSelect");
  try {
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.ok){
      const md = await mr.json();
      const curVal = ms.value || defaultModel;
      ms.innerHTML = "";
      for (const m of (md.data || [])){
        if (m.loaded) {
          serverInfo.loaded = true;
          serverInfo.loadedModel = m.id;
        }
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (m.loaded ? "* " : "") + m.id;
        if (m.id === curVal || (!curVal && m.loaded)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (!ms.options.length && defaultModel){
        const opt = document.createElement("option");
        opt.value = defaultModel; opt.textContent = defaultModel; ms.appendChild(opt);
      }
    }
  } catch {}
}

async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt"), banner = $("loadBanner");
    if (d.status === "unhealthy" || d.status === "error"){
      serverInfo.loaded = false;
      serverInfo.loadedModel = "";
      pill.className = "pill err";
      txt.textContent = d.status;
      banner.textContent = d.error || d.status;
      banner.classList.add("show");
      // VXD P1-7: Always fetch `/v1/models` even on error/unhealthy so user can recover by picking another catalog model!
      await refreshModelCatalog(d.model || "");
      return;
    }
    if (r.status === 503 || d.status === "loading"){
      pill.className = "pill warn";
      txt.textContent = "loading...";
      banner.textContent = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      banner.classList.add("show");
      await refreshModelCatalog(d.model || "");
      return;
    }
    if (!legacyMigrationBlocked) banner.classList.remove("show");
    serverInfo = Object.assign({}, d, {
      loaded: Boolean(d.loaded),
      loadedModel: d.loaded ? (d.model || "") : ""
    });
    pill.className = "pill ok";
    txt.textContent = (d.dflash ? "DFlash " : "") + (d.kv_mode || t("ready"));
    if (d.max_context) $("maxTok").max = String(d.max_context);
    if (d.default_max_tokens && !$("maxTok").dataset.touched){
      const cap = d.max_context ? Math.min(d.default_max_tokens, Math.max(16, d.max_context - 64)) : d.default_max_tokens;
      $("maxTok").value = String(cap);
    }
    $("attachBtn").style.display = d.vision ? "inline-flex" : "none";
    await refreshModelCatalog(d.model || "");
    const sr = await fetch("/slots", { headers: authHeaders() });
    if (sr.ok){
      const sd = await sr.json();
      const kp = sd.kv_pool || {};
      const tot = kp.total_pages || 0;
      const used = (kp.active_pinned_pages || 0) + (kp.cached_evictable_pages || 0);
      const pct = tot > 0 ? Math.min(100, Math.round(used * 100 / tot)) : 0;
      const act = (sd.telemetry && sd.telemetry.active_slots) || 0;
      $("kvTxt").textContent = `S:${act}/${sd.max_slots||1} KV:${pct}%`;
      $("kvFill").style.width = pct + "%";
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}

async function ensureModelLoaded(modelId){
  if (!modelId || modelId === "default") return true;
  if (serverInfo.loaded && serverInfo.loadedModel === modelId) return true;
  const banner = $("loadBanner");
  if (banner) {
    banner.textContent = t("loadingModel") + " (" + modelId + ")";
    banner.classList.add("show");
  }
  const lr = await fetch("/v1/models/load", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({ model: modelId }),
    signal: abortCtrl ? abortCtrl.signal : undefined
  });
  if (!lr.ok){
    throw new Error("Failed to load model '" + modelId + "' (HTTP " + lr.status + "): " + await lr.text());
  }
  await pollStatus();
  return true;
}

function buildApiMessagesForTurn(chatMsgs, targetUserId, deletedMsgIds = null){
  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  // P1 #6 + CX R3 P1-5: Filter out any tombstoned `deletedMsgIds` AND guarantee `targetUserId`
  // (this tab's active prompt) is ALWAYS the final message sent to the API!
  const delSet = deletedMsgIds instanceof Set
      ? deletedMsgIds
      : new Set(Array.isArray(deletedMsgIds) ? deletedMsgIds : []);
  let ordered = delSet.size > 0
      ? chatMsgs.filter(m => m && !delSet.has(m.id) && !(m.role === "assistant" && m.parentUserMsgId && delSet.has(m.parentUserMsgId)))
      : chatMsgs.slice();
  if (targetUserId) {
    const tIdx = ordered.findIndex(m => m && m.id === targetUserId);
    if (tIdx >= 0 && tIdx !== ordered.length - 1) {
      const [targetMsg] = ordered.splice(tIdx, 1);
      ordered.push(targetMsg);
    }
  }
  for (const m of ordered){
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const o = { role: m.role, content: m.text || "" };
      if (m.reasoning) o.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) o.tool_calls = m.tool_calls;
      apiMessages.push(o);
    }
  }
  return apiMessages;
}

async function runAssistantTurn(parentUserMsgId = null){
  const c = activeChat();
  let targetUserId = parentUserMsgId;
  if (!targetUserId) {
    const lastU = [...c.messages].reverse().find(m => m && m.role === "user");
    targetUserId = lastU ? lastU.id : null;
  }
  const apiMessages = buildApiMessagesForTurn(c.messages, targetUserId, c.deletedMsgIds);

  const chosenModel = $("modelSelect").value || serverInfo.model || "default";
  const turnBaseRev = (typeof c.baseRev === "number") ? c.baseRev : (c.rev || 0);
  const aMsg = {
    id: newMsgId(),
    parentUserMsgId: targetUserId,
    role: "assistant",
    model: chosenModel,
    text: "",
    reasoning: "",
    tool_calls: [],
    thinkSec: 0,
    meta: null
  };
  c.messages.push(aMsg);
  renderChat();
  const nodes = chatEl.querySelectorAll(".msg.assistant");
  const wrap = nodes[nodes.length - 1];
  const bodyEl = wrap.querySelector(".md");
  let thinkDetails = null, thinkBody = null, thinkSum = null;
  let thinkT0 = 0;

  abortCtrl = new AbortController();
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";

  try {
    // CX P1 #10: In single-model Router Mode (`--models-dir` with no initial model), auto-load before chatting!
    await ensureModelLoaded(chosenModel);

    const reqBody = {
      model: chosenModel,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("temp").value || "0"),
      top_p: parseFloat($("topP").value || "1"),
      top_k: parseInt($("topK").value || "0", 10),
      min_p: parseFloat($("minP").value || "0"),
      repeat_penalty: parseFloat($("repPen").value || "1"),
      max_tokens: parseInt($("maxTok").value || "4096", 10),
      reasoning_effort: $("reasonSel").value || "auto"
    };
    const seedStr = ($("seedBox").value || "").trim();
    if (seedStr !== "") reqBody.seed = parseInt(seedStr, 10);
    const rawSchema = ($("schemaBox").value || "").trim();
    if (rawSchema){
      reqBody.response_format = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    }

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: abortCtrl.signal
    });
    if (!resp.ok){
      aMsg.text = `HTTP ${resp.status}: ` + await resp.text();
      bodyEl.textContent = aMsg.text;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    const paintMd = () => {
      const r = renderMarkdown(aMsg.text);
      bodyEl.innerHTML = r.html;
      wireCopyButtons(bodyEl, r.blocks);
      chatEl.scrollTop = chatEl.scrollHeight;
    };
    while (true){
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")){
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          const ev = JSON.parse(payload);
          if (ev.choices && ev.choices.length){
            const delta = ev.choices[0].delta || {};
            if (delta.reasoning_content){
              if (!thinkDetails){
                thinkT0 = performance.now();
                thinkDetails = document.createElement("details");
                thinkDetails.className = "think";
                thinkDetails.open = true;
                thinkSum = document.createElement("summary");
                thinkBody = document.createElement("div");
                thinkBody.className = "think-body";
                thinkDetails.appendChild(thinkSum);
                thinkDetails.appendChild(thinkBody);
                wrap.insertBefore(thinkDetails, bodyEl);
              }
              aMsg.reasoning += delta.reasoning_content;
              aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
              thinkSum.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
              thinkBody.textContent = aMsg.reasoning;
            }
            if (delta.content){
              if (thinkDetails && thinkDetails.open && !aMsg.text) thinkDetails.open = false;
              aMsg.text += delta.content;
              const now = performance.now();
              if (now - renderTick > 45){ renderTick = now; paintMd(); }
            }
            if (delta.tool_calls && delta.tool_calls.length){
              for (const tc of delta.tool_calls) aMsg.tool_calls.push(tc);
            }
          }
          if (ev.meta_info) finalMeta = ev.meta_info;
          if (ev.usage) finalUsage = ev.usage;
        }
      }
    }
    paintMd();
    if (finalMeta && finalUsage){
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      aMsg.meta = { toks: finalMeta.decode_tok_per_s || 0, tau: finalMeta.spec_accept_length || 1, ttft: finalMeta.prefill_ms || 0, cached, prompt: finalUsage.prompt_tokens || 0 };
    }
  } catch (e){
    if (e.name !== "AbortError") aMsg.text += `\n[Error: ${e.message}]`;
  } finally {
    abortCtrl = null;
    sendBtn.textContent = t("send");
    sendBtn.className = "";
    const saveRes = await saveChatLocked(c, {
      allowCreate: !c.persisted,
      baseRev: turnBaseRev,
      touchedMsgIds: new Set([aMsg.id])
    });
    // P1 #7: Sync/remove ONLY if deleted by another tab; on 'quota', keep in-memory chat intact!
    if (!saveRes.ok && saveRes.reason === "deleted") {
      syncChatsFromStorage();
    } else {
      renderSidebar(); renderChat();
    }
    pollStatus();
    promptEl.focus();
  }
}
)HTML";

    static constexpr std::string_view kPart4b = R"HTML(async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  const text = promptEl.value.trim();
  if (!text && !pendingImages.length) return;
  const c = activeChat();
  const preBaseRev = (typeof c.baseRev === "number") ? c.baseRev : (c.rev || 0);
  const isNewUnsaved = !c.persisted;
  const wasEdit = Boolean(editingState && editingState.chatId === c.id);
  const prevMsgs = c.messages.slice();
  const prevTitle = c.title;
  const prevDeleted = Array.isArray(c.deletedMsgIds) ? c.deletedMsgIds.slice() : [];
  const draftImgs = pendingImages.slice();
  let removedIds = [];
  if (wasEdit) {
    removedIds = c.messages.slice(editingState.index).map(m => m && m.id).filter(Boolean);
    c.messages = c.messages.slice(0, editingState.index);
    if (removedIds.length) {
      c.deletedMsgIds = Array.from(new Set([...prevDeleted, ...removedIds]));
    }
  }
  clearEditMode(false);
  if (!c.title) c.title = (text || "Image chat").slice(0, 34);
  const uMsg = { id: newMsgId(), role: "user", text, images: draftImgs };
  c.messages.push(uMsg);
  const saveRes = await saveChatLocked(c, {
    moveToFront: true,
    allowCreate: isNewUnsaved,
    replaceMessages: wasEdit,
    baseRev: preBaseRev,
    touchedMsgIds: new Set([uMsg.id]),
    removedMsgIds: removedIds
  });
  if (!saveRes.ok && saveRes.reason === "deleted") {
    c.messages = prevMsgs;
    c.title = prevTitle;
    c.deletedMsgIds = prevDeleted;
    syncChatsFromStorage();
    return;
  }
  // On both success AND 'quota', preserve the in-memory chat + user message/images and run the API turn!
  promptEl.value = "";
  promptEl.style.height = "auto";
  pendingImages = [];
  renderImageStrip();
  renderSidebar(); renderChat();
  runAssistantTurn(uMsg.id);
}

$("cancelEditBtn").onclick = () => clearEditMode(true);
sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  const files = [];
  for (const it of items) if (it.type && it.type.startsWith("image/")) files.push(it.getAsFile());
  if (files.length){ addImageFiles(files); e.preventDefault(); }
});
promptEl.addEventListener("dragover", e => { e.preventDefault(); promptEl.classList.add("dragover"); });
promptEl.addEventListener("dragleave", () => promptEl.classList.remove("dragover"));
promptEl.addEventListener("drop", e => {
  e.preventDefault(); promptEl.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) addImageFiles(e.dataTransfer.files);
});
$("attachBtn").onclick = () => $("imgFile").click();
$("imgFile").onchange = e => { addImageFiles(e.target.files || []); e.target.value = ""; };
$("maxTok").onchange = () => { $("maxTok").dataset.touched = "1"; };
$("newChatBtn").onclick = async () => {
  clearEditMode(true);
  const nc = makeEmptyChat();
  chats.unshift(nc); activeChatId = nc.id;
  await saveChatLocked(nc, { moveToFront: true, allowCreate: true });
  renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
};
$("exportMdBtn").onclick = () => {
  const c = activeChat();
  const md = c.messages.map(m => `### ${m.role.toUpperCase()}\n\n${m.reasoning ? "<details><summary>Thinking</summary>\n\n"+m.reasoning+"\n</details>\n\n" : ""}${m.text}\n`).join("\n---\n\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".md";
  a.click();
};
$("exportJsonBtn").onclick = () => {
  const c = activeChat();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("axd_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = $("modelSelect").value;
  if (!id || (serverInfo.loaded && id === serverInfo.loadedModel)) return;
  try {
    await ensureModelLoaded(id);
  } catch {}
};

window.addEventListener("storage", e => {
  if (!e || !e.key || e.key === CHAT_INDEX_KEY || e.key.startsWith(CHAT_PREFIX)) {
    syncChatsFromStorage();
  }
});

applyTheme();
applyI18n();
renderSidebar();
if (legacyMigrationBlocked) showStorageFullBanner();
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart2b.size() + kPart2c.size() +
                     kPart3.size() + kPart4.size() + kPart4b.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart2b);
    combined.append(kPart2c);
    combined.append(kPart3);
    combined.append(kPart4);
    combined.append(kPart4b);
    return combined;
  }();
  return html;
}

}  // namespace axd::server
