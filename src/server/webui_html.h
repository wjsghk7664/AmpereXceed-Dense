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
        <div id="recoverBanner" style="display:none;align-items:center;justify-content:space-between;gap:8px;padding:6px 10px;border-radius:8px;border:1px solid var(--warn);background:var(--bg3);font-size:12px;color:var(--fg)">
          <span id="recoverBannerTxt"></span>
          <div style="display:flex;gap:6px;flex-shrink:0">
            <button class="sec" id="restoreDraftBtn" style="padding:3px 9px;font-size:11px">Restore</button>
            <button class="sec" id="discardDraftBtn" style="padding:3px 9px;font-size:11px">Discard</button>
          </div>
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
    restoreDraft: "Restore", discardDraft: "Discard",
    recoveredEditMsg: "Edit rejected due to a conflict — saved for recovery",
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
    restoreDraft: "복원", discardDraft: "폐기",
    recoveredEditMsg: "충돌로 거부된 편집 내용을 임시 보관했습니다",
    storageFull: "브라우저 저장 공간이 가득 찼습니다 — 기존 대화는 삭제하지 않았습니다. 오래된 대화를 내보내거나 정리하세요.",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

let lang = localStorage.getItem("axd_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("axd_theme") || "dark";
const CHAT_PREFIX = "axd_chat_";
const FB_CHAT_PREFIX = "axd_fb_";
const FB_IMG_PREFIX = "axd_img_";
const FB_DEL_PREFIX = "axd_del_";
const GC_CLAIM_PREFIX = "axd_gc_";
const DEF_HYDR_PREFIX = "axd_def_";
const CHAT_INDEX_KEY = "axd_chat_index";
const CHAT_MIGRATED_KEY = "axd_chat_migrated_v2";
const CHAT_SYNC_PING_KEY = "axd_sync_ping";
const FALLBACK_JOURNAL_KEY = "axd_fallback_journal_v1";
const TOMBSTONE_MIRROR_KEY = "axd_deleted_mirror_v1";
const IDB_NAME = "axd_webui_v2";
const RESERVED_LS_KEYS = new Set([
  CHAT_INDEX_KEY, CHAT_MIGRATED_KEY, CHAT_SYNC_PING_KEY,
  FALLBACK_JOURNAL_KEY, TOMBSTONE_MIRROR_KEY, "axd_pending_img_gc", "axd_deferred_hydr_ids",
  "axd_chats", "axd_theme", "axd_lang"
]);
let legacyMigrationBlocked = false;
let storageQuotaExceeded = false;
let _fbSeq = 0;
let _globalSubmitEpochSeq = 1;
const _locallyDeletedChatIds = new Set();
const _pendingDeleteChatIds = new Set();
const _syncedIdbDeletedIds = new Set();
const _deferredHydrationSigByChat = new Map();
const _needsIdbBaseChatIds = new Set();
const chatDrafts = new Map();
const recoveredDrafts = [];
const chatSubmitEpochs = new Map();

function hasExclusiveWebLock(){
  return Boolean(typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function");
}

function isChatRecordKey(k){
  return typeof k === "string" && k.startsWith(CHAT_PREFIX) && !RESERVED_LS_KEYS.has(k) && k.length > CHAT_PREFIX.length;
}
function isFallbackChatKey(k){
  return typeof k === "string" && k.startsWith(FB_CHAT_PREFIX) && k.length > FB_CHAT_PREFIX.length;
}
function isImageBlobKey(k){
  return typeof k === "string" && k.startsWith(FB_IMG_PREFIX) && k.length > FB_IMG_PREFIX.length;
}
function isGcClaimKey(k){
  return typeof k === "string" && k.startsWith(GC_CLAIM_PREFIX) && k.length > GC_CLAIM_PREFIX.length;
}
function isDeferredMarkerKey(k){
  return typeof k === "string" && k.startsWith(DEF_HYDR_PREFIX) && k.length > DEF_HYDR_PREFIX.length;
}
function isDeleteTombstoneKey(k){
  return typeof k === "string" && k.startsWith(FB_DEL_PREFIX) && k.length > FB_DEL_PREFIX.length;
}
function parseDeleteTombstoneChatId(k){
  return isDeleteTombstoneKey(k) ? k.slice(FB_DEL_PREFIX.length) : "";
}
function parseFallbackChatId(k){
  if (!isFallbackChatKey(k)) return "";
  const rest = k.slice(FB_CHAT_PREFIX.length);
  const sep = rest.lastIndexOf("__");
  return sep > 0 ? rest.slice(0, sep) : "";
}
function hasFallbackKeysForChat(chatId){
  const pref = FB_CHAT_PREFIX + chatId + "__";
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(pref)) return true;
    }
  } catch {}
  return false;
}
// R8 P1-4: Strictly monotonic global epoch counter — NEVER resets to 0 on transient read errors or deletes!
function getChatSubmitEpoch(chatId){
  if (!chatId) return 0;
  if (!chatSubmitEpochs.has(chatId)) {
    chatSubmitEpochs.set(chatId, ++_globalSubmitEpochSeq);
  }
  return chatSubmitEpochs.get(chatId);
}
function bumpChatSubmitEpoch(chatId){
  if (!chatId) return;
  chatSubmitEpochs.set(chatId, ++_globalSubmitEpochSeq);
}
)HTML";

    static constexpr std::string_view kPart2_img = R"HTML(// R8 P1-2: Content-addressed image blob externalization for localStorage (`axd_img_*`) so
// immutable `axd_fb_*` chat writes NEVER duplicate multi-MiB base64 images under 5 MiB quota!
function hashString64(s){
  let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
  for (let i = 0; i < s.length; i++) {
    const ch = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193);
    h2 = Math.imul(h2 ^ ch, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0") + "_" + s.length.toString(36);
}
// R8 P1-2 + R9 P1-3/P1-5 + R10 P1-4 + R11 P1-2/P1-4 + R12 P1-4/P1-5/P1-6:
// Per-chat image blob externalization:
// - Reuses ONLY blobs currently referenced by committed chat records (`committedRefs`) so uncommitted
//   in-flight rollback blobs can NEVER be reused across tabs (R12 P1-5).
// - Preserves exact original multi-image slot indices across partial hydration & re-serialization (R12 P1-4).
// - Tracks deferred lockless GC candidates in `PENDING_IMG_GC_KEY` and reclaims 0-ref blobs (including
//   unreferenced legacy global hash keys) + safe same-chat superseded swap on QuotaExceededError (R12 P1-6).
function collectCommittedLocalImgRefs(excludeKeysSet = null){
  const liveRefs = new Set();
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k || (!isChatRecordKey(k) && !isFallbackChatKey(k))) continue;
      if (excludeKeysSet && excludeKeysSet.has(k)) continue;
      extractImgRefsFromRaw(localStorage.getItem(k), liveRefs);
    }
  } catch {}
  return liveRefs;
}
// R16 P1-1 & P1-2: Per-blob atomic GC claim keys (`axd_gc_<imgKey>`) — zero cross-tab JSON clobbering,
// and NEVER claiming a blob that is still referenced by another committed chat!
function hasGcClaim(imgKey){
  if (!isImageBlobKey(imgKey)) return false;
  try { return localStorage.getItem(GC_CLAIM_PREFIX + imgKey) !== null; } catch { return false; }
}
function setGcClaim(imgKey){
  if (!isImageBlobKey(imgKey)) return false;
  try {
    if (localStorage.getItem(GC_CLAIM_PREFIX + imgKey) === null) {
      localStorage.setItem(GC_CLAIM_PREFIX + imgKey, "1");
    }
    return localStorage.getItem(GC_CLAIM_PREFIX + imgKey) !== null;
  } catch {
    return false;
  }
}
function removeGcClaim(imgKey){
  if (!isImageBlobKey(imgKey)) return;
  try {
    if (localStorage.getItem(GC_CLAIM_PREFIX + imgKey) !== null) {
      localStorage.removeItem(GC_CLAIM_PREFIX + imgKey);
    }
  } catch {}
}
function listGcClaimedImgKeys(){
  const out = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!isGcClaimKey(k)) continue;
      const imgKey = k.slice(GC_CLAIM_PREFIX.length);
      if (isImageBlobKey(imgKey)) out.push(imgKey);
    }
  } catch {}
  return out;
}
function recordPendingImgGc(refs){
  if (!refs || refs.size === 0) return;
  try {
    // R16 P1-2: Check `collectCommittedLocalImgRefs()` FIRST so dropping a shared legacy global blob
    // in Chat 1 NEVER marks `axd_gc_<k>` while Chat 2 still references `k`!
    const liveRefs = collectCommittedLocalImgRefs();
    for (const r of refs) {
      if (isImageBlobKey(r) && !liveRefs.has(r)) {
        setGcClaim(r);
      }
    }
  } catch {}
}
// R16 P1-3: Per-chat atomic deferred-hydration markers (`axd_def_<chatId>`) paired with sticky in-memory
// `_needsIdbBaseChatIds` so concurrent tabs never clobber markers and restored images never bypass IDB guard!
function hasPersistedDeferredChat(cid){
  if (!cid) return false;
  try { return localStorage.getItem(DEF_HYDR_PREFIX + cid) !== null; } catch { return false; }
}
function markPersistedDeferredChat(cid){
  if (!cid) return;
  try {
    if (localStorage.getItem(DEF_HYDR_PREFIX + cid) === null) {
      localStorage.setItem(DEF_HYDR_PREFIX + cid, "1");
    }
  } catch {}
}
function clearPersistedDeferredChat(cid){
  if (!cid) return;
  try {
    if (localStorage.getItem(DEF_HYDR_PREFIX + cid) !== null) {
      localStorage.removeItem(DEF_HYDR_PREFIX + cid);
    }
  } catch {}
}
function clearAllPersistedDeferredChats(){
  try {
    const toDel = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (isDeferredMarkerKey(k)) toDel.push(k);
    }
    for (const k of toDel) localStorage.removeItem(k);
  } catch {}
}
function reclaimUnreferencedImageBlobs(protectedKeys){
  const prot = protectedKeys instanceof Set ? protectedKeys : new Set(Array.isArray(protectedKeys) ? protectedKeys : []);
  const exclusiveLock = hasExclusiveWebLock();
  let reclaimed = 0;
  try {
    // R15 P1-1 + R16 P1-1/P1-2: True 2-Phase Monotonic Dekker Mutual Exclusion using per-blob atomic
    // `axd_gc_<imgKey>` keys (ZERO cross-tab JSON clobbering, ZERO reliance on post-delete restore):
    // Phase 1: Confirm `axd_gc_<k>` exists in `localStorage` BEFORE scanning committed refs.
    //          (For legacy pre-R9 unscoped keys lacking `__`, pre-screen refs then publish `axd_gc_<k>`.)
    // Phase 2: Scan committed refs via `collectCommittedLocalImgRefs()`; if `liveRefs.has(k)`, leave `k`
    //          untouched (and in lockless mode keep `axd_gc_<k>` monotonic until `k` is physically gone!).
    // Phase 3: Delete `k` via `localStorage.removeItem(k)`, and ONLY AFTER `k` is gone, remove `axd_gc_<k>`.
    const candidates = [];
    const seen = new Set();
    for (const k of listGcClaimedImgKeys()) {
      if (!seen.has(k)) { seen.add(k); candidates.push(k); }
    }
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k || !isImageBlobKey(k) || seen.has(k)) continue;
      if (exclusiveLock || k.indexOf("__") === -1) {
        seen.add(k);
        candidates.push(k);
      }
    }
    for (const k of candidates) {
      if (prot.has(k)) continue;
      if (!exclusiveLock && !hasGcClaim(k)) {
        if (collectCommittedLocalImgRefs().has(k)) continue;
        if (!setGcClaim(k)) continue;
      }
      if (!exclusiveLock && !hasGcClaim(k)) continue;
      const liveRefs = collectCommittedLocalImgRefs();
      if (liveRefs.has(k)) {
        if (exclusiveLock) removeGcClaim(k);
        continue;
      }
      if (localStorage.getItem(k) === null) {
        removeGcClaim(k);
        continue;
      }
      localStorage.removeItem(k);
      reclaimed++;
      if (localStorage.getItem(k) === null) removeGcClaim(k);
      break;
    }
  } catch {}
  return reclaimed;
}
function setBlobWithQuotaReclaim(key, val, protectedKeys){
  try {
    localStorage.setItem(key, val);
    return;
  } catch (e) {
    while (reclaimUnreferencedImageBlobs(protectedKeys) > 0) {
      try {
        localStorage.setItem(key, val);
        return;
      } catch {}
    }
    throw e;
  }
}
function findExistingChatImageKey(cid, img, extraCandidateRefs, committedRefs){
  const live = committedRefs instanceof Set ? committedRefs : collectCommittedLocalImgRefs();
  const preferredKey = FB_IMG_PREFIX + cid + "__" + hashString64(img);
  try {
    if (!hasGcClaim(preferredKey) && live.has(preferredKey) && localStorage.getItem(preferredKey) === img) return preferredKey;
  } catch {}
  const pref = FB_IMG_PREFIX + cid + "__";
  try {
    for (const k of live) {
      if (!k || !k.startsWith(pref) || k === preferredKey || hasGcClaim(k)) continue;
      if (localStorage.getItem(k) === img) return k;
    }
  } catch {}
  if (extraCandidateRefs) {
    for (const k of extraCandidateRefs) {
      try {
        if (!hasGcClaim(k) && live.has(k) && localStorage.getItem(k) === img) return k;
      } catch {}
    }
  }
  return null;
}
)HTML";

    static constexpr std::string_view kPart2_img_ext = R"HTML(function externalizeChatImages(toStore, newlyWrittenImgKeys, existingChatImgRefs){
  const tracked = Array.isArray(newlyWrittenImgKeys) ? newlyWrittenImgKeys : [];
  const usedImgMap = new Map();
  // R13 P1-3: Per-call dedup map so identical multi-MiB attachments within ONE save reuse a single
  // blob copy without exposing uncommitted blobs to OTHER tabs (preserving R12 P1-5 100%)!
  const inCallContentToKey = new Map();
  const cid = String(toStore && toStore.id ? toStore.id : "chat");
  const exclusiveLock = hasExclusiveWebLock();
  const committedRefs = collectCommittedLocalImgRefs();
  const protectedKeys = new Set(tracked);
  let changed = false;
  const outMsgs = toStore.messages.map(m => {
    if (!m || typeof m !== "object") return m;
    const hasImgs = Array.isArray(m.images) && m.images.length > 0;
    const hasMissingRefs = Array.isArray(m._missingImgRefs) && m._missingImgRefs.length > 0;
    const hasInternalFlags = Boolean(m._missingImages || m._hydrationFailed || hasMissingRefs);
    if (!hasImgs && !hasInternalFlags) return m;
    let msgChanged = hasInternalFlags;
    const extHydrated = (hasImgs ? m.images : []).map(img => {
      if (typeof img === "string" && img.length >= 256) {
        if (inCallContentToKey.has(img)) {
          const inCallKey = inCallContentToKey.get(img);
          usedImgMap.set(inCallKey, img);
          protectedKeys.add(inCallKey);
          msgChanged = true;
          return { __imgRef: inCallKey };
        }
        const chatScopePrefix = FB_IMG_PREFIX + cid + "__";
        const preferredKey = chatScopePrefix + hashString64(img);
        const existingKey = findExistingChatImageKey(cid, img, existingChatImgRefs, committedRefs);
        let imgKey = "";
        if (existingKey !== null) {
          const isChatScoped = existingKey.startsWith(chatScopePrefix);
          if (isChatScoped && (existingKey === preferredKey || !exclusiveLock)) {
            imgKey = existingKey;
          } else {
            // Migrate unscoped legacy blobs (`7bf2afb` global hashes) to per-chat scoped keys whenever quota
            // permits, or migrate chat-scoped legacy blobs to canonical hash under Web Lock; on tight 5 MiB
            // quota, cleanly reuse existing committed blob with 0 extra bytes!
            const targetKey = exclusiveLock
                ? preferredKey
                : (preferredKey + "__g" + (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 6));
            try {
              const cur = localStorage.getItem(targetKey);
              if (cur === null) {
                localStorage.setItem(targetKey, img);
                tracked.push(targetKey);
                protectedKeys.add(targetKey);
                imgKey = targetKey;
              } else if (cur === img && committedRefs.has(targetKey)) {
                imgKey = targetKey;
              } else {
                const genKey = preferredKey + "__g" + (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 6);
                localStorage.setItem(genKey, img);
                tracked.push(genKey);
                protectedKeys.add(genKey);
                imgKey = genKey;
              }
            } catch {
              imgKey = existingKey;
            }
          }
        } else {
          imgKey = exclusiveLock
              ? preferredKey
              : (preferredKey + "__g" + (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 6));
          const cur = localStorage.getItem(imgKey);
          if (cur === null) {
            setBlobWithQuotaReclaim(imgKey, img, protectedKeys);
            tracked.push(imgKey);
            protectedKeys.add(imgKey);
          } else if (cur === img && committedRefs.has(imgKey)) {
            protectedKeys.add(imgKey);
          } else {
            imgKey = preferredKey + "__g" + (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 6);
            setBlobWithQuotaReclaim(imgKey, img, protectedKeys);
            tracked.push(imgKey);
            protectedKeys.add(imgKey);
          }
        }
        inCallContentToKey.set(img, imgKey);
        usedImgMap.set(imgKey, img);
        protectedKeys.add(imgKey);
        msgChanged = true;
        return { __imgRef: imgKey };
      }
      return img;
    });
    let nextImgs = extHydrated;
    if (hasMissingRefs) {
      // R12 P1-4: Reconstruct exact original multi-image slot order `[missing@0, Y@1] -> [refX@0, refY@1]`!
      const totalSlots = extHydrated.length + m._missingImgRefs.length;
      const slotted = new Array(totalSlots);
      const overflowMissing = [];
      for (const mr of m._missingImgRefs) {
        const ref = (mr && typeof mr === "object") ? mr.ref : mr;
        const origIdx = (mr && typeof mr === "object" && typeof mr.idx === "number") ? mr.idx : -1;
        if (typeof ref !== "string" || !ref) continue;
        if (origIdx >= 0 && origIdx < totalSlots && slotted[origIdx] === undefined) {
          slotted[origIdx] = { __imgRef: ref };
        } else {
          overflowMissing.push({ __imgRef: ref });
        }
      }
      let hi = 0;
      for (let s = 0; s < totalSlots; s++) {
        if (slotted[s] === undefined) {
          if (hi < extHydrated.length) slotted[s] = extHydrated[hi++];
          else if (overflowMissing.length) slotted[s] = overflowMissing.shift();
        }
      }
      while (hi < extHydrated.length) slotted.push(extHydrated[hi++]);
      while (overflowMissing.length) slotted.push(overflowMissing.shift());
      nextImgs = slotted.filter(x => x !== undefined);
      msgChanged = true;
    }
    if (!msgChanged) return m;
    changed = true;
    const cleaned = Object.assign({}, m, { images: nextImgs });
    delete cleaned._missingImages;
    delete cleaned._hydrationFailed;
    delete cleaned._missingImgRefs;
    return cleaned;
  });
  return {
    record: changed ? Object.assign({}, toStore, { messages: outMsgs }) : toStore,
    newlyWrittenImgKeys: tracked,
    usedImgMap,
    protectedKeys
  };
}
)HTML";

    static constexpr std::string_view kPart2_img_slot = R"HTML(function msgImagesMissing(m){
  return Boolean(m && ((m._missingImages || 0) > 0 || m._hydrationFailed));
}
// R15 P1-3: Reconstruct exact original slot array (`0..N-1`) combining hydrated images and
// `{ idx, ref }` missing refs so partial/shifting multi-image recovery NEVER duplicates or swaps slots!
function reconstructImageSlotMap(msg){
  const hydrated = (msg && Array.isArray(msg.images)) ? msg.images : [];
  const missing = (msg && Array.isArray(msg._missingImgRefs)) ? msg._missingImgRefs : [];
  const totalSlots = hydrated.length + missing.length;
  const slots = new Array(totalSlots);
  const overflow = [];
  for (const mr of missing) {
    const ref = (mr && typeof mr === "object") ? mr.ref : mr;
    const origIdx = (mr && typeof mr === "object" && typeof mr.idx === "number") ? mr.idx : -1;
    if (typeof ref !== "string" || !ref) continue;
    if (origIdx >= 0 && origIdx < totalSlots && slots[origIdx] === undefined) {
      slots[origIdx] = { kind: "missing", ref };
    } else {
      overflow.push({ kind: "missing", ref });
    }
  }
  let hi = 0;
  for (let s = 0; s < totalSlots; s++) {
    if (slots[s] === undefined) {
      if (hi < hydrated.length) slots[s] = { kind: "data", data: hydrated[hi++] };
      else if (overflow.length) slots[s] = overflow.shift();
    }
  }
  while (hi < hydrated.length) slots.push({ kind: "data", data: hydrated[hi++] });
  while (overflow.length) slots.push(overflow.shift());
  return slots.filter(x => x !== undefined);
}
function applySlotMapToMessage(msg, slots){
  const nextImgs = [];
  const nextMissing = [];
  for (let i = 0; i < slots.length; i++) {
    const sl = slots[i];
    if (!sl) continue;
    if (sl.kind === "data") nextImgs.push(sl.data);
    else if (sl.kind === "missing" && sl.ref) nextMissing.push({ idx: i, ref: sl.ref });
  }
  msg.images = nextImgs;
  if (nextMissing.length > 0) {
    msg._missingImages = nextMissing.length;
    msg._hydrationFailed = true;
    msg._missingImgRefs = nextMissing;
  } else {
    delete msg._missingImages;
    delete msg._hydrationFailed;
    delete msg._missingImgRefs;
  }
  return msg;
}
function reconcileEditMessageImages(editedMsg, latestTarget, opts){
  if (!editedMsg || !latestTarget) return null;
  if (!opts.editHadMissingImagesAtStart && !msgImagesMissing(latestTarget)) return null;
  const startSnap = {
    images: Array.isArray(opts.editStartImages) ? opts.editStartImages : [],
    _missingImgRefs: Array.isArray(opts.editStartMissingImgRefs) ? opts.editStartMissingImgRefs : []
  };
  const startSlots = reconstructImageSlotMap(startSnap);
  const latestSlots = reconstructImageSlotMap(latestTarget);
  const latestComplete = !msgImagesMissing(latestTarget);
  const anySlotRecovered = Boolean(opts.editHadMissingImagesAtStart) && (
      (latestComplete && latestSlots.length > 0) ||
      latestSlots.some((ls, i) => ls && ls.kind === "data" && (!startSlots[i] || startSlots[i].kind === "missing"))
  );
  if (opts.editUserModifiedImages) {
    return anySlotRecovered ? "edit_images_recovered_conflict" : null;
  }
  // Text-only edit: build ONE consistent slot-merged image set (never mixing images from start with
  // `_missingImgRefs` from latest!). When slot counts match, prefer hydrated data from latest then start.
  let finalSlots;
  if (startSlots.length > 0 && startSlots.length === latestSlots.length) {
    finalSlots = latestSlots.map((ls, i) =>
        (ls && ls.kind === "data") ? ls : ((startSlots[i] && startSlots[i].kind === "data") ? startSlots[i] : ls));
  } else {
    finalSlots = latestSlots;
  }
  applySlotMapToMessage(editedMsg, finalSlots);
  return null;
}
function pickBetterMessageImages(primary, secondary){
  if (!secondary || !Array.isArray(secondary.images)) return primary;
  const pMissing = msgImagesMissing(primary);
  const sMissing = msgImagesMissing(secondary);
  if (pMissing || sMissing) {
    const pSlots = reconstructImageSlotMap(primary);
    const sSlots = reconstructImageSlotMap(secondary);
    if (pSlots.length > 0 && pSlots.length === sSlots.length) {
      let improved = false;
      const mergedSlots = pSlots.map((ps, i) => {
        const ss = sSlots[i];
        if (ps && ps.kind === "data") return ps;
        if (ss && ss.kind === "data") { improved = true; return ss; }
        return ps || ss;
      });
      if (improved) {
        return applySlotMapToMessage(Object.assign({}, primary), mergedSlots);
      }
    }
  }
  const pLen = Array.isArray(primary.images) ? primary.images.length : 0;
  const sLen = secondary.images.length;
  // R11 P1-1 + R12 P1-2: ALWAYS prefer a complete (zero-missing) image array over a partially hydrated one;
  // on equal completeness, prefer the larger valid image array!
  const takeSecondary = (pMissing && !sMissing && sLen >= pLen) ||
                        (pMissing === sMissing && sLen > pLen);
  if (!takeSecondary) return primary;
  const out = Object.assign({}, primary, { images: secondary.images.slice() });
  if (!sMissing) {
    delete out._missingImages;
    delete out._hydrationFailed;
    delete out._missingImgRefs;
  } else {
    out._missingImages = secondary._missingImages;
    out._hydrationFailed = Boolean(secondary._hydrationFailed);
    if (Array.isArray(secondary._missingImgRefs) && secondary._missingImgRefs.length) {
      out._missingImgRefs = secondary._missingImgRefs.map(x => (x && typeof x === "object") ? Object.assign({}, x) : x);
    } else {
      delete out._missingImgRefs;
    }
  }
  return out;
}
function hydrateChatImages(chatObj, hydrateOpts = null){
  if (!chatObj || !Array.isArray(chatObj.messages)) return chatObj;
  const silent = Boolean(hydrateOpts && hydrateOpts.silent);
  let missingCount = 0;
  for (const m of chatObj.messages) {
    if (!m || !Array.isArray(m.images) || !m.images.length) continue;
    const resolved = [];
    const missingRefs = [];
    for (let idx = 0; idx < m.images.length; idx++) {
      const entry = m.images[idx];
      if (entry && typeof entry === "object" && typeof entry.__imgRef === "string") {
        let raw = null;
        try { raw = localStorage.getItem(entry.__imgRef); } catch {}
        if (raw !== null) {
          resolved.push(raw);
        } else {
          missingCount++;
          m._missingImages = (m._missingImages || 0) + 1;
          m._hydrationFailed = true;
          missingRefs.push({ idx, ref: entry.__imgRef });
        }
      } else if (typeof entry === "string" && entry.length > 0) {
        resolved.push(entry);
      }
    }
    m.images = resolved;
    if (missingRefs.length) m._missingImgRefs = missingRefs;
  }
  if (missingCount > 0) {
    chatObj._hydrationFailed = true;
    // R16 P1-3: Record sticky in-memory + per-chat deferred marker immediately on hydration failure
    // so restoring the blob later while IDB still fails to open NEVER bypasses the IDB base guard!
    if (chatObj.id) {
      _needsIdbBaseChatIds.add(chatObj.id);
      markPersistedDeferredChat(chatObj.id);
    }
    if (!silent) {
      try { showTransientNotice("Some cached image attachments could not be restored from browser storage."); } catch {}
    }
  }
  return chatObj;
}
function extractImgRefsFromRaw(rawStr, outSet){
  if (typeof rawStr !== "string" || rawStr.indexOf("__imgRef") === -1) return;
  try {
    const obj = JSON.parse(rawStr);
    if (!obj || !Array.isArray(obj.messages)) return;
    for (const m of obj.messages) {
      if (!m || !Array.isArray(m.images)) continue;
      for (const e of m.images) {
        if (e && typeof e === "object" && typeof e.__imgRef === "string" && isImageBlobKey(e.__imgRef)) {
          outSet.add(e.__imgRef);
        }
      }
    }
  } catch {}
}
function gcLocalImageBlobs(candidateRefs, gcOpts = {}){
  if (!candidateRefs || candidateRefs.size === 0) return;
  // R11 P1-2 + R12 P1-5/P1-6 + R16 P1-1/P1-2: Without a real cross-tab Web Lock, DEFER routine/post-recovery/post-save GC
  // by recording unreferenced candidates as per-blob `axd_gc_<imgKey>` claims (reclaimed safely on quota pressure or under exclusive Web Lock!).
  // Allow immediate lockless deletion ONLY for: (a) rollback of uncommitted temp blobs (`allowRollback: true`),
  // or (b) blobs strictly scoped to a confirmed-deleted chat ID (`confirmedDeletedChatId`).
  const exclusiveLock = hasExclusiveWebLock();
  const allowRollback = Boolean(gcOpts && gcOpts.allowRollback);
  const delCid = (gcOpts && typeof gcOpts.confirmedDeletedChatId === "string" && gcOpts.confirmedDeletedChatId)
      ? gcOpts.confirmedDeletedChatId : "";
  if (!exclusiveLock && !allowRollback && !delCid) {
    recordPendingImgGc(candidateRefs);
    return;
  }
  const delPref = delCid ? (FB_IMG_PREFIX + delCid + "__") : "";
  const liveRefs = collectCommittedLocalImgRefs();
  try {
    const toCheck = new Set(candidateRefs);
    if (exclusiveLock) {
      for (const k of listGcClaimedImgKeys()) toCheck.add(k);
    }
    for (const ref of toCheck) {
      if (!exclusiveLock && !allowRollback && delPref && !ref.startsWith(delPref)) continue;
      if (!liveRefs.has(ref) && localStorage.getItem(ref) !== null) {
        localStorage.removeItem(ref);
      }
      if (!liveRefs.has(ref) && localStorage.getItem(ref) === null) {
        removeGcClaim(ref);
      } else if (exclusiveLock && liveRefs.has(ref)) {
        removeGcClaim(ref);
      }
    }
  } catch {}
}
)HTML";

    static constexpr std::string_view kPart2_img2 = R"HTML(function newChatId(){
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
function ensureChatTracking(chat){
  if (!chat || typeof chat !== "object") return chat;
  if (!Array.isArray(chat.deletedMsgIds)) chat.deletedMsgIds = [];
  if (!(chat.unsavedMsgIds instanceof Set)) {
    chat.unsavedMsgIds = new Set(Array.isArray(chat.unsavedMsgIds) ? chat.unsavedMsgIds : []);
  }
  if (!(chat.unsavedDeletedMsgIds instanceof Set)) {
    chat.unsavedDeletedMsgIds = new Set(Array.isArray(chat.unsavedDeletedMsgIds) ? chat.unsavedDeletedMsgIds : []);
  }
  return chat;
}
function hasUnsavedChanges(chat){
  return Boolean(chat && ((chat.unsavedMsgIds && chat.unsavedMsgIds.size > 0) ||
                          (chat.unsavedDeletedMsgIds && chat.unsavedDeletedMsgIds.size > 0)));
}
function makeEmptyChat(){
  return ensureChatTracking({
    id: newChatId(), title: "", messages: [], deletedMsgIds: [],
    rev: 0, baseRev: 0, updatedAt: Date.now(), persisted: false
  });
}
function normalizeIndexObject(raw){
  if (raw && typeof raw === "object") {
    return {
      order: Array.isArray(raw.order) ? raw.order.filter(x => typeof x === "string") : [],
      deleted: (raw.deleted && typeof raw.deleted === "object") ? Object.assign({}, raw.deleted) : {}
    };
  }
  return { order: [], deleted: {} };
}
function readChatIndex(){
  try {
    return normalizeIndexObject(JSON.parse(localStorage.getItem(CHAT_INDEX_KEY) || "null"));
  } catch {}
  return { order: [], deleted: {} };
}
function writeChatIndex(idx){
  localStorage.setItem(CHAT_INDEX_KEY, JSON.stringify({ order: idx.order, deleted: idx.deleted }));
}
function normalizeChatObject(item, fallbackId, hydrateOpts = null){
  if (!item || typeof item !== "object" || !Array.isArray(item.messages)) return null;
  const cid = (typeof item.id === "string" && item.id) ? item.id : (fallbackId || newChatId());
  const rev = (typeof item.rev === "number") ? item.rev : 1;
  const delIds = Array.isArray(item.deletedMsgIds)
      ? item.deletedMsgIds.filter(x => typeof x === "string" && x)
      : [];
  const c = ensureChatTracking({
    id: cid,
    title: item.title || "",
    messages: item.messages.map(m => Object.assign({}, m)),
    deletedMsgIds: delIds,
    rev,
    baseRev: rev,
    updatedAt: (typeof item.updatedAt === "number") ? item.updatedAt : 0,
    persisted: true
  });
  if (item._isDelta) c._isDelta = true;
  hydrateChatImages(c, hydrateOpts);
  ensureMsgIds(c);
  return c;
}
// R8 P1-6: Deterministic content signature so same-rev concurrent merges are ALWAYS detected on sync!
function chatContentSig(c){
  if (!c || typeof c !== "object") return "";
  const msgs = Array.isArray(c.messages) ? c.messages : [];
  const mSig = msgs.map(m => {
    if (!m || typeof m !== "object") return "";
    const tcLen = Array.isArray(m.tool_calls) ? m.tool_calls.length : 0;
    const imgSig = Array.isArray(m.images)
        ? m.images.map(u => hashString64(typeof u === "string" ? u.slice(0, 64) + ":" + u.length + ":" + u.slice(-32) : "")).join(",")
        : "";
    return (m.id || "") + ":" + (m.role || "") + ":" + hashString64(m.text || "") + ":" +
           (m.reasoning || "").length + ":" + tcLen + ":" + imgSig + ":" + (msgImagesMissing(m) ? "1" : "0") + ":" +
           (m.replacesMsgId || "") + ":" + (m.regenRootId || "");
  }).join("|");
  const dSig = Array.isArray(c.deletedMsgIds) ? c.deletedMsgIds.slice().sort().join(",") : "";
  return (c.title || "") + "#" + mSig + "#" + dSig;
}
function mergeStoredVersions(records, id, baseRecord = null){
  if (!records.length && !baseRecord) return null;
  // R10 P1-1: Fold non-delta base records before deltas, and if an existing IDB `baseRecord`
  // is supplied, start directly from `baseRecord` so delta replies never orphan when their parent is in IDB!
  const sorted = records.slice().sort((a, b) =>
      ((a && a._isDelta ? 1 : 0) - (b && b._isDelta ? 1 : 0)) ||
      ((a.rev || 0) - (b.rev || 0)) ||
      ((a.updatedAt || 0) - (b.updatedAt || 0)));
  let acc = baseRecord ? ensureChatTracking({
    id: baseRecord.id || id,
    title: baseRecord.title || "",
    messages: (baseRecord.messages || []).map(m => Object.assign({}, m)),
    deletedMsgIds: (baseRecord.deletedMsgIds || []).slice(),
    rev: baseRecord.rev || 0,
    baseRev: baseRecord.rev || 0,
    updatedAt: baseRecord.updatedAt || 0,
    persisted: true
  }) : sorted.shift();
  if (!acc) return null;
  let hadHydrationFail = Boolean(acc._hydrationFailed);
  for (let i = 0; i < sorted.length; i++) {
    const nxt = sorted[i];
    if (nxt._hydrationFailed) hadHydrationFail = true;
    const delUnion = new Set([...(acc.deletedMsgIds || []), ...(nxt.deletedMsgIds || [])]);
    const mergedMsgs = mergeConcurrentMessages(acc.messages, nxt.messages, null, delUnion);
    acc = ensureChatTracking({
      id: acc.id || id,
      title: nxt.title || acc.title || "",
      messages: mergedMsgs,
      deletedMsgIds: Array.from(delUnion),
      rev: Math.max(acc.rev || 0, nxt.rev || 0),
      baseRev: Math.max(acc.rev || 0, nxt.rev || 0),
      updatedAt: Math.max(acc.updatedAt || 0, nxt.updatedAt || 0),
      persisted: true
    });
  }
  // R11 P1-1: Propagate `_hydrationFailed` whenever ANY message has `_missingImages > 0`
  // (even if `images.length > 0` from partial 1-of-2 hydration)!
  if (acc.messages.some(m => msgImagesMissing(m))) {
    acc._hydrationFailed = true;
  }
  return acc;
}
function readChatItemWithKeys(id, baseRecord = null, hydrateOpts = null){
  const recs = [];
  const keys = [];
  try {
    const raw = localStorage.getItem(CHAT_PREFIX + id);
    if (raw !== null) {
      const c = normalizeChatObject(JSON.parse(raw), id, hydrateOpts);
      if (c) { recs.push(c); keys.push({ key: CHAT_PREFIX + id, raw, parsed: c }); }
    }
  } catch {}
  try {
    const fbPref = FB_CHAT_PREFIX + id + "__";
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k || !k.startsWith(fbPref)) continue;
      try {
        const raw = localStorage.getItem(k);
        if (raw === null) continue;
        const c = normalizeChatObject(JSON.parse(raw), id, hydrateOpts);
        if (c) { recs.push(c); keys.push({ key: k, raw, parsed: c }); }
      } catch {}
    }
  } catch {}
  return { chat: mergeStoredVersions(recs, id, baseRecord), keys, recs };
}
function readChatItem(id, baseRecord = null, hydrateOpts = null){
  return readChatItemWithKeys(id, baseRecord, hydrateOpts).chat;
}
function hasUnresolvedLocalHydration(cid){
  if (!cid) return false;
  try {
    const res = readChatItemWithKeys(cid, null, { silent: true });
    const fbChat = res.chat;
    if (fbChat && (fbChat._hydrationFailed || fbChat.messages.some(m => msgImagesMissing(m)))) {
      return true;
    }
    const delSet = new Set(fbChat && Array.isArray(fbChat.deletedMsgIds) ? fbChat.deletedMsgIds : []);
    for (const sk of (res.keys || [])) {
      const p = sk && sk.parsed;
      if (!p || !Array.isArray(p.messages)) continue;
      if (p.messages.some(m => m && !delSet.has(m.id) && !(m.parentUserMsgId && delSet.has(m.parentUserMsgId)) && msgImagesMissing(m))) {
        return true;
      }
    }
  } catch {}
  return false;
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
)HTML";

    static constexpr std::string_view kPart2a = R"HTML(function readTombstoneMirror(){
  try {
    const raw = JSON.parse(localStorage.getItem(TOMBSTONE_MIRROR_KEY) || "null");
    if (raw && typeof raw === "object") return Object.assign({}, raw);
  } catch {}
  return {};
}
function mergeTombstoneMirror(deletedMap){
  if (!IDB_FACTORY || !deletedMap || typeof deletedMap !== "object") return false;
  try {
    const cur = readTombstoneMirror();
    let changed = false;
    for (const [k, v] of Object.entries(deletedMap)) {
      if (v && !cur[k]) { cur[k] = v; changed = true; }
    }
    if (changed) localStorage.setItem(TOMBSTONE_MIRROR_KEY, JSON.stringify(cur));
    return true;
  } catch {
    return false;
  }
}
function readFallbackJournal(){
  try {
    const raw = JSON.parse(localStorage.getItem(FALLBACK_JOURNAL_KEY) || "null");
    if (raw && typeof raw === "object") {
      return {
        dirty: (raw.dirty && typeof raw.dirty === "object") ? Object.assign({}, raw.dirty) : {},
        deleted: (raw.deleted && typeof raw.deleted === "object") ? Object.assign({}, raw.deleted) : {}
      };
    }
  } catch {}
  return { dirty: {}, deleted: {} };
}
function hasFallbackJournal(){
  if (!IDB_FACTORY) return false;
  const j = readFallbackJournal();
  return Object.keys(j.dirty).length > 0 || Object.keys(j.deleted).length > 0;
}
function readPerChatDeletedMap(){
  const map = {};
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!isDeleteTombstoneKey(k)) continue;
      const cid = parseDeleteTombstoneChatId(k);
      const ts = Number(localStorage.getItem(k) || "0") || 1;
      if (cid) map[cid] = ts;
    }
  } catch {}
  return map;
}
function computeLocalChatRawSig(cid){
  const parts = [];
  const refs = new Set();
  try {
    const legKey = CHAT_PREFIX + cid;
    const legRaw = localStorage.getItem(legKey);
    if (legRaw !== null) {
      parts.push(legKey + ":" + legRaw.length);
      extractImgRefsFromRaw(legRaw, refs);
    }
    const fbPref = FB_CHAT_PREFIX + cid + "__";
    const fbKeys = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(fbPref)) fbKeys.push(k);
    }
    fbKeys.sort();
    for (const k of fbKeys) {
      const r = localStorage.getItem(k) || "";
      parts.push(k + ":" + r.length);
      extractImgRefsFromRaw(r, refs);
    }
    const sortedRefs = Array.from(refs).sort();
    for (const ref of sortedRefs) {
      parts.push(ref + "=" + (localStorage.getItem(ref) !== null ? "1" : "0"));
    }
  } catch {}
  return parts.join("|");
}
function hasPendingLocalReconcile(){
  if (!IDB_FACTORY) return false;
  const checkedDeferred = new Set();
  const isDeferredUnchanged = (cid) => {
    if (!_deferredHydrationSigByChat.has(cid)) return false;
    if (checkedDeferred.has(cid)) return true;
    checkedDeferred.add(cid);
    return _deferredHydrationSigByChat.get(cid) === computeLocalChatRawSig(cid);
  };
  const j = readFallbackJournal();
  if (Object.keys(j.deleted).length > 0) return true;
  for (const cid of Object.keys(j.dirty)) {
    if (!isDeferredUnchanged(cid)) return true;
  }
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      let cid = "";
      if (isChatRecordKey(k)) cid = k.slice(CHAT_PREFIX.length);
      else if (isFallbackChatKey(k)) cid = parseFallbackChatId(k);
      if (cid) {
        if (isDeferredUnchanged(cid)) continue;
        return true;
      }
      if (isDeleteTombstoneKey(k)) {
        const did = parseDeleteTombstoneChatId(k);
        if (did && !_syncedIdbDeletedIds.has(did)) return true;
      }
    }
    if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1" && localStorage.getItem("axd_chats") !== null) {
      return true;
    }
  } catch {}
  const lsDel = readChatIndex().deleted;
  for (const did of Object.keys(lsDel)) {
    if (lsDel[did] && !_syncedIdbDeletedIds.has(did)) return true;
  }
  const mirDel = readTombstoneMirror();
  for (const did of Object.keys(mirDel)) {
    if (mirDel[did] && !_syncedIdbDeletedIds.has(did)) return true;
  }
  return false;
}
function recordFallbackDirty(chatId){
  if (!IDB_FACTORY || !chatId) return true;
  try {
    const j = readFallbackJournal();
    if (j.deleted[chatId]) return false;
    j.dirty[chatId] = Date.now() + "_" + (++_fbSeq);
    localStorage.setItem(FALLBACK_JOURNAL_KEY, JSON.stringify(j));
    return true;
  } catch {
    return false;
  }
}
function recordFallbackDeleted(chatId, ts){
  if (!IDB_FACTORY || !chatId) return true;
  const stamp = String(ts || Date.now()) + "_" + (++_fbSeq);
  let ok = false;
  try {
    const j = readFallbackJournal();
    delete j.dirty[chatId];
    j.deleted[chatId] = stamp;
    localStorage.setItem(FALLBACK_JOURNAL_KEY, JSON.stringify(j));
    ok = true;
  } catch {}
  if (mergeTombstoneMirror({ [chatId]: ts || Date.now() })) ok = true;
  return ok;
}
function removeLocalChatPayloads(chatId, isConfirmedDeleted = true){
  const removedRefs = new Set();
  try {
    const legRaw = localStorage.getItem(CHAT_PREFIX + chatId);
    if (legRaw !== null) {
      extractImgRefsFromRaw(legRaw, removedRefs);
      localStorage.removeItem(CHAT_PREFIX + chatId);
    }
    const fbPref = FB_CHAT_PREFIX + chatId + "__";
    const imgPref = FB_IMG_PREFIX + chatId + "__";
    const toRm = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(fbPref)) toRm.push(k);
      else if (k && k.startsWith(imgPref)) removedRefs.add(k);
    }
    for (const k of toRm) {
      extractImgRefsFromRaw(localStorage.getItem(k), removedRefs);
      localStorage.removeItem(k);
    }
  } catch {}
  gcLocalImageBlobs(removedRefs, isConfirmedDeleted ? { confirmedDeletedChatId: chatId } : {});
}
function persistLocalTombstone(chatId, delTs){
  // R7 P1-3 + R8 P1-3: Persist independent per-chat tombstone `axd_del_<chatId>` FIRST
  // (immune to stale `axd_chat_index` overwrites!) and NEVER delete original localStorage
  // chat payloads unless tombstone persistence actually succeeded!
  let durable = false;
  const ts = delTs || Date.now();
  try {
    localStorage.setItem(FB_DEL_PREFIX + chatId, String(ts));
    durable = true;
  } catch {}
  try {
    const idx = readChatIndex();
    for (const lid of _locallyDeletedChatIds) {
      idx.order = idx.order.filter(x => x !== lid);
      if (!idx.deleted[lid]) idx.deleted[lid] = ts;
    }
    idx.order = idx.order.filter(x => x !== chatId);
    idx.deleted[chatId] = ts;
    writeChatIndex(idx);
    durable = true;
  } catch {}
  if (IDB_FACTORY) {
    const jOk = recordFallbackDeleted(chatId, ts);
    if (jOk) durable = true;
  }
  if (!durable) return false;
  removeLocalChatPayloads(chatId);
  return true;
}
function saveChatDraft(chatId){
  if (!chatId || !promptEl) return;
  const txt = promptEl.value || "";
  const imgs = pendingImages.slice();
  if (!txt && !imgs.length) chatDrafts.delete(chatId);
  else chatDrafts.set(chatId, { text: txt, images: imgs });
}
function restoreChatDraft(chatId){
  if (!promptEl) return;
  const d = (chatId && chatDrafts.get(chatId)) || { text: "", images: [] };
  promptEl.value = d.text || "";
  promptEl.style.height = "auto";
  pendingImages = Array.isArray(d.images) ? d.images.slice() : [];
  renderImageStrip();
}
function switchActiveChat(nextChatId){
  // R7 P1-4: Re-selecting the already active chat is a no-op (NEVER wipe its live draft/images!).
  if (!nextChatId || nextChatId === activeChatId) return;
  if (activeChatId) {
    saveChatDraft(activeChatId);
    if (editingState && editingState.chatId !== nextChatId) clearEditMode(false);
  }
  activeChatId = nextChatId;
  restoreChatDraft(activeChatId);
  renderSidebar();
  renderChat();
}
function loadAllChatsFromLocalStorage(){
  const idx = readChatIndex();
  const mirrorDel = IDB_FACTORY ? readTombstoneMirror() : {};
  const perChatDel = readPerChatDeletedMap();
  const isDel = (id) => Boolean(idx.deleted[id] || mirrorDel[id] || perChatDel[id] || _locallyDeletedChatIds.has(id));
  const seen = new Set();
  const list = [];
  for (const id of idx.order) {
    if (isDel(id) || seen.has(id)) continue;
    const c = readChatItem(id);
    if (c) { seen.add(id); list.push(c); }
  }
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k) continue;
      let id = "";
      if (isChatRecordKey(k)) id = k.slice(CHAT_PREFIX.length);
      else if (isFallbackChatKey(k)) id = parseFallbackChatId(k);
      else continue;
      if (!id || isDel(id) || seen.has(id)) continue;
      const c = readChatItem(id);
      if (c) { seen.add(id); list.push(c); }
    }
  } catch {}
  if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1") {
    for (const lc of readLegacyChatsArray()) {
      if (isDel(lc.id) || seen.has(lc.id)) continue;
      seen.add(lc.id);
      list.push(lc);
    }
  }
  return list;
}
function loadAllChatsFromStorage(){
  return loadAllChatsFromLocalStorage();
}

const IDB_FACTORY = (typeof window !== "undefined" && window.indexedDB) ? window.indexedDB : null;
// R5 P1-5 & P1-6: `idbActive` becomes true ONLY after IDB opens AND initial migration / fallback
// journal reconciliation commits! Before that (or on IDB quota/outage), reads stay on localStorage.
let idbActive = false;
let _idbPromise = null;
let _storeInitPromise = null;
const _pendingCreates = new Map();
let _syncChan = null;
try {
  if (typeof window !== "undefined" && typeof window.BroadcastChannel === "function") {
    _syncChan = new window.BroadcastChannel("axd_chat_sync");
  }
} catch {}

if (!IDB_FACTORY) migrateLegacyChats();
let chats = loadAllChatsFromLocalStorage();
if (!chats.length) {
  const first = makeEmptyChat();
  chats = [first];
}
let activeChatId = chats[0].id;
let pendingImages = [];
let editingState = null; // { chatId, msgId } (resolved dynamically via findIndex inside store tx)
let abortCtrl = null;
let turnBusy = false;
let activeTurnChatId = null;
let serverInfo = { model: "default", loaded: false, loadedModel: "", vision: false, max_context: 4096 };

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
)HTML";

    static constexpr std::string_view kPart2b = R"HTML(function showStorageFullBanner(){
  storageQuotaExceeded = true;
  const b = $("loadBanner");
  if (b) { b.textContent = t("storageFull"); b.classList.add("show"); }
}
function showTransientNotice(msg){
  const b = $("loadBanner");
  if (b && msg) { b.textContent = msg; b.classList.add("show"); }
}
function isQuotaError(err){
  if (!err) return false;
  if (err.name === "QuotaExceededError" || err.code === 22) return true;
  const m = String(err.message || "");
  return m.includes("QuotaExceededError") || m.toLowerCase().includes("quota");
}
function notifyStorageSync(chatId){
  try { if (_syncChan) _syncChan.postMessage({ type: "sync", chatId: chatId || "", ts: Date.now() }); } catch {}
  if (idbActive) {
    try { localStorage.setItem(CHAT_SYNC_PING_KEY, (chatId || "") + ":" + Date.now() + ":" + Math.random().toString(36).slice(2, 6)); } catch {}
  }
}
// R4 P1-5 & P1-6: Single origin-wide lock (`axd_store_lock`) so concurrent saves on Chat Y and
// deletes on Chat X ALWAYS serialize on the shared index/tombstone store!
let _originLockQueue = Promise.resolve();
function withOriginLock(fn){
  if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function") {
    return navigator.locks.request("axd_store_lock", async () => await fn());
  }
  const next = _originLockQueue.then(() => fn(), () => fn());
  _originLockQueue = next.catch(() => {});
  return next;
}
function withChatLock(_chatId, fn){
  return withOriginLock(fn);
}
// R4 P1-5 & P1-6 + R5 P1-5/P1-6: Atomic IndexedDB `readwrite` transaction spanning BOTH `chats` and `meta`.
function openIdb(){
  if (!IDB_FACTORY) return Promise.reject(new Error("IDBUnavailable"));
  if (_idbPromise) return _idbPromise;
  _idbPromise = new Promise((resolve, reject) => {
    try {
      const req = IDB_FACTORY.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("chats")) db.createObjectStore("chats", { keyPath: "id" });
        if (!db.objectStoreNames.contains("meta")) db.createObjectStore("meta", { keyPath: "key" });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => { _idbPromise = null; reject(req.error || new Error("IDBOpenError")); };
    } catch (e) {
      _idbPromise = null;
      reject(e);
    }
  });
  return _idbPromise;
}
function runIdbTx(mode, fn){
  return openIdb().then(db => new Promise((resolve, reject) => {
    let settled = false;
    let outVal = undefined;
    try {
      const tx = db.transaction(["chats", "meta"], mode);
      const chatsStore = tx.objectStore("chats");
      const metaStore = tx.objectStore("meta");
      tx.oncomplete = () => { if (!settled) { settled = true; resolve(outVal); } };
      tx.onerror = () => { if (!settled) { settled = true; reject(tx.error || new Error("IDBTxError")); } };
      tx.onabort = () => { if (!settled) { settled = true; reject(tx.error || new Error("IDBTxAbort")); } };
      fn(tx, chatsStore, metaStore, v => { outVal = v; });
    } catch (e) {
      if (!settled) { settled = true; reject(e); }
    }
  }));
}
)HTML";

    static constexpr std::string_view kPart2b1 = R"HTML(function readLocalReconcileSnapshot(){
  const journal = readFallbackJournal();
  const lsIdx = readChatIndex();
  const mirrorDel = readTombstoneMirror();
  const perChatDel = readPerChatDeletedMap();
  const fbSnap = new Map();
  const rawSnap = new Map();
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k) continue;
      if (isFallbackChatKey(k)) {
        const cid = parseFallbackChatId(k);
        const r = localStorage.getItem(k);
        if (cid && r !== null) fbSnap.set(k, { chatId: cid, raw: r });
      } else if (isChatRecordKey(k)) {
        const cid = k.slice(CHAT_PREFIX.length);
        const r = localStorage.getItem(k);
        if (cid && r !== null) rawSnap.set(cid, r);
      }
    }
  } catch {}
  const legacyRawSnap = (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1") ? localStorage.getItem("axd_chats") : null;
  return {
    journal, lsIdx, mirrorDel, perChatDel, fbSnap, rawSnap,
    dirtySnap: Object.assign({}, journal.dirty),
    delTokSnap: Object.assign({}, journal.deleted),
    legacyRawSnap
  };
}
function ensureStoreReady(){
  if (!IDB_FACTORY) return Promise.resolve();
  if (idbActive && !hasPendingLocalReconcile()) return Promise.resolve();
  if (_storeInitPromise) return _storeInitPromise;
  // R7 P1-1/P1-2 + R8 P1-3: Zero-write readonly pre-check on already-migrated tabs + immutable `axd_fb_*`
  // & independent `axd_del_*` tombstone keys + cleanup INSIDE the same origin lock!
  const runPass = (passNum) => withOriginLock(async () => {
    const preSnap = readLocalReconcileSnapshot();
    const hasLocalPayloads = preSnap.fbSnap.size > 0 || preSnap.rawSnap.size > 0 ||
        Object.keys(preSnap.dirtySnap).length > 0 || Object.keys(preSnap.delTokSnap).length > 0 ||
        preSnap.legacyRawSnap !== null;
    if (!hasLocalPayloads) {
      const ro = await runIdbTx("readonly", (_tx, _chatsStore, metaStore, setRes) => {
        const migReq = metaStore.get("migrated_v2");
        migReq.onsuccess = () => {
          const alreadyMigrated = Boolean(migReq.result && migReq.result.value === true);
          const idxReq = metaStore.get("index");
          idxReq.onsuccess = () => {
            const idbIdx = normalizeIndexObject(idxReq.result);
            let anyNewDel = false;
            for (const src of [preSnap.lsIdx.deleted, preSnap.mirrorDel, preSnap.perChatDel]) {
              for (const [did, ts] of Object.entries(src)) {
                if (ts && !idbIdx.deleted[did]) anyNewDel = true;
              }
            }
            setRes({ alreadyMigrated, anyNewDel, idbDeleted: idbIdx.deleted });
          };
        };
      });
      if (ro && ro.alreadyMigrated && !ro.anyNewDel) {
        idbActive = true;
        legacyMigrationBlocked = false;
        _deferredHydrationSigByChat.clear();
        _needsIdbBaseChatIds.clear();
        clearAllPersistedDeferredChats();
        for (const did of Object.keys(ro.idbDeleted || {})) _syncedIdbDeletedIds.add(did);
        return false;
      }
    }

    const res = await runIdbTx("readwrite", (_tx, chatsStore, metaStore, setRes) => {
      const migReq = metaStore.get("migrated_v2");
      migReq.onsuccess = () => {
        const alreadyMigrated = Boolean(migReq.result && migReq.result.value === true);
        const txSnap = readLocalReconcileSnapshot();
        const idxReq = metaStore.get("index");
        idxReq.onsuccess = () => {
          const idbIdx = normalizeIndexObject(idxReq.result);
          let anyNewDel = false;
          for (const src of [txSnap.lsIdx.deleted, txSnap.journal.deleted, txSnap.mirrorDel, txSnap.perChatDel]) {
            for (const [did, ts] of Object.entries(src)) {
              if (ts && !idbIdx.deleted[did]) anyNewDel = true;
            }
          }
          if (alreadyMigrated && txSnap.fbSnap.size === 0 && txSnap.rawSnap.size === 0 &&
              Object.keys(txSnap.dirtySnap).length === 0 && Object.keys(txSnap.delTokSnap).length === 0 &&
              !anyNewDel && txSnap.legacyRawSnap === null) {
            setRes({ migrated: false, idbDeleted: idbIdx.deleted, snap: txSnap });
            return;
          }
          const allReq = chatsStore.getAll();
          allReq.onsuccess = () => {
            const idbById = new Map();
            for (const raw of (allReq.result || [])) {
              const n = normalizeChatObject(raw, raw && raw.id);
              if (n) idbById.set(n.id, n);
            }
            for (const src of [txSnap.lsIdx.deleted, txSnap.journal.deleted, txSnap.mirrorDel, txSnap.perChatDel]) {
              for (const [did, ts] of Object.entries(src)) {
                if (ts && !idbIdx.deleted[did]) idbIdx.deleted[did] = ts;
              }
            }
            for (const did of Object.keys(idbIdx.deleted)) {
              if (idbById.has(did)) {
                chatsStore.delete(did);
                idbById.delete(did);
              }
            }
            idbIdx.order = idbIdx.order.filter(id => !idbIdx.deleted[id]);

            const grouped = new Map();
            const parsedByFbKey = new Map();
            const parsedByRawCid = new Map();
            for (const [cid, rawStr] of txSnap.rawSnap.entries()) {
              if (idbIdx.deleted[cid]) continue;
              let fc = null;
              try { fc = normalizeChatObject(JSON.parse(rawStr), cid); } catch {}
              if (fc) {
                parsedByRawCid.set(cid, fc);
                if (!grouped.has(cid)) grouped.set(cid, []);
                grouped.get(cid).push(fc);
              }
            }
            for (const [fbKey, { chatId: cid, raw: rawStr }] of txSnap.fbSnap.entries()) {
              if (idbIdx.deleted[cid]) continue;
              let fc = null;
              try { fc = normalizeChatObject(JSON.parse(rawStr), cid); } catch {}
              if (fc) {
                parsedByFbKey.set(fbKey, fc);
                if (!grouped.has(cid)) grouped.set(cid, []);
                grouped.get(cid).push(fc);
              }
            }

            const deferredHydrationIds = new Set();
            const committedById = new Map();
            const committedFullDelById = new Map();
            for (const [cid, recs] of grouped.entries()) {
              // R10 P1-1: Pass existing IDB record `prev` FIRST as base into `mergeStoredVersions()`
              // so incremental delta replies whose parent is already in IDB are NEVER orphaned!
              const prev = idbById.get(cid) || null;
              const fc = mergeStoredVersions(recs, cid, prev);
              if (!fc) continue;
              // R10 P1-3 + R11 P1-1: Defer committing & cleaning whenever ANY message has partial or full
              // hydration failure (`_hydrationFailed` OR `_missingImages > 0`)!
              if (fc._hydrationFailed || fc.messages.some(m => msgImagesMissing(m))) {
                deferredHydrationIds.add(cid);
                continue;
              }
              const outRec = {
                id: cid,
                title: fc.title || (prev ? prev.title : "") || "",
                messages: fc.messages,
                rev: prev ? (Math.max(prev.rev || 0, fc.rev || 0) + 1) : fc.rev,
                updatedAt: prev ? Math.max(prev.updatedAt || 0, fc.updatedAt || 0, Date.now()) : fc.updatedAt
              };
              // R15 P1-4: Retain full `deletedMsgIds` in IndexedDB (never truncating to 512!) so stale
              // offline tabs holding 300+ older turns can NEVER resurrect deleted messages after recovery!
              committedFullDelById.set(cid, new Set(fc.deletedMsgIds || []));
              if (fc.deletedMsgIds.length) {
                outRec.deletedMsgIds = fc.deletedMsgIds.length > 50000
                    ? fc.deletedMsgIds.slice(-50000)
                    : fc.deletedMsgIds.slice();
              }
              chatsStore.put(outRec);
              const normOut = normalizeChatObject(outRec, cid);
              idbById.set(cid, normOut);
              committedById.set(cid, normOut);
              if (!idbIdx.order.includes(cid)) {
                if (alreadyMigrated) idbIdx.order.unshift(cid);
                else idbIdx.order.push(cid);
              }
            }

            if (txSnap.legacyRawSnap !== null) {
              for (const lc of readLegacyChatsArray()) {
                if (idbIdx.deleted[lc.id] || idbById.has(lc.id) || grouped.has(lc.id)) continue;
                chatsStore.put({ id: lc.id, title: lc.title, messages: lc.messages, rev: lc.rev, updatedAt: lc.updatedAt });
                idbById.set(lc.id, lc);
                committedById.set(lc.id, lc);
                if (!idbIdx.order.includes(lc.id)) idbIdx.order.push(lc.id);
              }
            }

            metaStore.put({ key: "index", order: idbIdx.order, deleted: idbIdx.deleted });
            metaStore.put({ key: "migrated_v2", value: true });
            setRes({
              migrated: true, idbDeleted: idbIdx.deleted, snap: txSnap,
              deferredHydrationIds, committedById, committedFullDelById, parsedByFbKey, parsedByRawCid
            });
          };
        };
      };
    });
)HTML";

    static constexpr std::string_view kPart2b1b = R"HTML(    idbActive = true;
    legacyMigrationBlocked = false;
    let needsAnotherPass = false;
    if (res) {
      const txSnap = res.snap;
      const deferredHydr = res.deferredHydrationIds || new Set();
      const committedById = res.committedById || new Map();
      const committedFullDelById = res.committedFullDelById || new Map();
      const parsedByFbKey = res.parsedByFbKey || new Map();
      const parsedByRawCid = res.parsedByRawCid || new Map();
      const allMsgsCommitted = (cid, parsedRec) => {
        if (res.idbDeleted && res.idbDeleted[cid]) return true;
        if (deferredHydr.has(cid)) return false;
        if (!parsedRec || !Array.isArray(parsedRec.messages)) return true;
        const comm = committedById.get(cid);
        if (!comm || comm._hydrationFailed || comm.messages.some(m => msgImagesMissing(m))) return false;
        const commById = new Map(comm.messages.filter(m => m && m.id).map(m => [m.id, m]));
        const commDel = committedFullDelById.get(cid) || new Set(comm.deletedMsgIds || []);
        for (const m of parsedRec.messages) {
          if (!m || !m.id) continue;
          if (commDel.has(m.id)) continue;
          if (m.role === "assistant" && m.parentUserMsgId && commDel.has(m.parentUserMsgId)) continue;
          const cm = commById.get(m.id);
          if (!cm || msgImagesMissing(cm)) return false;
          const expectedImgs = (Array.isArray(m.images) ? m.images.length : 0) + (m._missingImages || 0);
          const actualImgs = Array.isArray(cm.images) ? cm.images.length : 0;
          if (actualImgs < expectedImgs) return false;
        }
        return true;
      };
      for (const did of Object.keys(res.idbDeleted || {})) {
        _syncedIdbDeletedIds.add(did);
        _deferredHydrationSigByChat.delete(did);
        _needsIdbBaseChatIds.delete(did);
        clearPersistedDeferredChat(did);
      }
      for (const cid of committedById.keys()) {
        _deferredHydrationSigByChat.delete(cid);
        _needsIdbBaseChatIds.delete(cid);
        clearPersistedDeferredChat(cid);
      }
      for (const cid of deferredHydr) {
        _deferredHydrationSigByChat.set(cid, computeLocalChatRawSig(cid));
        _needsIdbBaseChatIds.add(cid);
        markPersistedDeferredChat(cid);
      }
      if (res.idbDeleted) mergeTombstoneMirror(res.idbDeleted);
      const prunedIds = new Set();
      const candidateImgRefs = new Set();
      try {
        // R7 P1-2 + R10 P1-1/P1-3: Remove ONLY exact committed immutable `axd_fb_*` keys AFTER
        // confirming every non-deleted message from that key is present in (or tombstoned by) IDB
        // and hydration succeeded cleanly!
        const hasNewerFbKey = (cid) => {
          const pref = FB_CHAT_PREFIX + cid + "__";
          for (let i = 0; i < localStorage.length; i++) {
            const k = localStorage.key(i);
            if (k && k.startsWith(pref) && !txSnap.fbSnap.has(k)) return true;
          }
          return false;
        };
        for (const [fbKey, info] of txSnap.fbSnap.entries()) {
          if (deferredHydr.has(info.chatId)) {
            if (localStorage.getItem(fbKey) !== info.raw || hasNewerFbKey(info.chatId)) {
              needsAnotherPass = true;
            }
            continue;
          }
          if (!allMsgsCommitted(info.chatId, parsedByFbKey.get(fbKey))) {
            needsAnotherPass = true;
            continue;
          }
          extractImgRefsFromRaw(info.raw, candidateImgRefs);
          if (localStorage.getItem(fbKey) !== null) {
            localStorage.removeItem(fbKey);
          }
          prunedIds.add(info.chatId);
        }
        for (const [cid, snapRaw] of txSnap.rawSnap.entries()) {
          if (deferredHydr.has(cid)) {
            if (localStorage.getItem(CHAT_PREFIX + cid) !== snapRaw || hasNewerFbKey(cid)) {
              needsAnotherPass = true;
            }
            continue;
          }
          if (!allMsgsCommitted(cid, parsedByRawCid.get(cid))) {
            needsAnotherPass = true;
            continue;
          }
          const curRaw = localStorage.getItem(CHAT_PREFIX + cid);
          const curJNow = readFallbackJournal();
          const jTokMatch = !txSnap.dirtySnap[cid] || !curJNow.dirty[cid] || curJNow.dirty[cid] === txSnap.dirtySnap[cid];
          if ((curRaw === snapRaw && jTokMatch) || (res.idbDeleted && res.idbDeleted[cid])) {
            extractImgRefsFromRaw(snapRaw, candidateImgRefs);
            if (curRaw !== null) localStorage.removeItem(CHAT_PREFIX + cid);
            prunedIds.add(cid);
          } else if (curRaw !== null) {
            needsAnotherPass = true;
          }
        }
        for (const did of Object.keys(res.idbDeleted || {})) {
          removeLocalChatPayloads(did);
          if (localStorage.getItem(FB_DEL_PREFIX + did) !== null) {
            localStorage.removeItem(FB_DEL_PREFIX + did);
          }
          prunedIds.add(did);
        }
        gcLocalImageBlobs(candidateImgRefs);
        if (localStorage.getItem(FALLBACK_JOURNAL_KEY) !== null) {
          const curJ = readFallbackJournal();
          for (const [cid, tok] of Object.entries(txSnap.dirtySnap || {})) {
            const hasRemaining = localStorage.getItem(CHAT_PREFIX + cid) !== null || hasFallbackKeysForChat(cid);
            if (curJ.dirty[cid] === tok && !hasRemaining) {
              delete curJ.dirty[cid];
            } else if (curJ.dirty[cid] && (!deferredHydr.has(cid) || curJ.dirty[cid] !== tok)) {
              needsAnotherPass = true;
            }
          }
          for (const [cid, tok] of Object.entries(txSnap.delTokSnap || {})) {
            if (curJ.deleted[cid] === tok) delete curJ.deleted[cid];
            else if (curJ.deleted[cid]) needsAnotherPass = true;
          }
          const remDirtyKeys = Object.keys(curJ.dirty);
          const remDelKeys = Object.keys(curJ.deleted);
          if (remDirtyKeys.length > 0 || remDelKeys.length > 0) {
            localStorage.setItem(FALLBACK_JOURNAL_KEY, JSON.stringify(curJ));
            if (remDelKeys.length > 0 || remDirtyKeys.some(cid => !deferredHydr.has(cid))) {
              needsAnotherPass = true;
            }
          } else {
            localStorage.removeItem(FALLBACK_JOURNAL_KEY);
          }
        }
        if (res.migrated) {
          const prevLsIdxRaw = localStorage.getItem(CHAT_INDEX_KEY);
          const lsIdx = readChatIndex();
          lsIdx.order = lsIdx.order.filter(id => !prunedIds.has(id) && !(res.idbDeleted || {})[id]);
          for (const [did, ts] of Object.entries(res.idbDeleted || {})) lsIdx.deleted[did] = ts;
          // R8 P1-3: Merge live per-chat `axd_del_*` keys before writing index so concurrent deletes survive!
          for (const [did, ts] of Object.entries(readPerChatDeletedMap())) {
            if (!lsIdx.deleted[did]) lsIdx.deleted[did] = ts;
          }
          const nextLsIdxRaw = JSON.stringify({ order: lsIdx.order, deleted: lsIdx.deleted });
          if (nextLsIdxRaw !== prevLsIdxRaw) {
            localStorage.setItem(CHAT_INDEX_KEY, nextLsIdxRaw);
          }
          if (txSnap.legacyRawSnap !== null && localStorage.getItem("axd_chats") === txSnap.legacyRawSnap) {
            if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1") localStorage.setItem(CHAT_MIGRATED_KEY, "1");
            localStorage.removeItem("axd_chats");
          } else if (txSnap.legacyRawSnap === null) {
            if (localStorage.getItem(CHAT_MIGRATED_KEY) !== "1") localStorage.setItem(CHAT_MIGRATED_KEY, "1");
          }
        }
      } catch {}
      if (!needsAnotherPass && hasPendingLocalReconcile()) needsAnotherPass = true;
    }
    return needsAnotherPass;
  }).then(needsAnotherPass => {
    if (needsAnotherPass && passNum < 10) {
      return runPass(passNum + 1);
    }
    _storeInitPromise = null;
  });
  _storeInitPromise = runPass(0).catch(err => {
    idbActive = false;
    _idbPromise = null;
    _storeInitPromise = null;
    if (isQuotaError(err)) {
      legacyMigrationBlocked = true;
      showStorageFullBanner();
      return;
    }
    migrateLegacyChats();
  });
  return _storeInitPromise;
}
function overlayPendingLocalChats(idbIdx, idbList){
  // R11 P1-3 + R12 P1-1/P1-3: Keep deferred / un-migrated localStorage fallback chats visible & readable,
  // ALWAYS using the existing IndexedDB record as the FIRST merge base BEFORE folding local primary +
  // incremental delta records so incremental answers whose parent lives only in IDB NEVER orphan!
  const lsIdx = readChatIndex();
  const mirrorDel = IDB_FACTORY ? readTombstoneMirror() : {};
  const perDel = readPerChatDeletedMap();
  const isDel = (id) => Boolean(idbIdx.deleted[id] || lsIdx.deleted[id] || mirrorDel[id] || perDel[id] || _locallyDeletedChatIds.has(id));
  const localIds = new Set();
  for (const id of lsIdx.order) if (id && !isDel(id)) localIds.add(id);
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (!k) continue;
      let cid = "";
      if (isChatRecordKey(k)) cid = k.slice(CHAT_PREFIX.length);
      else if (isFallbackChatKey(k)) cid = parseFallbackChatId(k);
      if (cid && !isDel(cid)) localIds.add(cid);
    }
  } catch {}
  if (!localIds.size) return { idx: idbIdx, list: idbList };
  const outIdx = { order: idbIdx.order.slice(), deleted: Object.assign({}, idbIdx.deleted) };
  const byId = new Map(idbList.map(c => [c.id, c]));
  const outList = idbList.slice();
  for (const cid of localIds) {
    const idbBase = byId.get(cid) || null;
    const readRes = readChatItemWithKeys(cid, idbBase);
    if (!readRes.keys.length || !readRes.chat) continue;
    const merged = readRes.chat;
    if (byId.has(cid)) {
      byId.set(cid, merged);
      const pos = outList.findIndex(x => x.id === cid);
      if (pos >= 0) outList[pos] = merged;
    } else {
      byId.set(cid, merged);
      outList.push(merged);
      if (!outIdx.order.includes(cid)) outIdx.order.unshift(cid);
    }
  }
  return { idx: outIdx, list: outList };
}
function readAllFromIdb(){
  return runIdbTx("readonly", (_tx, chatsStore, metaStore, setRes) => {
    const idxReq = metaStore.get("index");
    idxReq.onsuccess = () => {
      const allReq = chatsStore.getAll();
      allReq.onsuccess = () => {
        const idx = normalizeIndexObject(idxReq.result);
        for (const did of Object.keys(idx.deleted)) _syncedIdbDeletedIds.add(did);
        const byId = new Map();
        for (const raw of (allReq.result || [])) {
          const n = normalizeChatObject(raw, raw && raw.id);
          if (n && !idx.deleted[n.id]) byId.set(n.id, n);
        }
        const list = [];
        const seen = new Set();
        for (const id of idx.order) {
          if (idx.deleted[id] || seen.has(id)) continue;
          const c = byId.get(id);
          if (c) { seen.add(id); list.push(c); }
        }
        for (const [id, c] of byId.entries()) {
          if (!seen.has(id)) { seen.add(id); list.push(c); }
        }
        setRes(overlayPendingLocalChats(idx, list));
      };
    };
  });
}
function readChatItemFromStore(id){
  if (!IDB_FACTORY) {
    const idx = readChatIndex();
    const perDel = readPerChatDeletedMap();
    if (idx.deleted[id] || perDel[id] || _locallyDeletedChatIds.has(id)) return Promise.resolve(null);
    return Promise.resolve(readChatItem(id));
  }
  return ensureStoreReady().then(() => {
    const mir = readTombstoneMirror();
    const perDel = readPerChatDeletedMap();
    if (mir[id] || perDel[id] || _locallyDeletedChatIds.has(id)) return null;
    if (!idbActive) {
      const idx = readChatIndex();
      if (idx.deleted[id]) return null;
      return readChatItem(id);
    }
    return runIdbTx("readonly", (_tx, chatsStore, metaStore, setRes) => {
      const idxReq = metaStore.get("index");
      idxReq.onsuccess = () => {
        const idx = normalizeIndexObject(idxReq.result);
        if (idx.deleted[id]) { setRes(null); return; }
        const req = chatsStore.get(id);
        req.onsuccess = () => {
          const idbRec = normalizeChatObject(req.result, id);
          // R12 P1-1: Anchor localStorage merge directly on `idbRec` as first merge base!
          setRes(readChatItem(id, idbRec) || idbRec || null);
        };
      };
    }).catch(() => readChatItem(id));
  });
}
)HTML";

    static constexpr std::string_view kPart2b2 = R"HTML(// P1 #6 + CX R3 P1-5: Parent-linked & tombstone-aware conflict-free message merge:
// 1) Any message whose `id` or `parentUserMsgId` is in `deletedIds` (removed by Edit/Regenerate) is DROPPED.
// 2) Stale assistant replies whose `parentUserMsgId` was deleted/edited away in another tab are DROPPED.
// 3) Concurrent new user prompts append at the end (never wedged before another tab's newer prompt).
// 4) Valid assistant replies insert immediately after their `parentUserMsgId` (`Q0 -> A0b -> Q1 -> A1`).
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
  const deferredAssts = [];
  for (let i = 0; i < localMsgs.length; i++) {
    const lm = localMsgs[i];
    if (!lm || typeof lm !== "object") continue;
    const mid = lm.id;
    if (delSet.has(mid)) continue;
    if (lm.role === "assistant" && lm.parentUserMsgId && delSet.has(lm.parentUserMsgId)) continue;
    if (byId.has(mid)) {
      const exIdx = byId.get(mid);
      const exMsg = merged[exIdx];
      if (hasTouched && touchedIds.has(mid)) {
        merged[exIdx] = pickBetterMessageImages(Object.assign({}, lm), exMsg);
      } else {
        merged[exIdx] = pickBetterMessageImages(exMsg, lm);
      }
      continue;
    }
    if (hasTouched && !touchedIds.has(mid)) continue;
    if (lm.role === "assistant" && typeof lm.parentUserMsgId === "string" && lm.parentUserMsgId) {
      if (!byId.has(lm.parentUserMsgId)) {
        deferredAssts.push(lm);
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
  for (const da of deferredAssts) {
    if (delSet.has(da.id) || delSet.has(da.parentUserMsgId) || byId.has(da.id)) continue;
    if (!byId.has(da.parentUserMsgId)) continue;
    let insertAt = byId.get(da.parentUserMsgId) + 1;
    while (insertAt < merged.length && merged[insertAt].role === "assistant" &&
           merged[insertAt].parentUserMsgId === da.parentUserMsgId) {
      insertAt++;
    }
    merged.splice(insertAt, 0, Object.assign({}, da));
    byId = rebuildIndex();
  }
  return dedupeConcurrentReplacements(merged, delSet);
}
// R8 P1-5 + R9 P1-1/P1-6: Deterministically keep strictly ONE replacement per
// `(parentUserMsgId, regenRootId || replacesMsgId)` group across concurrent AND multi-step chained regens,
// NEVER touching unrelated assistant replies on different parent questions!
function dedupeConcurrentReplacements(msgs, delSet){
  const winners = new Map();
  for (const m of msgs) {
    if (!m || m.role !== "assistant") continue;
    const rootKey = (typeof m.regenRootId === "string" && m.regenRootId)
        ? m.regenRootId
        : ((typeof m.replacesMsgId === "string" && m.replacesMsgId) ? m.replacesMsgId : "");
    if (!rootKey) continue;
    const key = (typeof m.parentUserMsgId === "string" ? m.parentUserMsgId : "") + "::" + rootKey;
    const cur = winners.get(key);
    if (!cur) {
      winners.set(key, m);
    } else {
      const mTs = typeof m.createdAt === "number" ? m.createdAt : 0;
      const cTs = typeof cur.createdAt === "number" ? cur.createdAt : 0;
      const mWins = (mTs > cTs) || (mTs === cTs && String(m.id || "") > String(cur.id || ""));
      if (mWins) {
        if (cur.id) delSet.add(cur.id);
        winners.set(key, m);
      } else {
        if (m.id) delSet.add(m.id);
      }
    }
  }
  if (!winners.size) return msgs;
  return msgs.filter(m => !m || !m.id || !delSet.has(m.id));
}
)HTML";

    static constexpr std::string_view kPart2b2a = R"HTML(// Pure transactional mutation planner shared identically by IndexedDB `readwrite` tx and `localStorage` fallback!
// Implements R4 P1-2 (explicit-ID-only regenerate tombstones), P1-3 (dynamic `findIndex(editTargetMsgId)`),
// P1-4 (`unsavedMsgIds` preservation across quota failure), CX R4 P0-1 (`parentUserMsgId` ordered insert),
// and R8 P1-1/P1-3/P1-5 (parent inclusion across IDB outage, silent-drop guard, per-chat tombstones, single-winner regen).
function computeChatMutation(existing, idx, chat, opts){
  ensureChatTracking(chat);
  ensureMsgIds(chat);
  const moveToFront = Boolean(opts.moveToFront);
  const mirrorDel = IDB_FACTORY ? readTombstoneMirror() : {};
  const jDel = IDB_FACTORY ? readFallbackJournal().deleted : {};
  const perChatDel = readPerChatDeletedMap();
  // R5 P1-4 + R8 P1-3: Deletion tombstones ALWAYS take precedence over `allowCreate`!
  if (idx.deleted[chat.id] || mirrorDel[chat.id] || jDel[chat.id] || perChatDel[chat.id] || _locallyDeletedChatIds.has(chat.id)) {
    return { abort: "deleted" };
  }
  const seenLocalIds = new Set(chat.messages.map(m => m && m.id).filter(Boolean));
  const baseRev = (typeof opts.baseRev === "number")
      ? opts.baseRev
      : ((typeof chat.baseRev === "number") ? chat.baseRev : (chat.rev || 0));
  const delSet = new Set();
  if (existing && Array.isArray(existing.deletedMsgIds)) {
    for (const did of existing.deletedMsgIds) delSet.add(did);
  }
  for (const did of chat.deletedMsgIds) delSet.add(did);
  for (const did of chat.unsavedDeletedMsgIds) delSet.add(did);
  const explicitRemovedIds = [];
  if (Array.isArray(opts.removedMsgIds)) {
    for (const did of opts.removedMsgIds) {
      if (typeof did === "string" && did) { delSet.add(did); explicitRemovedIds.push(did); }
    }
  }
  if (typeof opts.replaceAsstMsgId === "string" && opts.replaceAsstMsgId) {
    delSet.add(opts.replaceAsstMsgId);
    explicitRemovedIds.push(opts.replaceAsstMsgId);
  }
  const effTouched = new Set();
  const mustSurviveIds = [];
  if (opts.touchedMsgIds instanceof Set) {
    for (const tid of opts.touchedMsgIds) {
      effTouched.add(tid);
      if (tid && !delSet.has(tid)) mustSurviveIds.push(tid);
    }
  }
  for (const uid of chat.unsavedMsgIds) effTouched.add(uid);
  if (opts.newUserMsg && opts.newUserMsg.id) {
    effTouched.add(opts.newUserMsg.id);
    seenLocalIds.add(opts.newUserMsg.id);
    if (!delSet.has(opts.newUserMsg.id) && !mustSurviveIds.includes(opts.newUserMsg.id)) {
      mustSurviveIds.push(opts.newUserMsg.id);
    }
  }
  if (opts.newAssistantMsg && opts.newAssistantMsg.id) {
    effTouched.add(opts.newAssistantMsg.id);
    if (!delSet.has(opts.newAssistantMsg.id) && !mustSurviveIds.includes(opts.newAssistantMsg.id)) {
      mustSurviveIds.push(opts.newAssistantMsg.id);
    }
  }
  // R8 P1-1 + R9 P1-1/P1-6: Scope `replacesMsgId` / `regenRootId` STRICTLY to the single newly generated
  // regen assistant message (NEVER stamping unrelated unsaved assistant replies in `effTouched`!),
  // and include non-tombstoned parent user questions on normal assistant saves across IDB outage!
  let regenTargetNewId = null;
  if (typeof opts.replaceAsstMsgId === "string" && opts.replaceAsstMsgId) {
    if (opts.newAssistantMsg && opts.newAssistantMsg.id) {
      regenTargetNewId = opts.newAssistantMsg.id;
    } else if (opts.touchedMsgIds instanceof Set && opts.touchedMsgIds.size === 1) {
      regenTargetNewId = Array.from(opts.touchedMsgIds)[0];
    }
  }
  let resolvedRegenRootId = (typeof opts.regenRootId === "string" && opts.regenRootId) ? opts.regenRootId : null;
  if (!resolvedRegenRootId && typeof opts.replaceAsstMsgId === "string" && opts.replaceAsstMsgId) {
    const origRec = (existing && existing.messages.find(m => m && m.id === opts.replaceAsstMsgId)) ||
                    chat.messages.find(m => m && m.id === opts.replaceAsstMsgId);
    resolvedRegenRootId = (origRec && typeof origRec.regenRootId === "string" && origRec.regenRootId)
        ? origRec.regenRootId
        : ((origRec && typeof origRec.replacesMsgId === "string" && origRec.replacesMsgId)
            ? origRec.replacesMsgId
            : opts.replaceAsstMsgId);
  }
  for (const tid of Array.from(effTouched)) {
    const lm = chat.messages.find(m => m && m.id === tid);
    if (!lm || lm.role !== "assistant") continue;
    if (regenTargetNewId && tid === regenTargetNewId) {
      if (!lm.replacesMsgId) lm.replacesMsgId = opts.replaceAsstMsgId;
      if (!lm.regenRootId && resolvedRegenRootId) lm.regenRootId = resolvedRegenRootId;
      if (!lm.createdAt) lm.createdAt = Date.now();
    }
    const pId = lm.parentUserMsgId || opts.parentUserMsgId || null;
    if (pId && delSet.has(pId)) {
      if (opts.newAssistantMsg && opts.newAssistantMsg.id === tid) {
        return { abort: "parent_deleted" };
      }
      continue;
    }
    if (!opts.replaceAsstMsgId && pId && !delSet.has(pId) && chat.messages.some(m => m && m.id === pId)) {
      effTouched.add(pId);
    }
  }

  let candidateMsgs;
  let candidateTitle = chat.title || (existing ? existing.title : "") || "";

  if (typeof opts.editTargetMsgId === "string" && opts.editTargetMsgId) {
    // R4 P1-3 + R9 P1-2: Re-resolve edit target strictly by `msgId` against latest store state inside lock,
    // AND abort if any message that appeared BEFORE the edited message in user's UI would be sliced off!
    const baseMsgs = existing
        ? (chat.unsavedMsgIds.size > 0
            ? mergeConcurrentMessages(existing.messages, chat.messages, chat.unsavedMsgIds, delSet)
            : existing.messages.map(m => Object.assign({}, m)))
        : chat.messages.map(m => Object.assign({}, m));
    const editIdx = baseMsgs.findIndex(m => m && m.id === opts.editTargetMsgId);
    if (editIdx === -1) {
      return { abort: "edit_missing" };
    }
    if (Array.isArray(opts.editExpectedBeforeIds) && opts.editExpectedBeforeIds.length > 0) {
      const beforeSet = new Set(opts.editExpectedBeforeIds);
      for (let k = editIdx; k < baseMsgs.length; k++) {
        if (baseMsgs[k] && baseMsgs[k].id && beforeSet.has(baseMsgs[k].id)) {
          return { abort: "edit_order_conflict" };
        }
      }
    }
    const latestTarget = baseMsgs[editIdx];
    let editedMsg = opts.newUserMsg ? Object.assign({}, opts.newUserMsg) : null;
    // R13 P1-5 + R14 P1-3 + R15 P1-3: Atomic slot-wise image reconciliation for edits!
    const editImgAbort = reconcileEditMessageImages(editedMsg, latestTarget, opts);
    if (editImgAbort) {
      return { abort: editImgAbort };
    }
    for (let k = editIdx; k < baseMsgs.length; k++) {
      if (baseMsgs[k] && baseMsgs[k].id) {
        delSet.add(baseMsgs[k].id);
        explicitRemovedIds.push(baseMsgs[k].id);
      }
    }
    candidateMsgs = baseMsgs.slice(0, editIdx);
    if (editedMsg) candidateMsgs.push(editedMsg);
  } else if (typeof opts.replaceAsstMsgId === "string" && opts.replaceAsstMsgId) {
    // R4 P1-2 + CX R4 P0-1: Replace ONLY explicit `replaceAsstMsgId`, NEVER bulk-tombstoning concurrent
    // messages from other tabs (`Q1` survives as `[Q0, A0b, Q1]`), and verify BOTH `parentUserMsgId`
    // and `replaceAsstMsgId` are still alive (avoiding duplicate answers on concurrent double-regenerate)!
    const remoteBase = existing ? existing.messages : chat.messages;
    const parentId = opts.parentUserMsgId || null;
    if (parentId) {
      const parentAlive = !delSet.has(parentId) &&
          (remoteBase.some(m => m && m.id === parentId) || chat.unsavedMsgIds.has(parentId));
      if (!parentAlive) return { abort: "parent_missing" };
    }
    if (existing && !remoteBase.some(m => m && m.id === opts.replaceAsstMsgId) &&
        !chat.unsavedMsgIds.has(opts.replaceAsstMsgId)) {
      return { abort: "regen_conflict" };
    }
    candidateMsgs = mergeConcurrentMessages(remoteBase, chat.messages, effTouched, delSet);
  } else {
    const localWithNew = chat.messages.map(m => Object.assign({}, m));
    if (opts.newUserMsg && opts.newUserMsg.id && !localWithNew.some(m => m && m.id === opts.newUserMsg.id)) {
      localWithNew.push(Object.assign({}, opts.newUserMsg));
    }
    if (opts.newAssistantMsg && opts.newAssistantMsg.id && !localWithNew.some(m => m && m.id === opts.newAssistantMsg.id)) {
      localWithNew.push(Object.assign({}, opts.newAssistantMsg));
    }
    const existingById = existing
        ? new Map(existing.messages.filter(m => m && m.id).map(m => [m.id, m]))
        : null;
    const existingHasExtra = Boolean(existing && existing.messages.some(m =>
        m && m.id && !delSet.has(m.id) && !seenLocalIds.has(m.id)));
    // R12 P1-2: Even on equal `rev`, check if stored `existing` has restored/more-complete images than
    // stale in-memory `localWithNew` so follow-up sends NEVER overwrite recovered images!
    const existingHasBetterImages = Boolean(existingById && localWithNew.some(lm => {
      if (!lm || !lm.id || delSet.has(lm.id)) return false;
      const em = existingById.get(lm.id);
      if (!em) return false;
      if (msgImagesMissing(lm) && !msgImagesMissing(em)) return true;
      const lLen = Array.isArray(lm.images) ? lm.images.length : 0;
      const eLen = Array.isArray(em.images) ? em.images.length : 0;
      return eLen > lLen;
    }));
    if (existing && ((existing.rev || 0) > baseRev || existingHasExtra || existingHasBetterImages ||
                     chat.unsavedMsgIds.size > 0 || chat.unsavedDeletedMsgIds.size > 0)) {
      candidateMsgs = mergeConcurrentMessages(existing.messages, localWithNew, effTouched, delSet);
    } else {
      const upgraded = localWithNew
          .filter(m => m && !delSet.has(m.id) &&
              !(m.role === "assistant" && m.parentUserMsgId && delSet.has(m.parentUserMsgId)))
          .map(m => (existingById && m && m.id && existingById.has(m.id))
              ? pickBetterMessageImages(m, existingById.get(m.id))
              : m);
      candidateMsgs = dedupeConcurrentReplacements(upgraded, delSet);
    }
  }

  // R8 P1-1: Never allow a non-deleted target message to be silently dropped on save!
  const missingTargetIds = [];
  for (const mid of mustSurviveIds) {
    if (delSet.has(mid)) continue;
    const lm = chat.messages.find(m => m && m.id === mid) ||
        (opts.newAssistantMsg && opts.newAssistantMsg.id === mid ? opts.newAssistantMsg : null) ||
        (opts.newUserMsg && opts.newUserMsg.id === mid ? opts.newUserMsg : null);
    if (!lm) continue;
    if (lm.role === "assistant" && lm.parentUserMsgId && delSet.has(lm.parentUserMsgId)) continue;
    if (!candidateMsgs.some(m => m && m.id === mid)) {
      missingTargetIds.push(mid);
    }
  }
  if (missingTargetIds.length > 0) {
    return { abort: "merge_dropped", missingIds: missingTargetIds };
  }

  const fullDeletedSet = new Set(delSet);
  let candidateDeletedList = Array.from(delSet);
  // R15 P1-4: Never destructively truncate `deletedMsgIds` to 512 in fallback OR IndexedDB (even when
  // `IDB_FACTORY` is null!), keeping full deletion tombstones up to a generous 50,000 safety ceiling!
  if (candidateDeletedList.length > 50000) {
    candidateDeletedList = candidateDeletedList.slice(candidateDeletedList.length - 50000);
  }
  const candidateRev = Math.max(chat.rev || 0, existing ? (existing.rev || 0) : 0) + 1;
  const candidateUpdatedAt = Date.now();
  const toStore = { id: chat.id, title: candidateTitle, messages: candidateMsgs, rev: candidateRev, updatedAt: candidateUpdatedAt };
  if (candidateDeletedList.length > 0) toStore.deletedMsgIds = candidateDeletedList;

  const nextIdx = { order: idx.order.slice(), deleted: Object.assign({}, idx.deleted) };
  if (moveToFront) {
    nextIdx.order = [chat.id, ...nextIdx.order.filter(x => x !== chat.id)];
  } else if (!nextIdx.order.includes(chat.id)) {
    nextIdx.order.unshift(chat.id);
  }
  return {
    toStore, nextIdx, candidateMsgs, candidateTitle, candidateDeletedList, fullDeletedSet,
    candidateRev, candidateUpdatedAt, effTouched, explicitRemovedIds, seenLocalIds
  };
}
)HTML";

    static constexpr std::string_view kPart2b2b = R"HTML(function commitMutationSuccess(chat, mut){
  ensureChatTracking(chat);
  // R5 P1-2: Preserve any newer in-memory messages added after this mutation began (e.g. first question
  // sent before `newChat()`'s delayed empty-record IDB transaction finished!) instead of overwriting them!
  const delSet = new Set(mut.candidateDeletedList);
  const candIds = new Set(mut.candidateMsgs.map(m => m && m.id).filter(Boolean));
  const postStartExtras = chat.messages.filter(m =>
    m && m.id && !mut.seenLocalIds.has(m.id) && !candIds.has(m.id) && !delSet.has(m.id));
  if (postStartExtras.length > 0) {
    chat.messages = mergeConcurrentMessages(
        mut.candidateMsgs, postStartExtras, new Set(postStartExtras.map(m => m.id)), delSet);
  } else {
    chat.messages = mut.candidateMsgs;
  }
  chat.deletedMsgIds = mut.candidateDeletedList;
  if (mut.candidateTitle) chat.title = mut.candidateTitle;
  chat.rev = mut.candidateRev;
  chat.baseRev = mut.candidateRev;
  chat.updatedAt = mut.candidateUpdatedAt;
  chat.persisted = true;
  for (const tid of mut.effTouched) chat.unsavedMsgIds.delete(tid);
  for (const rid of mut.explicitRemovedIds) chat.unsavedDeletedMsgIds.delete(rid);
  // P2 polish: Clear any previously-unsaved deleted message IDs that were just committed in `candidateDeletedList`!
  for (const did of mut.candidateDeletedList) chat.unsavedDeletedMsgIds.delete(did);
  if (!legacyMigrationBlocked && !chats.some(c => hasUnsavedChanges(c))) {
    storageQuotaExceeded = false;
    const b = $("loadBanner");
    if (b && b.textContent === t("storageFull")) b.classList.remove("show");
  }
  notifyStorageSync(chat.id);
}
function applyQuotaFallback(chat, mut, existing){
  ensureChatTracking(chat);
  if (mut) {
    const delSet = new Set(mut.candidateDeletedList);
    const candIds = new Set(mut.candidateMsgs.map(m => m && m.id).filter(Boolean));
    const postStartExtras = chat.messages.filter(m =>
      m && m.id && !mut.seenLocalIds.has(m.id) && !candIds.has(m.id) && !delSet.has(m.id));
    chat.messages = postStartExtras.length > 0
        ? mergeConcurrentMessages(mut.candidateMsgs, postStartExtras, new Set(postStartExtras.map(m => m.id)), delSet)
        : mut.candidateMsgs;
    chat.deletedMsgIds = mut.candidateDeletedList;
    if (mut.candidateTitle) chat.title = mut.candidateTitle;
    for (const tid of mut.effTouched) chat.unsavedMsgIds.add(tid);
    for (const rid of mut.explicitRemovedIds) chat.unsavedDeletedMsgIds.add(rid);
  }
  if (existing && (existing.rev || 0) > (chat.rev || 0)) {
    chat.rev = existing.rev;
    chat.baseRev = existing.rev;
  }
  showStorageFullBanner();
}
function saveChat(chat, optsOrMove = false){
  if (!chat || !chat.id) return { ok: false, reason: "invalid" };
)HTML";

    static constexpr std::string_view kPart2b3 = R"HTML(  const opts = (typeof optsOrMove === "object" && optsOrMove !== null)
      ? optsOrMove
      : { moveToFront: Boolean(optsOrMove) };
  if (opts.idbDeletedMap && opts.idbDeletedMap[chat.id]) {
    return { ok: false, reason: "deleted" };
  }
  let wroteItemKey = false;
  let itemKey = "";
  let existing = null;
  let mut = null;
  let supersededKeys = [];
  let newlyWrittenImgKeys = [];
  const idbBase = opts.idbBaseRecord || null;
  const allLocalMsgsPreserved = (parsedRec, storedRec, fullDelSet) => {
    if (!parsedRec || !Array.isArray(parsedRec.messages)) return true;
    if (!storedRec || !Array.isArray(storedRec.messages)) return false;
    const byId = new Map(storedRec.messages.filter(m => m && m.id).map(m => [m.id, m]));
    const delSet = fullDelSet instanceof Set ? fullDelSet : new Set(storedRec.deletedMsgIds || []);
    for (const m of parsedRec.messages) {
      if (!m || !m.id) continue;
      if (delSet.has(m.id)) continue;
      if (m.role === "assistant" && m.parentUserMsgId && delSet.has(m.parentUserMsgId)) continue;
      const cm = byId.get(m.id);
      if (!cm) return false;
      const expImgs = (Array.isArray(m.images) ? m.images.length : 0) + (m._missingImages || 0);
      const actImgs = (Array.isArray(cm.images) ? cm.images.length : 0) +
          (Array.isArray(cm._missingImgRefs) ? cm._missingImgRefs.length : (cm._missingImages || 0));
      if (actImgs < expImgs) return false;
    }
    return true;
  };
  try {
    const idx = readChatIndex();
    const readRes = readChatItemWithKeys(chat.id, idbBase);
    existing = readRes.chat;
    supersededKeys = readRes.keys;
    mut = computeChatMutation(existing, idx, chat, opts);
    if (mut.abort) {
      if (mut.abort === "merge_dropped" && Array.isArray(mut.missingIds)) {
        ensureChatTracking(chat);
        for (const mid of mut.missingIds) chat.unsavedMsgIds.add(mid);
        showTransientNotice("Could not save message safely; kept in memory.");
      }
      return { ok: false, reason: mut.abort };
    }
    const exclusiveLock = hasExclusiveWebLock();
    const existingChatImgRefs = new Set();
    for (const sk of supersededKeys) extractImgRefsFromRaw(sk.raw, existingChatImgRefs);
    // R13 P1-2 + R15 P1-1 + R16 P1-1: Never destructively pre-delete previously committed blobs; pair lockless
    // blob reuse with a strict 2-phase Dekker pre-commit + post-commit fence against per-blob `axd_gc_<imgKey>` claims!
    const ext = externalizeChatImages(mut.toStore, newlyWrittenImgKeys, existingChatImgRefs);
    const newlyWrittenSet = new Set(newlyWrittenImgKeys);
    const reusedEntries = [];
    for (const [imgKey, imgData] of ext.usedImgMap.entries()) {
      if (!newlyWrittenSet.has(imgKey)) reusedEntries.push([imgKey, imgData]);
    }
    const assertReusedNotGcClaimed = () => {
      if (isChatTombstonedAnywhere(chat.id)) throw new Error("ReusedBlobGcConflict");
      if (exclusiveLock || reusedEntries.length === 0) return;
      for (const [rk, rdata] of reusedEntries) {
        if (hasGcClaim(rk) || localStorage.getItem(rk) !== rdata) {
          throw new Error("ReusedBlobGcConflict");
        }
      }
    };
    assertReusedNotGcClaimed();
    itemKey = FB_CHAT_PREFIX + chat.id + "__" + mut.candidateRev + "_" + Date.now() + "_" +
              (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 8);
    setBlobWithQuotaReclaim(itemKey, JSON.stringify(ext.record), ext.protectedKeys);
    wroteItemKey = true;
    // Dekker post-commit fence: verify NO reused blob was claimed via `axd_gc_<imgKey>` or deleted!
    assertReusedNotGcClaimed();
    for (const [imgKey, imgData] of ext.usedImgMap.entries()) {
      if (localStorage.getItem(imgKey) === null) {
        setBlobWithQuotaReclaim(imgKey, imgData, ext.protectedKeys);
      }
    }
    try {
      writeChatIndex(mut.nextIdx);
    } catch (idxErr) {
      if (reclaimUnreferencedImageBlobs(ext.protectedKeys) > 0) writeChatIndex(mut.nextIdx);
      else throw idxErr;
    }
    const fbWarn = (IDB_FACTORY && !idbActive && !recordFallbackDirty(chat.id));
    const staleRefs = new Set();
    for (const sk of supersededKeys) {
      if (sk.key !== itemKey) {
        try {
          // R13 P1-6: Pass untruncated `mut.fullDeletedSet` so superseded 257+/300+ turn keys are cleaned!
          if (!allLocalMsgsPreserved(sk.parsed, mut.toStore, mut.fullDeletedSet)) continue;
          if (localStorage.getItem(sk.key) === sk.raw) {
            extractImgRefsFromRaw(sk.raw, staleRefs);
            localStorage.removeItem(sk.key);
          }
        } catch {}
      }
    }
    for (const usedKey of ext.usedImgMap.keys()) staleRefs.delete(usedKey);
    gcLocalImageBlobs(staleRefs);
    commitMutationSuccess(chat, mut);
    if (fbWarn) showStorageFullBanner();
    return { ok: true };
  } catch {
    if (wroteItemKey && itemKey) {
      try { localStorage.removeItem(itemKey); } catch {}
    }
    if (newlyWrittenImgKeys.length > 0) {
      // R12 P1-5 + R16 P1-1: Uncommitted temp blobs (`!wroteItemKey`) are never eligible for cross-tab reuse,
      // so rollback is 100% race-free; if `wroteItemKey` had transiently exposed them in lockless mode,
      // defer reclamation via per-blob `axd_gc_<imgKey>` claims!
      if (!wroteItemKey || hasExclusiveWebLock()) {
        gcLocalImageBlobs(new Set(newlyWrittenImgKeys), { allowRollback: true });
      } else {
        recordPendingImgGc(new Set(newlyWrittenImgKeys));
      }
    }
    // R9 P1-4: Lightweight immutable delta fallback when an existing localStorage base record already
    // holds older heavy inline-image messages (preserving base untouched while persisting new turns!).
    if (mut && existing && supersededKeys.length > 0) {
      let wroteDeltaKey = false;
      let deltaKey = "";
      const deltaImgKeys = [];
      try {
        const existRefs = new Set();
        for (const sk of supersededKeys) extractImgRefsFromRaw(sk.raw, existRefs);
        const existById = new Map();
        for (const em of (existing.messages || [])) {
          if (em && em.id) existById.set(em.id, em);
        }
        const msgEq = (a, b) => {
          if (!a || !b) return false;
          if ((a.role || "") !== (b.role || "") || (a.text || "") !== (b.text || "") ||
              (a.reasoning || "") !== (b.reasoning || "") ||
              (a.parentUserMsgId || "") !== (b.parentUserMsgId || "") ||
              (a.replacesMsgId || "") !== (b.replacesMsgId || "") ||
              (a.regenRootId || "") !== (b.regenRootId || "")) return false;
          if ((a._missingImages || 0) !== (b._missingImages || 0)) return false;
          const ai = Array.isArray(a.images) ? a.images : [];
          const bi = Array.isArray(b.images) ? b.images : [];
          if (ai.length !== bi.length) return false;
          for (let k = 0; k < ai.length; k++) if (ai[k] !== bi[k]) return false;
          if (JSON.stringify(a.tool_calls || []) !== JSON.stringify(b.tool_calls || [])) return false;
          return true;
        };
        const deltaMsgs = mut.toStore.messages.filter(m => !m || !m.id || !msgEq(m, existById.get(m.id)));
        const deltaStore = {
          id: mut.toStore.id,
          title: mut.toStore.title,
          messages: deltaMsgs,
          rev: mut.toStore.rev,
          updatedAt: mut.toStore.updatedAt,
          _isDelta: true
        };
        if (mut.fullDeletedSet && mut.fullDeletedSet.size > 0) {
          deltaStore.deletedMsgIds = Array.from(mut.fullDeletedSet);
        } else if (mut.toStore.deletedMsgIds) {
          deltaStore.deletedMsgIds = mut.toStore.deletedMsgIds;
        }
        const dExt = externalizeChatImages(deltaStore, deltaImgKeys, existRefs);
        const dExclusive = hasExclusiveWebLock();
        const dNewSet = new Set(deltaImgKeys);
        const dReused = [];
        for (const [imgKey, imgData] of dExt.usedImgMap.entries()) {
          if (!dNewSet.has(imgKey)) dReused.push([imgKey, imgData]);
        }
        const assertDeltaReused = () => {
          if (isChatTombstonedAnywhere(chat.id)) throw new Error("ReusedBlobGcConflict");
          if (dExclusive || dReused.length === 0) return;
          for (const [rk, rdata] of dReused) {
            if (hasGcClaim(rk) || localStorage.getItem(rk) !== rdata) throw new Error("ReusedBlobGcConflict");
          }
        };
        assertDeltaReused();
        deltaKey = FB_CHAT_PREFIX + chat.id + "__" + mut.candidateRev + "_" + Date.now() + "_" +
                   (++_fbSeq) + "_" + Math.random().toString(36).slice(2, 8);
        localStorage.setItem(deltaKey, JSON.stringify(dExt.record));
        wroteDeltaKey = true;
        assertDeltaReused();
        for (const [imgKey, imgData] of dExt.usedImgMap.entries()) {
          if (localStorage.getItem(imgKey) === null) localStorage.setItem(imgKey, imgData);
        }
        writeChatIndex(mut.nextIdx);
        const fbWarn = (IDB_FACTORY && !idbActive && !recordFallbackDirty(chat.id));
        commitMutationSuccess(chat, mut);
        if (fbWarn) showStorageFullBanner();
        return { ok: true };
      } catch {
        if (wroteDeltaKey && deltaKey) {
          try { localStorage.removeItem(deltaKey); } catch {}
        }
        if (deltaImgKeys.length > 0) {
          if (!wroteDeltaKey || hasExclusiveWebLock()) {
            gcLocalImageBlobs(new Set(deltaImgKeys), { allowRollback: true });
          } else {
            recordPendingImgGc(new Set(deltaImgKeys));
          }
        }
      }
    }
    applyQuotaFallback(chat, mut, existing);
    return { ok: false, reason: "quota" };
  }
}
)HTML";

    static constexpr std::string_view kPart2b3_lock = R"HTML(function saveChatLocked(chat, optsOrMove = false){
  if (!chat || !chat.id) return Promise.resolve({ ok: false, reason: "invalid" });
  const opts = (typeof optsOrMove === "object" && optsOrMove !== null)
      ? optsOrMove
      : { moveToFront: Boolean(optsOrMove) };
  let reconcileAfterUnlock = false;
  return ensureStoreReady().then(() => withOriginLock(async () => {
    // R11 P1-3 + R12 P1-1/P1-3 + R14 P1-2 + R15 P1-2 + R16 P1-3: Detect unresolved/sticky deferred
    // hydration via in-memory `_needsIdbBaseChatIds`, per-chat `axd_def_<cid>`, AND content inspection,
    // independent of BOTH `idbActive` AND `IDB_FACTORY`!
    const hasLocalChatKeys = localStorage.getItem(CHAT_PREFIX + chat.id) !== null || hasFallbackKeysForChat(chat.id);
    if (!hasLocalChatKeys) {
      _deferredHydrationSigByChat.delete(chat.id);
      _needsIdbBaseChatIds.delete(chat.id);
      clearPersistedDeferredChat(chat.id);
    }
    const isDeferredChat = hasLocalChatKeys && (
        _deferredHydrationSigByChat.has(chat.id) ||
        _needsIdbBaseChatIds.has(chat.id) ||
        hasPersistedDeferredChat(chat.id) ||
        hasUnresolvedLocalHydration(chat.id));
    if (!idbActive || isDeferredChat) {
      let idbBase = null;
      let idbDeletedMap = null;
      if (isDeferredChat) {
        if (!IDB_FACTORY) {
          return { ok: false, reason: "idb_read_error" };
        }
        // R13 P1-4 + R14 P1-2 + R16 P1-3: Retry once on transient IDB read failure regardless of `idbActive`;
        // if read still fails, ABORT cleanly (never proceeding with `idbBase = null`)!
        let idbReadOk = false;
        for (let attempt = 0; attempt < 2 && !idbReadOk; attempt++) {
          try {
            const ro = await runIdbTx("readonly", (_tx, chatsStore, metaStore, setRes) => {
              const idxReq = metaStore.get("index");
              idxReq.onsuccess = () => {
                const idbIdx = normalizeIndexObject(idxReq.result);
                if (idbIdx.deleted[chat.id]) { setRes({ idbBase: null, idbDeletedMap: idbIdx.deleted }); return; }
                const cReq = chatsStore.get(chat.id);
                cReq.onsuccess = () => setRes({ idbBase: normalizeChatObject(cReq.result, chat.id), idbDeletedMap: idbIdx.deleted });
              };
            });
            if (ro) { idbBase = ro.idbBase; idbDeletedMap = ro.idbDeletedMap; }
            idbReadOk = true;
          } catch {}
        }
        if (!idbReadOk) {
          return { ok: false, reason: "idb_read_error" };
        }
      }
      const fbRes = saveChat(chat, Object.assign({}, opts, { idbBaseRecord: idbBase, idbDeletedMap }));
      if (fbRes && fbRes.ok && isDeferredChat) {
        const reloaded = readChatItem(chat.id, idbBase);
        if (reloaded && (reloaded._hydrationFailed || reloaded.messages.some(m => msgImagesMissing(m)))) {
          _deferredHydrationSigByChat.set(chat.id, computeLocalChatRawSig(chat.id));
          _needsIdbBaseChatIds.add(chat.id);
          markPersistedDeferredChat(chat.id);
        } else {
          _deferredHydrationSigByChat.delete(chat.id);
          reconcileAfterUnlock = true;
        }
      }
      return fbRes;
    }
    let seenExisting = null;
    let seenMut = null;
    return runIdbTx("readwrite", (_tx, chatsStore, metaStore, setRes) => {
      const idxReq = metaStore.get("index");
      idxReq.onsuccess = () => {
        const idx = normalizeIndexObject(idxReq.result);
        const cReq = chatsStore.get(chat.id);
        cReq.onsuccess = () => {
          seenExisting = normalizeChatObject(cReq.result, chat.id);
          seenMut = computeChatMutation(seenExisting, idx, chat, opts);
          if (seenMut.abort) {
            setRes({ ok: false, reason: seenMut.abort, missingIds: seenMut.missingIds });
            return;
          }
          chatsStore.put(seenMut.toStore);
          metaStore.put({ key: "index", order: seenMut.nextIdx.order, deleted: seenMut.nextIdx.deleted });
          setRes({ ok: true });
        };
      };
    }).then(res => {
      if (res && res.ok) {
        commitMutationSuccess(chat, seenMut);
        return { ok: true };
      }
      if (res && res.reason === "merge_dropped" && Array.isArray(res.missingIds)) {
        ensureChatTracking(chat);
        for (const mid of res.missingIds) chat.unsavedMsgIds.add(mid);
        showTransientNotice("Could not save message safely; kept in memory.");
      }
      return res || { ok: false, reason: "abort" };
    }).catch(err => {
      if (isQuotaError(err)) {
        applyQuotaFallback(chat, seenMut, seenExisting);
        return { ok: false, reason: "quota" };
      }
      // R5 P1-6: Runtime IDB outage -> drop to localStorage fallback + record dirty journal!
      idbActive = false;
      _idbPromise = null;
      _storeInitPromise = null;
      return saveChat(chat, opts);
    });
  })).then(res => {
    if (reconcileAfterUnlock) return ensureStoreReady().then(() => res);
    return res;
  });
}
function deleteChatFromStorage(chatId){
  // R9 P1-7: Track in-flight deletion in `_pendingDeleteChatIds` (NOT `_locallyDeletedChatIds`!)
  // until durable persistence actually succeeds, so mid-delete syncs NEVER wipe unsaved turns or drafts!
  _pendingDeleteChatIds.add(chatId);
  const delTs = Date.now();
  const runFallbackDelete = () => {
    const durable = persistLocalTombstone(chatId, delTs);
    if (!durable) {
      showStorageFullBanner();
      return false;
    }
    _locallyDeletedChatIds.add(chatId);
    _deferredHydrationSigByChat.delete(chatId);
    _needsIdbBaseChatIds.delete(chatId);
    clearPersistedDeferredChat(chatId);
    if (IDB_FACTORY) {
      const j = readFallbackJournal();
      if (!j.deleted[chatId]) showStorageFullBanner();
    }
    notifyStorageSync(chatId);
    return true;
  };
  return ensureStoreReady().then(() => withOriginLock(() => {
    if (!idbActive) {
      return runFallbackDelete();
    }
    return runIdbTx("readwrite", (_tx, chatsStore, metaStore) => {
      const idxReq = metaStore.get("index");
      idxReq.onsuccess = () => {
        const idx = normalizeIndexObject(idxReq.result);
        for (const lid of _locallyDeletedChatIds) {
          idx.order = idx.order.filter(x => x !== lid);
          if (!idx.deleted[lid]) idx.deleted[lid] = delTs;
          chatsStore.delete(lid);
        }
        idx.order = idx.order.filter(x => x !== chatId);
        idx.deleted[chatId] = delTs;
        metaStore.put({ key: "index", order: idx.order, deleted: idx.deleted });
        chatsStore.delete(chatId);
      };
    }).then(() => {
      _locallyDeletedChatIds.add(chatId);
      _syncedIdbDeletedIds.add(chatId);
      _deferredHydrationSigByChat.delete(chatId);
      _needsIdbBaseChatIds.delete(chatId);
      clearPersistedDeferredChat(chatId);
      // Mirror deletion tombstone & purge any stale localStorage payload (no journal dirty entry needed since IDB succeeded!)
      mergeTombstoneMirror({ [chatId]: delTs });
      try {
        removeLocalChatPayloads(chatId);
        if (localStorage.getItem(FB_DEL_PREFIX + chatId) !== null) {
          localStorage.removeItem(FB_DEL_PREFIX + chatId);
        }
        if (localStorage.getItem(FALLBACK_JOURNAL_KEY) !== null) {
          const curJ = readFallbackJournal();
          if (curJ.dirty[chatId] || curJ.deleted[chatId]) {
            delete curJ.dirty[chatId];
            delete curJ.deleted[chatId];
            if (Object.keys(curJ.dirty).length > 0 || Object.keys(curJ.deleted).length > 0) {
              localStorage.setItem(FALLBACK_JOURNAL_KEY, JSON.stringify(curJ));
            } else {
              localStorage.removeItem(FALLBACK_JOURNAL_KEY);
            }
          }
        }
        const lsIdx = readChatIndex();
        const prevOrderLen = lsIdx.order.length;
        const hadDel = Boolean(lsIdx.deleted[chatId]);
        lsIdx.order = lsIdx.order.filter(x => x !== chatId);
        lsIdx.deleted[chatId] = delTs;
        if (lsIdx.order.length !== prevOrderLen || !hadDel) writeChatIndex(lsIdx);
      } catch {}
      notifyStorageSync(chatId);
      return true;
    }).catch(err => {
      // R6 P1-6 & R7 P1-3 & R9 P1-7: If IDB delete fails, persist durable fallback tombstone;
      // if BOTH IDB and localStorage fail, return `false` without ever marking `_locallyDeletedChatIds`!
      const qErr = isQuotaError(err);
      idbActive = false;
      if (!qErr) _idbPromise = null;
      _storeInitPromise = null;
      const durable = persistLocalTombstone(chatId, delTs);
      if (qErr || !durable) showStorageFullBanner();
      if (!durable) {
        return false;
      }
      _locallyDeletedChatIds.add(chatId);
      _deferredHydrationSigByChat.delete(chatId);
      _needsIdbBaseChatIds.delete(chatId);
      clearPersistedDeferredChat(chatId);
      notifyStorageSync(chatId);
      return true;
    });
  })).finally(() => {
    _pendingDeleteChatIds.delete(chatId);
  });
}
async function deleteChat(chatId){
  const ok = await deleteChatFromStorage(chatId);
  if (!ok) {
    if (!chats.some(x => x.id === chatId)) {
      await syncChatsFromStorage();
    } else {
      renderSidebar();
      renderChat();
    }
    return false;
  }
  const deletingEdited = Boolean(editingState && editingState.chatId === chatId);
  const wasActive = (activeChatId === chatId);
  // R7 P1-4 + R8 P1-4: Clear edit state BEFORE restoring the next chat's draft, and bump
  // monotonic submit epoch instead of resetting to 0 so stale FileReader callbacks stay discarded!
  if (deletingEdited) clearEditMode(wasActive);
  chatDrafts.delete(chatId);
  purgeRecoveredDraftsForChat(chatId);
  bumpChatSubmitEpoch(chatId);
  chats = chats.filter(x => x.id !== chatId);
  if (!chats.length) {
    const fresh = makeEmptyChat();
    chats.push(fresh);
  }
  if (wasActive) {
    activeChatId = chats[0].id;
    restoreChatDraft(activeChatId);
  }
  renderSidebar();
  renderChat();
  return true;
}
)HTML";

    static constexpr std::string_view kPart2b3b = R"HTML(function applyRemoteSnapshotToUi(idx, remoteList, snapOpts = {}){
  const transientFallback = Boolean(snapOpts && snapOpts.transientFallback);
  const remoteMap = new Map(remoteList.map(c => [c.id, c]));
  const localMap = new Map(chats.map(c => [c.id, ensureChatTracking(c)]));
  const merged = [];
  const added = new Set();
  const orderIds = [...idx.order];
  for (const c of remoteList) if (!orderIds.includes(c.id)) orderIds.push(c.id);
  for (const c of chats) if (!orderIds.includes(c.id)) orderIds.push(c.id);
  const isPinned = (id) => Boolean(((abortCtrl || turnBusy) && id === activeTurnChatId) || _pendingDeleteChatIds.has(id));

  const mirrorDel = IDB_FACTORY ? readTombstoneMirror() : {};
  const perChatDel = readPerChatDeletedMap();
  const isConfirmedDeleted = (id) => Boolean(idx.deleted[id] || mirrorDel[id] || perChatDel[id] || _locallyDeletedChatIds.has(id));
  // R12 P1-7: Purge recovered drafts belonging to ANY confirmed-deleted chat (local or remote)!
  if (recoveredDrafts.length) {
    let purgedAny = false;
    for (let i = recoveredDrafts.length - 1; i >= 0; i--) {
      if (recoveredDrafts[i] && isConfirmedDeleted(recoveredDrafts[i].chatId)) {
        recoveredDrafts.splice(i, 1);
        purgedAny = true;
      }
    }
    if (purgedAny) renderRecoveredDraftBanner();
  }
  for (const id of orderIds) {
    if (added.has(id) || isConfirmedDeleted(id)) continue;
    const rc = remoteMap.get(id);
    const lc = localMap.get(id);
    if (rc && lc) {
      if (isPinned(id)) {
        // R4 P1-1 + R9 P1-7: Keep pinned turn / in-flight delete object in-place with all unsaved turns intact!
        merged.push(lc);
      } else if (transientFallback) {
        // R8 P1-4 + R9 P1-2: On transient IDB fallback, adopt remote canonical order FIRST and append
        // local-only non-deleted messages deterministically so ALL tabs converge to the EXACT same order!
        const rDel = new Set([...(rc.deletedMsgIds || []), ...(lc.deletedMsgIds || []), ...lc.unsavedDeletedMsgIds]);
        const nextMsgs = mergeConcurrentMessages(rc.messages, lc.messages, null, rDel);
        if (editingState && editingState.chatId === id && editingState.msgId &&
            !nextMsgs.some(m => m && m.id === editingState.msgId)) {
          // R10 P1-5: Detach edit mode non-destructively so user's typed text & attached images stay preserved!
          clearEditMode(false);
          showTransientNotice("Edited message changed in another tab; draft kept in composer.");
        }
        lc.messages = nextMsgs;
        const rDelArr = Array.from(rDel);
        lc.deletedMsgIds = rDelArr.length > 50000 ? rDelArr.slice(-50000) : rDelArr;
        lc.rev = Math.max(lc.rev || 0, rc.rev || 0);
        lc.baseRev = lc.rev;
        lc.updatedAt = Math.max(lc.updatedAt || 0, rc.updatedAt || 0);
        if (!lc.title && rc.title) lc.title = rc.title;
        merged.push(lc);
      } else if (hasUnsavedChanges(lc)) {
        // R4 P1-4: Preserve local unsaved messages (after QuotaExceededError) across concurrent remote sync!
        const rDel = new Set([...(rc.deletedMsgIds || []), ...lc.unsavedDeletedMsgIds]);
        const remoteIdSet = new Set(rc.messages.map(m => m && m.id).filter(Boolean));
        const stillUnsaved = new Set();
        for (const uid of lc.unsavedMsgIds) {
          if (!remoteIdSet.has(uid) && !rDel.has(uid)) stillUnsaved.add(uid);
        }
        lc.unsavedMsgIds = stillUnsaved;
        lc.messages = mergeConcurrentMessages(rc.messages, lc.messages, lc.unsavedMsgIds, rDel);
        if (editingState && editingState.chatId === id && editingState.msgId &&
            !lc.messages.some(m => m && m.id === editingState.msgId)) {
          clearEditMode(false);
          showTransientNotice("Edited message changed in another tab; draft kept in composer.");
        }
        lc.deletedMsgIds = Array.from(rDel);
        lc.rev = Math.max(lc.rev || 0, rc.rev || 0);
        lc.baseRev = lc.rev;
        lc.updatedAt = Math.max(lc.updatedAt || 0, rc.updatedAt || 0);
        lc.persisted = true;
        if (!lc.title && rc.title) lc.title = rc.title;
        merged.push(lc);
      } else if ((rc.rev || 0) > (lc.rev || 0) ||
                 ((rc.rev || 0) === (lc.rev || 0) &&
                  ((rc.updatedAt || 0) > (lc.updatedAt || 0) || chatContentSig(rc) !== chatContentSig(lc)))) {
        // CX R3 P1-5 + R8 P1-6: Unmodified tab syncs on higher rev, newer updatedAt, OR same-rev merged content diff!
        if (editingState && editingState.chatId === id && editingState.msgId &&
            !rc.messages.some(m => m && m.id === editingState.msgId)) {
          // R10 P1-5: Detach edit mode non-destructively so user's typed text & attached images stay preserved!
          clearEditMode(false);
          showTransientNotice("Edited message changed in another tab; draft kept in composer.");
        }
        merged.push(rc);
      } else {
        merged.push(lc);
      }
      added.add(id);
    } else if (rc) {
      merged.push(rc);
      added.add(id);
    } else if (lc && (transientFallback || !lc.persisted || hasUnsavedChanges(lc) || isPinned(id))) {
      merged.push(lc);
      added.add(id);
    }
  }
  const prevActiveId = activeChatId;
  if (!merged.length) merged.push(makeEmptyChat());
  chats = merged;
  let activeChanged = false;
  if (!chats.some(c => c.id === activeChatId)) {
    // R8 P1-4: Distinguish confirmed deletion from transient read loss!
    // ONLY delete `chatDrafts` when `prevActiveId` has an explicit deletion tombstone;
    // otherwise preserve the live draft in `chatDrafts` and NEVER reset `chatSubmitEpochs`!
    if (isConfirmedDeleted(prevActiveId)) {
      if (editingState && editingState.chatId === prevActiveId) clearEditMode(true);
      chatDrafts.delete(prevActiveId);
      bumpChatSubmitEpoch(prevActiveId);
    } else {
      saveChatDraft(prevActiveId);
      if (editingState && editingState.chatId === prevActiveId) clearEditMode(false);
    }
    activeChatId = chats[0].id;
    activeChanged = (activeChatId !== prevActiveId);
    restoreChatDraft(activeChatId);
  }
  renderSidebar();
  // R6 P1-2: ONLY suppress `renderChat()` when viewing the actively streaming chat!
  // If viewing another chat (or `activeChatId` switched on remote deletion), render immediately!
  const viewingStreamingChat = Boolean((abortCtrl || turnBusy) && activeChatId === activeTurnChatId);
  if (activeChanged || !viewingStreamingChat) renderChat();
}
function syncChatsFromStorage(){
  if (!IDB_FACTORY) {
    applyRemoteSnapshotToUi(readChatIndex(), loadAllChatsFromLocalStorage());
    return Promise.resolve();
  }
  return ensureStoreReady().then(() => {
    if (!idbActive) {
      applyRemoteSnapshotToUi(readChatIndex(), loadAllChatsFromLocalStorage(), { transientFallback: true });
      return;
    }
    return readAllFromIdb().then(({ idx, list }) => applyRemoteSnapshotToUi(idx, list)).catch(() => {
      idbActive = false;
      _idbPromise = null;
      _storeInitPromise = null;
      applyRemoteSnapshotToUi(readChatIndex(), loadAllChatsFromLocalStorage(), { transientFallback: true });
    });
  });
}

// R11 P1-5: Independent recovered-draft queue + non-destructive Restore/Discard banner so rejected
// edits during lock wait are NEVER lost even if user already typed a new draft or switched chats!
function renderRecoveredDraftBanner(){
  const b = $("recoverBanner");
  if (!b) return;
  if (!recoveredDrafts.length) {
    b.style.display = "none";
    return;
  }
  const latest = recoveredDrafts[recoveredDrafts.length - 1];
  const snip = (latest.text || "").replace(/\s+/g, " ").slice(0, 36);
  const imgN = Array.isArray(latest.images) ? latest.images.length : 0;
  const extra = recoveredDrafts.length > 1 ? ` (+${recoveredDrafts.length - 1})` : "";
  const txtEl = $("recoverBannerTxt");
  if (txtEl) {
    txtEl.textContent = `${t("recoveredEditMsg")}${extra}: "${snip}"${imgN ? ` [${imgN} img]` : ""}`;
  }
  const rBtn = $("restoreDraftBtn");
  if (rBtn) rBtn.textContent = t("restoreDraft");
  const dBtn = $("discardDraftBtn");
  if (dBtn) dBtn.textContent = t("discardDraft");
  b.style.display = "flex";
}
function stashRecoveredDraft(entry){
  if (!entry || (!entry.text && (!entry.images || !entry.images.length))) return null;
  const item = {
    id: "rd_" + Date.now() + "_" + (++_fbSeq),
    chatId: entry.chatId || activeChatId || "",
    editMessageId: entry.editMessageId || null,
    text: entry.text || "",
    images: Array.isArray(entry.images) ? entry.images.slice() : [],
    reason: entry.reason || "conflict",
    createdAt: Date.now()
  };
  recoveredDrafts.push(item);
  if (recoveredDrafts.length > 20) recoveredDrafts.shift();
  renderRecoveredDraftBanner();
  return item;
}
function isChatTombstonedAnywhere(chatId){
  if (!chatId) return true;
  if (_locallyDeletedChatIds.has(chatId)) return true;
  const idx = readChatIndex();
  if (idx.deleted[chatId]) return true;
  const mir = IDB_FACTORY ? readTombstoneMirror() : {};
  if (mir[chatId]) return true;
  const per = readPerChatDeletedMap();
  if (per[chatId]) return true;
  return false;
}
function purgeRecoveredDraftsForChat(chatId){
  if (!chatId || !recoveredDrafts.length) return;
  let changed = false;
  for (let i = recoveredDrafts.length - 1; i >= 0; i--) {
    if (recoveredDrafts[i] && recoveredDrafts[i].chatId === chatId) {
      recoveredDrafts.splice(i, 1);
      changed = true;
    }
  }
  if (changed) renderRecoveredDraftBanner();
}
function restoreRecoveredDraft(draftId = null){
  if (!recoveredDrafts.length) return false;
  const idx = draftId ? recoveredDrafts.findIndex(d => d.id === draftId) : (recoveredDrafts.length - 1);
  if (idx < 0) return false;
  const [item] = recoveredDrafts.splice(idx, 1);
  // R12 P1-7: Verify original chat STILL exists and is NOT deleted/tombstoned!
  // NEVER insert a deleted conversation's draft into a different active chat!
  if (!item.chatId || isChatTombstonedAnywhere(item.chatId) || !chats.some(c => c.id === item.chatId)) {
    purgeRecoveredDraftsForChat(item.chatId);
    renderRecoveredDraftBanner();
    showTransientNotice("Original conversation was deleted; recovered draft discarded.");
    return false;
  }
  if (item.chatId !== activeChatId) {
    switchActiveChat(item.chatId);
  }
  clearEditMode(false);
  // R12 P2: Invalidate any pre-restore in-flight FileReader so stale attachments cannot leak into restored draft!
  bumpChatSubmitEpoch(activeChatId);
  // Never silently overwrite a non-empty composer draft on Restore — stash it back into `recoveredDrafts`!
  const curText = (promptEl && promptEl.value) ? promptEl.value : "";
  const curImgs = pendingImages.slice();
  if (curText || curImgs.length) {
    stashRecoveredDraft({ chatId: activeChatId, text: curText, images: curImgs, reason: "stashed_draft" });
  }
  chatDrafts.delete(activeChatId);
  if (promptEl) {
    promptEl.value = item.text || "";
    promptEl.style.height = "auto";
  }
  pendingImages = Array.isArray(item.images) ? item.images.slice() : [];
  renderImageStrip();
  renderRecoveredDraftBanner();
  return true;
}
function discardRecoveredDraft(draftId = null){
  if (!recoveredDrafts.length) return false;
  const idx = draftId ? recoveredDrafts.findIndex(d => d.id === draftId) : (recoveredDrafts.length - 1);
  if (idx < 0) return false;
  recoveredDrafts.splice(idx, 1);
  renderRecoveredDraftBanner();
  return true;
}
function clearEditMode(resetDraft = false){
  editingState = null;
  const eb = $("editBanner");
  if (eb) eb.style.display = "none";
  if (resetDraft) {
    if (activeChatId) bumpChatSubmitEpoch(activeChatId);
    promptEl.value = "";
    promptEl.style.height = "auto";
    pendingImages = [];
    renderImageStrip();
  }
}
function showEditMode(chatId, idxOrMsgId, maybeMsgId = null){
  const msgId = (typeof maybeMsgId === "string" && maybeMsgId)
      ? maybeMsgId
      : ((typeof idxOrMsgId === "string" && idxOrMsgId) ? idxOrMsgId : null);
  const c = chats.find(x => x.id === chatId);
  const eIdx = (c && msgId) ? c.messages.findIndex(m => m && m.id === msgId) : -1;
  const targetMsg = (c && eIdx >= 0) ? c.messages[eIdx] : null;
  const beforeIds = (c && eIdx >= 0) ? c.messages.slice(0, eIdx).map(m => m && m.id).filter(Boolean) : [];
  editingState = {
    chatId,
    msgId,
    beforeIds,
    hadMissingImagesAtStart: Boolean(targetMsg && msgImagesMissing(targetMsg)),
    startImages: (targetMsg && Array.isArray(targetMsg.images)) ? targetMsg.images.slice() : [],
    startMissingImgRefs: (targetMsg && Array.isArray(targetMsg._missingImgRefs))
        ? targetMsg._missingImgRefs.map(x => (x && typeof x === "object") ? Object.assign({}, x) : x)
        : [],
    userModifiedImages: false
  };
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
  renderRecoveredDraftBanner();
  renderChat();
}

function applyTheme(persist = false){
  document.documentElement.setAttribute("data-theme", theme);
  if (persist) {
    try { localStorage.setItem("axd_theme", theme); } catch {}
  }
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
      deleteChat(c.id);
    };
    item.onclick = () => {
      switchActiveChat(c.id);
      $("sidebar").classList.remove("open");
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

function buildMsgNode(msg, idx){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  if (msg.id && d.dataset) d.dataset.msgId = msg.id;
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
      if (abortCtrl || turnBusy) return;
      bumpChatSubmitEpoch(activeChat().id);
      promptEl.value = msg.text || "";
      pendingImages = (msg.images || []).slice();
      renderImageStrip();
      showEditMode(activeChat().id, msg.id || null);
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (idx === activeChat().messages.length - 1){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = () => regenerateMessage(activeChat().id, msg.id);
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
    rm.onclick = () => {
      pendingImages.splice(i, 1);
      if (editingState && editingState.chatId === activeChatId) editingState.userModifiedImages = true;
      renderImageStrip();
    };
    box.appendChild(img);
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  // R7 P1-5: Pin target chat ID and submit epoch BEFORE async FileReader starts!
  // If user switches chats before onload, attach ONLY to the original chat's draft (never active Chat B);
  // if that chat was deleted or already submitted/cleared, discard the stale callback!
  const attachChatId = activeChatId;
  if (!attachChatId) return;
  const attachEpoch = getChatSubmitEpoch(attachChatId);
  for (const f of files){
    if (!f || !f.type || !f.type.startsWith("image/")) continue;
    const r = new FileReader();
    r.onload = () => {
      if (!r.result) return;
      if (!chats.some(x => x.id === attachChatId) || _locallyDeletedChatIds.has(attachChatId)) return;
      if (getChatSubmitEpoch(attachChatId) !== attachEpoch) return;
      if (activeChatId === attachChatId) {
        pendingImages.push(r.result);
        if (editingState && editingState.chatId === attachChatId) editingState.userModifiedImages = true;
        renderImageStrip();
      } else {
        const prev = chatDrafts.get(attachChatId) || { text: "", images: [] };
        const imgs = Array.isArray(prev.images) ? prev.images.slice() : [];
        imgs.push(r.result);
        chatDrafts.set(attachChatId, { text: prev.text || "", images: imgs });
      }
    };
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
    const anyUnsaved = chats.some(c => hasUnsavedChanges(c));
    if (!legacyMigrationBlocked && !storageQuotaExceeded && !anyUnsaved) {
      banner.classList.remove("show");
    } else if (legacyMigrationBlocked || storageQuotaExceeded || anyUnsaved) {
      banner.textContent = t("storageFull");
      banner.classList.add("show");
    }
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

function buildApiMessagesForTurn(chatMsgs, targetUserId, deletedMsgIds = null, turnOpts = null){
  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  // P1 #6 + CX R3 P1-5 + R4 P1-2: Filter out any tombstoned `deletedMsgIds` (and excluded regen target),
  // slice through `targetUserId` on Regenerate, and guarantee `targetUserId` is ALWAYS the final message!
  const delSet = deletedMsgIds instanceof Set
      ? deletedMsgIds
      : new Set(Array.isArray(deletedMsgIds) ? deletedMsgIds : []);
  const excludeMsgId = turnOpts && turnOpts.excludeMsgId ? turnOpts.excludeMsgId : null;
  const stopAtTargetUser = Boolean(turnOpts && turnOpts.stopAtTargetUser);
  let ordered = chatMsgs.filter(m =>
    m &&
    (!excludeMsgId || m.id !== excludeMsgId) &&
    !delSet.has(m.id) &&
    !(m.role === "assistant" && m.parentUserMsgId && delSet.has(m.parentUserMsgId)));
  if (targetUserId) {
    const tIdx = ordered.findIndex(m => m && m.id === targetUserId);
    if (tIdx >= 0) {
      if (stopAtTargetUser) {
        ordered = ordered.slice(0, tIdx + 1);
      } else if (tIdx !== ordered.length - 1) {
        const [targetMsg] = ordered.splice(tIdx, 1);
        ordered.push(targetMsg);
      }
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

function insertAssistantNearParent(messages, aMsg, parentUserMsgId){
)HTML";

    static constexpr std::string_view kPart4a = R"HTML(  if (parentUserMsgId) {
    const pIdx = messages.findIndex(m => m && m.id === parentUserMsgId);
    if (pIdx >= 0) {
      let ins = pIdx + 1;
      while (ins < messages.length && messages[ins].role === "assistant" &&
             messages[ins].parentUserMsgId === parentUserMsgId) {
        ins++;
      }
      messages.splice(ins, 0, aMsg);
      return;
    }
  }
  messages.push(aMsg);
}

// R5 P1-1: Decouple streaming DOM updates from active view! NEVER fall back to the last
// `.msg.assistant` node — only touch DOM when `activeChatId === chatId` AND exact `msgId` matches!
function getStreamingDomTarget(chatId, msgId){
  if (activeChatId !== chatId || !chatEl || typeof chatEl.querySelectorAll !== "function") return null;
  const nodes = chatEl.querySelectorAll(".msg.assistant");
  for (const n of nodes) {
    if (n && n.dataset && n.dataset.msgId === msgId) {
      const bodyEl = typeof n.querySelector === "function" ? n.querySelector(".md") : null;
      return bodyEl ? { wrap: n, bodyEl } : null;
    }
  }
  return null;
}

async function runAssistantTurn(targetChatId, parentUserMsgId = null, turnOpts = null){
  // Support legacy 1-arg call `runAssistantTurn(parentUserMsgId)` as well as pinned `(targetChatId, parentUserMsgId, turnOpts)`!
  let c = chats.find(x => x.id === targetChatId);
  let targetUserId = parentUserMsgId;
  if (!c) {
    if (turnOpts === null && parentUserMsgId === null) {
      c = activeChat();
      targetUserId = targetChatId || null;
    } else {
      turnBusy = false;
      activeTurnChatId = null;
      return;
    }
  }
  if (!c) {
    turnBusy = false;
    activeTurnChatId = null;
    return;
  }
  ensureChatTracking(c);
  if (!targetUserId) {
    const lastU = [...c.messages].reverse().find(m => m && m.role === "user");
    targetUserId = lastU ? lastU.id : null;
  }
  // R4 P1-1: Verify target user message actually exists in the pinned chat BEFORE sending any API call!
  if (!targetUserId || !c.messages.some(m => m && m.id === targetUserId)) {
    turnBusy = false;
    activeTurnChatId = null;
    return;
  }

  const replaceAsstMsgId = turnOpts && turnOpts.replaceAsstMsgId ? turnOpts.replaceAsstMsgId : null;
  const stopAtTargetUser = Boolean(turnOpts && turnOpts.stopAtTargetUser);
  const apiMessages = buildApiMessagesForTurn(c.messages, targetUserId, c.deletedMsgIds, {
    stopAtTargetUser,
    excludeMsgId: replaceAsstMsgId
  });

  let oldAsstBackup = null;
  let oldAsstIdx = -1;
  if (replaceAsstMsgId) {
    oldAsstIdx = c.messages.findIndex(m => m && m.id === replaceAsstMsgId);
    if (oldAsstIdx >= 0) {
      oldAsstBackup = c.messages[oldAsstIdx];
    }
  }
  const regenRootId = replaceAsstMsgId
      ? ((oldAsstBackup && typeof oldAsstBackup.regenRootId === "string" && oldAsstBackup.regenRootId)
          ? oldAsstBackup.regenRootId
          : ((oldAsstBackup && typeof oldAsstBackup.replacesMsgId === "string" && oldAsstBackup.replacesMsgId)
              ? oldAsstBackup.replacesMsgId
              : replaceAsstMsgId))
      : null;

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
    meta: null,
    createdAt: Date.now()
  };
  if (replaceAsstMsgId) {
    aMsg.replacesMsgId = replaceAsstMsgId;
    if (regenRootId) aMsg.regenRootId = regenRootId;
  }

  if (replaceAsstMsgId) {
    if (oldAsstIdx >= 0) {
      c.messages.splice(oldAsstIdx, 1, aMsg);
    } else {
      insertAssistantNearParent(c.messages, aMsg, targetUserId);
    }
  } else {
    insertAssistantNearParent(c.messages, aMsg, targetUserId);
  }
  if (activeChatId === c.id) renderChat();
  let thinkT0 = 0;

  abortCtrl = new AbortController();
  turnBusy = true;
  activeTurnChatId = c.id;
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";

  let turnFailed = false;
  let turnErrorMsg = "";
  let aborted = false;
  let sawDone = false;
  let sawFinishReason = false;
  let finishReason = "";

  const paintMd = () => {
    const dom = getStreamingDomTarget(c.id, aMsg.id);
    if (!dom) return;
    const r = renderMarkdown(aMsg.text);
    dom.bodyEl.innerHTML = r.html;
    wireCopyButtons(dom.bodyEl, r.blocks);
    chatEl.scrollTop = chatEl.scrollHeight;
  };
  const paintThink = () => {
    const dom = getStreamingDomTarget(c.id, aMsg.id);
    if (!dom) return;
    let thinkDetails = typeof dom.wrap.querySelector === "function" ? dom.wrap.querySelector("details.think") : null;
    let thinkSum = thinkDetails && typeof thinkDetails.querySelector === "function" ? thinkDetails.querySelector("summary") : null;
    let thinkBody = thinkDetails && typeof thinkDetails.querySelector === "function" ? thinkDetails.querySelector(".think-body") : null;
    if (!thinkDetails) {
      thinkDetails = document.createElement("details");
      thinkDetails.className = "think";
      thinkDetails.open = true;
      thinkSum = document.createElement("summary");
      thinkBody = document.createElement("div");
      thinkBody.className = "think-body";
      thinkDetails.appendChild(thinkSum);
      thinkDetails.appendChild(thinkBody);
      if (typeof dom.wrap.insertBefore === "function") dom.wrap.insertBefore(thinkDetails, dom.bodyEl);
    }
    if (thinkSum) thinkSum.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
    if (thinkBody) thinkBody.textContent = aMsg.reasoning;
  };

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
      repetition_penalty: parseFloat($("repPen").value || "1"),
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
      turnFailed = true;
      turnErrorMsg = `HTTP ${resp.status}: ` + await resp.text();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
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
          if (payload === "[DONE]") { sawDone = true; continue; }
          const ev = JSON.parse(payload);
          if (ev.choices && ev.choices.length){
            const ch0 = ev.choices[0];
            if (typeof ch0.finish_reason === "string" && ch0.finish_reason.length > 0) {
              sawFinishReason = true;
              finishReason = ch0.finish_reason;
            }
            const delta = ch0.delta || {};
            if (delta.reasoning_content){
              if (!thinkT0) thinkT0 = performance.now();
              aMsg.reasoning += delta.reasoning_content;
              aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
              paintThink();
            }
            if (delta.content){
              const wasEmpty = !aMsg.text;
              aMsg.text += delta.content;
              if (wasEmpty) {
                const dom = getStreamingDomTarget(c.id, aMsg.id);
                const td = dom && typeof dom.wrap.querySelector === "function" ? dom.wrap.querySelector("details.think") : null;
                if (td && td.open) td.open = false;
              }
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
    if (e.name === "AbortError") {
      aborted = true;
    } else {
      turnFailed = true;
      turnErrorMsg = `Error: ${e && e.message ? e.message : String(e)}`;
    }
  } finally {
    if (abortCtrl && abortCtrl.signal && abortCtrl.signal.aborted) aborted = true;
    abortCtrl = null;
    sendBtn.textContent = t("send");
    sendBtn.className = "";
    // R5 P1-3 + R6 P1-4: On Regenerate, unconditionally require a non-empty final answer (`text` or `tool_calls`)
    // AND forbid `error`/`content_filter`! Reasoning-only `stop`/`length` and filtered partial answers NEVER delete `A0`.
    const hasFinalAnswer = Boolean(
      (aMsg.text && aMsg.text.trim().length > 0) ||
      (aMsg.tool_calls && aMsg.tool_calls.length > 0));
    if (replaceAsstMsgId) {
      const canCommitRegen = !turnFailed && !aborted && sawDone && sawFinishReason &&
          finishReason !== "error" && finishReason !== "content_filter" && hasFinalAnswer;
      if (!canCommitRegen) {
        const curIdx = c.messages.findIndex(m => m && m.id === aMsg.id);
        if (curIdx >= 0) {
          if (oldAsstBackup) c.messages.splice(curIdx, 1, oldAsstBackup);
          else c.messages.splice(curIdx, 1);
        }
        if (!aborted) {
          showTransientNotice("Regenerate incomplete (" + (finishReason || "no answer") + "); previous answer kept.");
        }
        turnBusy = false;
        activeTurnChatId = null;
        renderSidebar();
        if (activeChatId === c.id) { renderChat(); promptEl.focus(); }
        pollStatus();
        return;
      }
      // R5 P1-4: Assistant saves NEVER pass `allowCreate: true` — tombstoned chats MUST stay deleted!
      const saveRes = await saveChatLocked(c, {
        allowCreate: false,
        baseRev: turnBaseRev,
        touchedMsgIds: new Set([aMsg.id]),
        removedMsgIds: [replaceAsstMsgId],
        replaceAsstMsgId,
        regenRootId,
        newAssistantMsg: aMsg,
        parentUserMsgId: targetUserId
      });
      turnBusy = false;
      activeTurnChatId = null;
      if (!saveRes.ok && (saveRes.reason === "deleted" || saveRes.reason === "parent_missing" ||
                          saveRes.reason === "parent_deleted" || saveRes.reason === "regen_conflict")) {
        await syncChatsFromStorage();
      } else {
        if (!saveRes.ok && saveRes.reason === "idb_read_error") {
          ensureChatTracking(c);
          c.unsavedMsgIds.add(aMsg.id);
          c.unsavedDeletedMsgIds.add(replaceAsstMsgId);
          showTransientNotice("Could not save reply while browser storage is busy; kept in memory.");
        }
        renderSidebar();
        if (activeChatId === c.id) renderChat();
      }
    } else {
      // R17 P1-6: Apply completion validation to normal sends too — NEVER persist HTTP/network errors
      // or failed streams as assistant history or re-send them in subsequent `/v1/chat/completions` prompts!
      const hasAnyModelOutput = Boolean(
        hasFinalAnswer || (aMsg.reasoning && aMsg.reasoning.trim().length > 0));
      const canCommitNormal = !turnFailed && (
        aborted
          ? hasAnyModelOutput
          : (sawDone && sawFinishReason && finishReason !== "error" && finishReason !== "content_filter" && hasAnyModelOutput));
      if (!canCommitNormal) {
        const curIdx = c.messages.findIndex(m => m && m.id === aMsg.id);
        if (curIdx >= 0) c.messages.splice(curIdx, 1);
        if (!aborted) {
          showTransientNotice(turnErrorMsg || ("Request failed (" + (finishReason || "incomplete stream") + ")."));
        }
        turnBusy = false;
        activeTurnChatId = null;
        renderSidebar();
        if (activeChatId === c.id) { renderChat(); promptEl.focus(); }
        pollStatus();
        return;
      }
      const saveRes = await saveChatLocked(c, {
        allowCreate: false,
        baseRev: turnBaseRev,
        touchedMsgIds: new Set([aMsg.id]),
        newAssistantMsg: aMsg,
        parentUserMsgId: targetUserId
      });
      turnBusy = false;
      activeTurnChatId = null;
      if (!saveRes.ok && (saveRes.reason === "deleted" || saveRes.reason === "parent_deleted")) {
        await syncChatsFromStorage();
      } else {
        if (!saveRes.ok && saveRes.reason === "idb_read_error") {
          ensureChatTracking(c);
          c.unsavedMsgIds.add(aMsg.id);
          showTransientNotice("Could not save reply while browser storage is busy; kept in memory.");
        }
        renderSidebar();
        if (activeChatId === c.id) renderChat();
      }
    }
    pollStatus();
    if (activeChatId === c.id) promptEl.focus();
  }
}
)HTML";

    static constexpr std::string_view kPart4b = R"HTML(async function createNewChat(){
  if (activeChatId) saveChatDraft(activeChatId);
  clearEditMode(false);
  const nc = makeEmptyChat();
  chats.unshift(nc);
  activeChatId = nc.id;
  restoreChatDraft(nc.id);
  renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
  const p = saveChatLocked(nc, { moveToFront: true, allowCreate: true }).finally(() => {
    if (_pendingCreates.get(nc.id) === p) _pendingCreates.delete(nc.id);
  });
  _pendingCreates.set(nc.id, p);
  await p;
  return nc;
}

async function regenerateMessage(chatId, asstMsgId){
  if (abortCtrl || turnBusy) return;
  clearEditMode(false);
  const c = chats.find(x => x.id === chatId);
  if (!c) return;
  const aIdx = c.messages.findIndex(m => m && m.id === asstMsgId && m.role === "assistant");
  if (aIdx < 0) return;
  const oldMsg = c.messages[aIdx];
  let targetUserId = oldMsg.parentUserMsgId || null;
  if (!targetUserId) {
    for (let k = aIdx - 1; k >= 0; k--) {
      if (c.messages[k] && c.messages[k].role === "user") { targetUserId = c.messages[k].id; break; }
    }
  }
  if (!targetUserId || !c.messages.some(m => m && m.id === targetUserId)) return;
  // R4 P1-1 + P1-2 + CX R4 P0-1: Pin turn BEFORE first await and keep storage non-destructive until completion!
  turnBusy = true;
  activeTurnChatId = c.id;
  await runAssistantTurn(c.id, targetUserId, { replaceAsstMsgId: asstMsgId, stopAtTargetUser: true });
}

async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  if (turnBusy) return;
  const rawPromptText = promptEl.value || "";
  const text = rawPromptText.trim();
  if (!text && !pendingImages.length) return;
  const c = activeChat();
  if (!c) return;
  ensureChatTracking(c);
  const targetChatId = c.id;
  const preBaseRev = (typeof c.baseRev === "number") ? c.baseRev : (c.rev || 0);
  const isNewUnsaved = !c.persisted;
  const wasEdit = Boolean(editingState && editingState.chatId === targetChatId && editingState.msgId);
  const editTargetMsgId = wasEdit ? editingState.msgId : null;
  // R10 P1-2: Protect BOTH edit-start predecessors AND live pre-submit predecessors visible in UI!
  let editBeforeIds = null;
  if (wasEdit) {
    const beforeUnion = new Set(Array.isArray(editingState.beforeIds) ? editingState.beforeIds : []);
    const liveEditIdx = c.messages.findIndex(m => m && m.id === editTargetMsgId);
    if (liveEditIdx >= 0) {
      for (let k = 0; k < liveEditIdx; k++) {
        if (c.messages[k] && c.messages[k].id) beforeUnion.add(c.messages[k].id);
      }
    }
    editBeforeIds = Array.from(beforeUnion);
  }
  const prevTitle = c.title;
  const draftImgs = pendingImages.slice();
  const editHadMissingAtStart = wasEdit && Boolean(editingState.hadMissingImagesAtStart);
  const editStartImages = (wasEdit && Array.isArray(editingState.startImages)) ? editingState.startImages.slice() : [];
  const editStartMissingImgRefs = (wasEdit && Array.isArray(editingState.startMissingImgRefs))
      ? editingState.startMissingImgRefs.map(x => (x && typeof x === "object") ? Object.assign({}, x) : x)
      : [];
  const editImgsSameAsStart = wasEdit &&
      draftImgs.length === editStartImages.length &&
      draftImgs.every((u, i) => u === editStartImages[i]);
  const editUserModifiedImages = wasEdit && (Boolean(editingState.userModifiedImages) || !editImgsSameAsStart);
  const uMsg = { id: newMsgId(), role: "user", text, images: draftImgs };
  // R4 P1-1 + R6 P1-3: Pin turn AND take synchronous ownership of Chat A's draft BEFORE the first `await`!
  // Clearing Chat A's composer now ensures switching to Chat B during lock wait NEVER wipes Chat B's draft/images!
  turnBusy = true;
  activeTurnChatId = targetChatId;
  bumpChatSubmitEpoch(targetChatId);
  chatDrafts.delete(targetChatId);
  promptEl.value = "";
  promptEl.style.height = "auto";
  pendingImages = [];
  renderImageStrip();
  if (wasEdit) clearEditMode(false);
  try {
    if (!c.title) c.title = (text || "Image chat").slice(0, 34);
    if (!wasEdit) c.messages.push(uMsg);
    // R5 P1-2: Wait for any in-flight `createNewChat()` initialization on this chat before saving!
    const pendingCreate = _pendingCreates.get(targetChatId);
    if (pendingCreate) { try { await pendingCreate; } catch {} }
    const saveOpts = {
      moveToFront: true,
      allowCreate: isNewUnsaved,
      baseRev: Math.max(preBaseRev, (typeof c.baseRev === "number") ? c.baseRev : (c.rev || 0)),
      touchedMsgIds: new Set([uMsg.id]),
      newUserMsg: uMsg
    };
    if (wasEdit) {
      saveOpts.editTargetMsgId = editTargetMsgId;
      if (editBeforeIds) saveOpts.editExpectedBeforeIds = editBeforeIds;
      saveOpts.editStartImages = editStartImages;
      if (editStartMissingImgRefs.length) saveOpts.editStartMissingImgRefs = editStartMissingImgRefs;
      if (editHadMissingAtStart) saveOpts.editHadMissingImagesAtStart = true;
      if (editUserModifiedImages) saveOpts.editUserModifiedImages = true;
    }
    const saveRes = await saveChatLocked(c, saveOpts);
    if (!saveRes.ok && (saveRes.reason === "deleted" || saveRes.reason === "edit_missing" ||
                        saveRes.reason === "edit_order_conflict" || saveRes.reason === "idb_read_error" ||
                        saveRes.reason === "edit_images_recovered_conflict")) {
      if (!wasEdit) c.messages = c.messages.filter(m => m && m.id !== uMsg.id);
      c.title = prevTitle;
      if (saveRes.reason === "edit_missing" || saveRes.reason === "edit_order_conflict" ||
          saveRes.reason === "idb_read_error" || saveRes.reason === "edit_images_recovered_conflict") {
        // R10 P1-5 + R11 P1-5 + R13 P1-4/P1-5: Restore directly only when composer/`chatDrafts[targetChatId]`
        // is empty; whenever a newer draft already exists, preserve it untouched AND stash into `recoveredDrafts`!
        let restoredDirectly = false;
        if (activeChatId === targetChatId) {
          if (!promptEl.value && !pendingImages.length) {
            promptEl.value = rawPromptText;
            pendingImages = draftImgs.slice();
            renderImageStrip();
            restoredDirectly = true;
          }
        } else {
          const curDraft = chatDrafts.get(targetChatId);
          if (!curDraft || (!curDraft.text && (!curDraft.images || !curDraft.images.length))) {
            chatDrafts.set(targetChatId, { text: rawPromptText, images: draftImgs.slice() });
            restoredDirectly = true;
          }
        }
        if (!restoredDirectly) {
          stashRecoveredDraft({
            chatId: targetChatId,
            editMessageId: editTargetMsgId,
            text: rawPromptText,
            images: draftImgs,
            reason: saveRes.reason
          });
        }
      }
      if (saveRes.reason === "edit_order_conflict") {
        showTransientNotice("Conversation order changed in another tab; view synced before edit.");
      } else if (saveRes.reason === "idb_read_error") {
        showTransientNotice("Could not read conversation from browser storage; draft preserved.");
      } else if (saveRes.reason === "edit_images_recovered_conflict") {
        showTransientNotice("Missing attachments were recovered while editing; please review your edit.");
      }
      turnBusy = false;
      activeTurnChatId = null;
      if (saveRes.reason !== "idb_read_error") {
        await syncChatsFromStorage();
      } else {
        renderSidebar();
        if (activeChatId === targetChatId) renderChat();
      }
      return;
    }
    renderSidebar();
    if (activeChatId === targetChatId) renderChat();
    await runAssistantTurn(targetChatId, uMsg.id);
  } catch (e) {
    turnBusy = false;
    activeTurnChatId = null;
    throw e;
  }
}

$("cancelEditBtn").onclick = () => clearEditMode(true);
$("restoreDraftBtn").onclick = () => restoreRecoveredDraft();
$("discardDraftBtn").onclick = () => discardRecoveredDraft();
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
$("newChatBtn").onclick = () => createNewChat();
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
  const exp = { id: c.id, title: c.title, messages: c.messages, deletedMsgIds: c.deletedMsgIds || [], rev: c.rev || 0, updatedAt: c.updatedAt || 0 };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(exp, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; try { localStorage.setItem("axd_lang", lang); } catch {} applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(true); };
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

if (_syncChan) {
  _syncChan.onmessage = () => { syncChatsFromStorage(); };
}
window.addEventListener("storage", e => {
  if (!e || !e.key || e.key === CHAT_INDEX_KEY || e.key === CHAT_SYNC_PING_KEY ||
      e.key === FALLBACK_JOURNAL_KEY || e.key === TOMBSTONE_MIRROR_KEY ||
      isChatRecordKey(e.key) || isFallbackChatKey(e.key) || isDeleteTombstoneKey(e.key)) {
    syncChatsFromStorage();
  }
});

applyTheme();
applyI18n();
renderSidebar();
if (IDB_FACTORY) {
  ensureStoreReady().then(() => syncChatsFromStorage());
} else if (legacyMigrationBlocked) {
  showStorageFullBanner();
}
if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) syncChatsFromStorage();
  });
}
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart2_img.size() + kPart2_img_ext.size() + kPart2_img_slot.size() + kPart2_img2.size() + kPart2a.size() + kPart2b.size() +
                     kPart2b1.size() + kPart2b1b.size() + kPart2b2.size() + kPart2b2a.size() + kPart2b2b.size() +
                     kPart2b3.size() + kPart2b3_lock.size() + kPart2b3b.size() + kPart2c.size() + kPart3.size() + kPart4.size() +
                     kPart4a.size() + kPart4b.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart2_img);
    combined.append(kPart2_img_ext);
    combined.append(kPart2_img_slot);
    combined.append(kPart2_img2);
    combined.append(kPart2a);
    combined.append(kPart2b);
    combined.append(kPart2b1);
    combined.append(kPart2b1b);
    combined.append(kPart2b2);
    combined.append(kPart2b2a);
    combined.append(kPart2b2b);
    combined.append(kPart2b3);
    combined.append(kPart2b3_lock);
    combined.append(kPart2b3b);
    combined.append(kPart2c);
    combined.append(kPart3);
    combined.append(kPart4);
    combined.append(kPart4a);
    combined.append(kPart4b);
    return combined;
  }();
  return html;
}

}  // namespace axd::server
