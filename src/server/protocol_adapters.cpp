#include "server/protocol_adapters.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <sstream>

#include "core/json.h"

namespace axd::server {

namespace {

std::string iso8601_utc_now() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &now);
#else
  gmtime_r(&now, &utc);
#endif
  char buf[32];
  if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc) == 0) {
    return "1970-01-01T00:00:00Z";
  }
  return std::string(buf);
}

std::string sse_event(std::string_view event_name, std::string_view json_data) {
  std::string out;
  out.reserve(event_name.size() + json_data.size() + 24);
  out += "event: ";
  out += event_name;
  out += "\ndata: ";
  out += json_data;
  out += "\n\n";
  return out;
}

std::string map_canonical_stop_to_anthropic(std::string_view sr) {
  if (sr == "tool_calls") return "tool_use";
  if (sr == "length") return "max_tokens";
  if (sr == "stop_sequence") return "stop_sequence";
  return "end_turn";
}

void write_raw_json_or_empty_obj(vx::JsonWriter& jw, std::string_view json_text) {
  try {
    const auto parsed = JsonValue::parse(json_text);
    if (parsed.is_object()) {
      jw.raw(parsed.dump());
      return;
    }
  } catch (const std::exception&) {
  }
  jw.begin_object();
  if (!json_text.empty()) jw.key("raw").value(json_text);
  jw.end_object();
}

void parse_common_sampling_fields(const JsonValue& obj, CanonicalChatInput& out) {
  if (const auto* t = obj.find("temperature"); t && t->is_number()) {
    out.temperature = std::clamp(static_cast<float>(t->as_double(0.0)), 0.0f, 5.0f);
  }
  if (const auto* tp = obj.find("top_p"); tp && tp->is_number()) {
    out.top_p = std::clamp(static_cast<float>(tp->as_double(1.0)), 0.0f, 1.0f);
  }
  if (const auto* tk = obj.find("top_k"); tk && tk->is_number()) {
    out.top_k = std::max(0, static_cast<int>(tk->as_int64(0)));
  }
  if (const auto* mp = obj.find("min_p"); mp && mp->is_number()) {
    out.min_p = std::clamp(static_cast<float>(mp->as_double(0.0)), 0.0f, 1.0f);
  }
  if (const auto* rp = obj.find("repetition_penalty"); rp && rp->is_number()) {
    out.repetition_penalty = std::clamp(static_cast<float>(rp->as_double(1.0)), 0.01f, 10.0f);
  } else if (const auto* rp2 = obj.find("repeat_penalty"); rp2 && rp2->is_number()) {
    out.repetition_penalty = std::clamp(static_cast<float>(rp2->as_double(1.0)), 0.01f, 10.0f);
  }
  if (const auto* pp = obj.find("presence_penalty"); pp && pp->is_number()) {
    out.presence_penalty = std::clamp(static_cast<float>(pp->as_double(0.0)), -2.0f, 2.0f);
  }
  if (const auto* fp = obj.find("frequency_penalty"); fp && fp->is_number()) {
    out.frequency_penalty = std::clamp(static_cast<float>(fp->as_double(0.0)), -2.0f, 2.0f);
  }
  if (const auto* sd = obj.find("seed"); sd && sd->is_number()) {
    out.seed = static_cast<uint64_t>(sd->as_int64(42));
    out.has_seed = true;
  }
}

void parse_stop_field(const JsonValue* st, std::vector<std::string>& dst) {
  if (!st) return;
  if (st->is_string() && !st->str.empty()) {
    dst.push_back(st->str);
  } else if (st->is_array()) {
    for (const auto& el : st->arr) {
      if (el.is_string() && !el.str.empty()) dst.push_back(el.str);
    }
  }
}

std::string stringify_content_blocks(const JsonValue* v) {
  if (!v || v->is_null()) return {};
  if (v->is_string()) return v->str;
  if (v->is_array()) {
    std::string acc;
    for (const auto& el : v->arr) {
      if (el.is_string()) {
        if (!acc.empty()) acc += "\n";
        acc += el.str;
      } else if (el.is_object()) {
        const std::string t = el.find("type") ? el.find("type")->as_string() : "";
        if (t == "text" || t == "input_text" || t == "output_text") {
          if (const auto* tx = el.find("text"); tx && tx->is_string()) {
            if (!acc.empty()) acc += "\n";
            acc += tx->str;
          }
        }
      }
    }
    return acc;
  }
  return v->dump();
}

}  // namespace

// ============================================================================
// ResponseStateStore
// ============================================================================

bool ResponseStateStore::get(const std::string& id, StoredResponseRecord& out) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = map_.find(id);
  if (it == map_.end()) return false;
  out = it->second;
  return true;
}

void ResponseStateStore::put(StoredResponseRecord rec) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string id = rec.response_id;
  if (map_.find(id) != map_.end()) {
    order_.erase(std::remove(order_.begin(), order_.end(), id), order_.end());
  }
  order_.push_back(id);
  map_[id] = std::move(rec);
  while (map_.size() > kMaxEntries && !order_.empty()) {
    const std::string old = std::move(order_.front());
    order_.pop_front();
    map_.erase(old);
  }
}

bool ResponseStateStore::erase(const std::string& id) {
  std::lock_guard<std::mutex> lk(mu_);
  const bool removed = map_.erase(id) > 0;
  if (removed) {
    order_.erase(std::remove(order_.begin(), order_.end(), id), order_.end());
  }
  return removed;
}

// ============================================================================
// 1. Anthropic Messages API (`/v1/messages`)
// ============================================================================

bool parse_anthropic_messages_request(const JsonValue& body,
                                      int default_max_tokens,
                                      CanonicalChatInput& out,
                                      std::string& err_out) {
  out = CanonicalChatInput{};
  out.max_tokens = default_max_tokens;
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.requested_model = m->str;
  if (const auto* mt = body.find("max_tokens"); mt && mt->is_number()) {
    const int64_t v = mt->as_int64(default_max_tokens);
    if (v < 1) {
      err_out = "max_tokens must be >= 1";
      return false;
    }
    out.max_tokens = static_cast<int>(std::min<int64_t>(v, 1048576));
  }
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  parse_common_sampling_fields(body, out);
  parse_stop_field(body.find("stop_sequences"), out.stop_sequences);

  if (const auto* th = body.find("thinking"); th && th->is_object()) {
    const std::string tt = th->find("type") ? th->find("type")->as_string() : "";
    if (tt == "enabled") {
      out.has_explicit_thinking = true;
      out.explicit_thinking = true;
      const int64_t budget = th->find("budget_tokens") ? th->find("budget_tokens")->as_int64(4096) : 4096;
      out.reasoning_effort = (budget >= 16000) ? "high" : ((budget >= 4000) ? "medium" : "low");
    } else if (tt == "disabled") {
      out.has_explicit_thinking = true;
      out.explicit_thinking = false;
      out.reasoning_effort = "none";
    }
  }

  if (const auto* sys = body.find("system"); sys && !sys->is_null()) {
    const std::string sys_text = stringify_content_blocks(sys);
    if (!sys_text.empty()) {
      ChatMessage sm;
      sm.role = "system";
      sm.content = sys_text;
      out.messages.push_back(std::move(sm));
    }
  }

  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      const auto* nm = t.find("name");
      if (!nm || !nm->is_string() || nm->str.empty()) continue;
      ToolDef td;
      td.name = nm->str;
      if (const auto* d = t.find("description"); d && d->is_string()) td.description = d->str;
      if (const auto* s = t.find("input_schema"); s && s->is_object()) {
        td.parameters = *s;
      } else {
        td.parameters.kind = JsonValue::Kind::Object;
      }
      out.tools.push_back(std::move(td));
    }
  }

  if (const auto* tc = body.find("tool_choice"); tc && tc->is_object()) {
    const std::string t = tc->find("type") ? tc->find("type")->as_string() : "auto";
    if (t == "any") out.tool_choice = ToolChoiceMode::Required;
    else if (t == "none") out.tool_choice = ToolChoiceMode::None;
    else if (t == "tool") {
      out.tool_choice = ToolChoiceMode::Named;
      if (const auto* nm = tc->find("name"); nm && nm->is_string()) out.forced_tool_name = nm->str;
      if (out.forced_tool_name.empty()) {
        err_out = "tool_choice.type='tool' requires non-empty 'name'";
        return false;
      }
    } else {
      out.tool_choice = ToolChoiceMode::Auto;
    }
    if (const auto* dp = tc->find("disable_parallel_tool_use"); dp && dp->is_bool() && dp->b) {
      out.parallel_tool_calls = false;
    }
  }

  const auto* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    err_out = "messages must be a non-empty array";
    return false;
  }

  for (const auto& m : msgs->arr) {
    if (!m.is_object()) {
      err_out = "each message must be an object";
      return false;
    }
    const std::string role = m.find("role") ? m.find("role")->as_string() : "";
    if (role != "user" && role != "assistant") {
      err_out = "Anthropic message role must be 'user' or 'assistant'";
      return false;
    }
    const auto* content = m.find("content");
    if (!content || content->is_string()) {
      ChatMessage cm;
      cm.role = role;
      cm.content = content ? content->str : "";
      out.messages.push_back(std::move(cm));
      continue;
    }
    if (!content->is_array()) {
      err_out = "message content must be a string or content block array";
      return false;
    }

    ChatMessage cur;
    cur.role = role;
    std::vector<ChatMessage> tool_results;
    for (const auto& blk : content->arr) {
      if (!blk.is_object()) continue;
      const std::string bt = blk.find("type") ? blk.find("type")->as_string() : "";
      if (bt == "text") {
        if (const auto* tx = blk.find("text"); tx && tx->is_string()) {
          if (!cur.content.empty()) cur.content += "\n";
          cur.content += tx->str;
        }
      } else if (bt == "thinking") {
        if (const auto* tk = blk.find("thinking"); tk && tk->is_string()) {
          if (!cur.reasoning_content.empty()) cur.reasoning_content += "\n";
          cur.reasoning_content += tk->str;
        }
      } else if (bt == "image") {
        if (const auto* src = blk.find("source"); src && src->is_object()) {
          const std::string st = src->find("type") ? src->find("type")->as_string() : "";
          if (st == "base64") {
            const std::string mt = src->find("media_type") ? src->find("media_type")->as_string("image/png") : "image/png";
            const std::string data = src->find("data") ? src->find("data")->as_string() : "";
            if (!data.empty()) {
              cur.images.push_back("data:" + mt + ";base64," + data);
              cur.content += kImagePlaceholderSentinel;
            }
          } else if (st == "url") {
            const std::string u = src->find("url") ? src->find("url")->as_string() : "";
            if (!u.empty()) {
              cur.images.push_back(u);
              cur.content += kImagePlaceholderSentinel;
            }
          }
        }
      } else if (bt == "tool_use" && role == "assistant") {
        ToolCall tc;
        tc.id = blk.find("id") ? blk.find("id")->as_string() : "";
        tc.name = blk.find("name") ? blk.find("name")->as_string() : "";
        tc.arguments = blk.find("input") ? blk.find("input")->dump() : "{}";
        if (!tc.name.empty()) cur.tool_calls.push_back(std::move(tc));
      } else if (bt == "tool_result" && role == "user") {
        ChatMessage tr;
        tr.role = "tool";
        tr.tool_call_id = blk.find("tool_use_id") ? blk.find("tool_use_id")->as_string() : "";
        tr.content = stringify_content_blocks(blk.find("content"));
        if (const auto* ie = blk.find("is_error"); ie && ie->is_bool() && ie->b) {
          tr.content = "[ERROR] " + tr.content;
        }
        tool_results.push_back(std::move(tr));
      }
    }
    for (auto& tr : tool_results) out.messages.push_back(std::move(tr));
    if (!cur.content.empty() || !cur.reasoning_content.empty() || !cur.tool_calls.empty() || !cur.images.empty() ||
        tool_results.empty()) {
      out.messages.push_back(std::move(cur));
    }
  }
  return true;
}

std::string format_anthropic_message_response(const CanonicalChatOutcome& o) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(o.id);
  jw.key("type").value("message");
  jw.key("role").value("assistant");
  jw.key("model").value(o.model);
  jw.key("content").begin_array();
  if (!o.reasoning.empty()) {
    jw.begin_object();
    jw.key("type").value("thinking");
    jw.key("thinking").value(o.reasoning);
    jw.end_object();
  }
  const auto effective_tcs = apply_parallel_tool_call_limit(o.tool_calls, o.parallel_tool_calls);
  if (!o.content.empty() || effective_tcs.empty()) {
    jw.begin_object();
    jw.key("type").value("text");
    jw.key("text").value(o.content);
    jw.end_object();
  }
  for (const auto& tc : effective_tcs) {
    jw.begin_object();
    jw.key("type").value("tool_use");
    jw.key("id").value(tc.id);
    jw.key("name").value(tc.name);
    jw.key("input");
    write_raw_json_or_empty_obj(jw, tc.arguments);
    jw.end_object();
  }
  jw.end_array();
  jw.key("stop_reason").value(map_canonical_stop_to_anthropic(o.stop_reason));
  if (!o.matched_stop_seq.empty()) {
    jw.key("stop_sequence").value(o.matched_stop_seq);
  } else {
    jw.key("stop_sequence").null();
  }
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(o.prompt_tokens);
  jw.key("output_tokens").value(o.completion_tokens);
  if (o.cached_prompt_tokens > 0) {
    jw.key("cache_read_input_tokens").value(o.cached_prompt_tokens);
  }
  jw.end_object();
  jw.end_object();
  return jw.str();
}

FinishReasonDerivation derive_canonical_finish_reason(bool has_tool_calls,
                                                      bool hit_stop_sequence,
                                                      bool hit_stop_token,
                                                      bool stopped_on_single_tool) {
  FinishReasonDerivation d{};
  // P1 #3 & P1 #6: Only live callback stop on single tool (`stopped_on_single_tool`), EOS/stop token,
  // or stop sequence counts as a clean stop. Exhausting `max_output_tokens` is NEVER masked by post-gen parsing!
  const bool clean_stop = hit_stop_sequence || hit_stop_token || stopped_on_single_tool;
  if (!clean_stop) {
    d.stop_reason = "length";
    d.hit_max_tokens = true;
    return d;
  }
  if (has_tool_calls) {
    d.stop_reason = "tool_calls";
    return d;
  }
  if (hit_stop_sequence) {
    d.stop_reason = "stop_sequence";
    return d;
  }
  d.stop_reason = "stop";
  return d;
}

std::vector<ToolCall> accept_chunk_tool_calls(
    const std::vector<ToolCall>& incoming,
    size_t existing_count,
    bool parallel_tool_calls,
    std::string_view id_prefix,
    const std::function<bool(const std::string&)>& is_permitted) {
  std::vector<ToolCall> accepted;
  for (ToolCall tc : incoming) {
    const size_t total_so_far = existing_count + accepted.size();
    if (!parallel_tool_calls && total_so_far >= 1) break;
    if (is_permitted && !is_permitted(tc.name)) continue;
    if (tc.id.empty()) {
      tc.id = std::string(id_prefix) + std::to_string(total_so_far);
    }
    accepted.push_back(std::move(tc));
  }
  return accepted;
}

std::vector<ToolCall> apply_parallel_tool_call_limit(const std::vector<ToolCall>& calls, bool parallel_tool_calls) {
  if (parallel_tool_calls || calls.size() <= 1) return calls;
  return {calls.front()};
}

AnthropicSseFormatter::AnthropicSseFormatter(std::string msg_id,
                                             std::string model,
                                             int input_tokens,
                                             int cached_input_tokens,
                                             bool parallel_tool_calls)
    : msg_id_(std::move(msg_id)),
      model_(std::move(model)),
      input_tokens_(input_tokens),
      cached_input_tokens_(cached_input_tokens),
      parallel_tool_calls_(parallel_tool_calls) {}

std::string AnthropicSseFormatter::close_active_block() {
  if (active_block_idx_ < 0) return {};
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("content_block_stop");
  jw.key("index").value(active_block_idx_);
  jw.end_object();
  active_block_idx_ = -1;
  active_kind_ = BlockKind::None;
  return sse_event("content_block_stop", jw.str());
}

std::string AnthropicSseFormatter::emit_start() {
  if (started_) return {};
  started_ = true;
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("message_start");
  jw.key("message").begin_object();
  jw.key("id").value(msg_id_);
  jw.key("type").value("message");
  jw.key("role").value("assistant");
  jw.key("model").value(model_);
  jw.key("content").begin_array().end_array();
  jw.key("stop_reason").null();
  jw.key("stop_sequence").null();
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(input_tokens_);
  jw.key("output_tokens").value(0);
  if (cached_input_tokens_ > 0) {
    jw.key("cache_read_input_tokens").value(cached_input_tokens_);
  }
  jw.end_object();
  jw.end_object();
  jw.end_object();
  return sse_event("message_start", jw.str()) + sse_event("ping", R"({"type":"ping"})");
}

std::string AnthropicSseFormatter::emit_thinking_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out;
  if (!started_) out += emit_start();
  if (active_kind_ != BlockKind::Thinking) {
    out += close_active_block();
    active_block_idx_ = next_block_idx_++;
    active_kind_ = BlockKind::Thinking;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("content_block_start");
    jw.key("index").value(active_block_idx_);
    jw.key("content_block").begin_object();
    jw.key("type").value("thinking");
    jw.key("thinking").value("");
    jw.end_object();
    jw.end_object();
    out += sse_event("content_block_start", jw.str());
  }
  vx::JsonWriter dj;
  dj.begin_object();
  dj.key("type").value("content_block_delta");
  dj.key("index").value(active_block_idx_);
  dj.key("delta").begin_object();
  dj.key("type").value("thinking_delta");
  dj.key("thinking").value(delta);
  dj.end_object();
  dj.end_object();
  out += sse_event("content_block_delta", dj.str());
  return out;
}

std::string AnthropicSseFormatter::emit_text_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out;
  if (!started_) out += emit_start();
  if (active_kind_ != BlockKind::Text) {
    out += close_active_block();
    active_block_idx_ = next_block_idx_++;
    active_kind_ = BlockKind::Text;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("content_block_start");
    jw.key("index").value(active_block_idx_);
    jw.key("content_block").begin_object();
    jw.key("type").value("text");
    jw.key("text").value("");
    jw.end_object();
    jw.end_object();
    out += sse_event("content_block_start", jw.str());
  }
  vx::JsonWriter dj;
  dj.begin_object();
  dj.key("type").value("content_block_delta");
  dj.key("index").value(active_block_idx_);
  dj.key("delta").begin_object();
  dj.key("type").value("text_delta");
  dj.key("text").value(delta);
  dj.end_object();
  dj.end_object();
  out += sse_event("content_block_delta", dj.str());
  return out;
}

std::string AnthropicSseFormatter::emit_tool_call(const ToolCall& tc) {
  if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) return {};
  ++emitted_tool_calls_;
  std::string out;
  if (!started_) out += emit_start();
  out += close_active_block();
  const int idx = next_block_idx_++;
  {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("content_block_start");
    jw.key("index").value(idx);
    jw.key("content_block").begin_object();
    jw.key("type").value("tool_use");
    jw.key("id").value(tc.id);
    jw.key("name").value(tc.name);
    jw.key("input").begin_object().end_object();
    jw.end_object();
    jw.end_object();
    out += sse_event("content_block_start", jw.str());
  }
  if (!tc.arguments.empty()) {
    vx::JsonWriter dj;
    dj.begin_object();
    dj.key("type").value("content_block_delta");
    dj.key("index").value(idx);
    dj.key("delta").begin_object();
    dj.key("type").value("input_json_delta");
    dj.key("partial_json").value(tc.arguments);
    dj.end_object();
    dj.end_object();
    out += sse_event("content_block_delta", dj.str());
  }
  {
    vx::JsonWriter sj;
    sj.begin_object();
    sj.key("type").value("content_block_stop");
    sj.key("index").value(idx);
    sj.end_object();
    out += sse_event("content_block_stop", sj.str());
  }
  return out;
}

std::string AnthropicSseFormatter::emit_finish(std::string_view canonical_stop_reason,
                                               int output_tokens,
                                               std::string_view matched_stop_seq) {
  if (finished_) return {};
  finished_ = true;
  std::string out;
  if (!started_) out += emit_start();
  out += close_active_block();
  {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("message_delta");
    jw.key("delta").begin_object();
    jw.key("stop_reason").value(map_canonical_stop_to_anthropic(canonical_stop_reason));
    if (canonical_stop_reason == "stop_sequence" && !matched_stop_seq.empty()) {
      jw.key("stop_sequence").value(matched_stop_seq);
    } else {
      jw.key("stop_sequence").null();
    }
    jw.end_object();
    jw.key("usage").begin_object();
    jw.key("output_tokens").value(output_tokens);
    jw.end_object();
    jw.end_object();
    out += sse_event("message_delta", jw.str());
  }
  out += sse_event("message_stop", R"({"type":"message_stop"})");
  return out;
}

// ============================================================================
// 2. OpenAI Responses API (`/v1/responses`)
// ============================================================================

bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore& store,
                                    int default_max_tokens,
                                    CanonicalChatInput& out,
                                    int& err_http_code,
                                    std::string& err_out) {
  out = CanonicalChatInput{};
  out.max_tokens = default_max_tokens;
  err_http_code = 400;
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.requested_model = m->str;
  if (const auto* mt = body.find("max_output_tokens"); mt && mt->is_number()) {
    const int64_t v = mt->as_int64(default_max_tokens);
    if (v < 1) {
      err_out = "max_output_tokens must be >= 1";
      return false;
    }
    out.max_tokens = static_cast<int>(std::min<int64_t>(v, 1048576));
  }
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* sr = body.find("store"); sr && sr->is_bool()) out.store_response = sr->b;
  if (const auto* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) out.parallel_tool_calls = ptc->b;
  parse_common_sampling_fields(body, out);
  parse_stop_field(body.find("stop"), out.stop_sequences);

  if (const auto* rsn = body.find("reasoning"); rsn && rsn->is_object()) {
    if (const auto* ef = rsn->find("effort"); ef && ef->is_string()) {
      out.reasoning_effort = ef->str;
      if (ef->str == "none") {
        out.has_explicit_thinking = true;
        out.explicit_thinking = false;
      } else if (!ef->str.empty()) {
        out.has_explicit_thinking = true;
        out.explicit_thinking = true;
      }
    }
  }

  if (const auto* tx = body.find("text"); tx && tx->is_object()) {
    if (const auto* fmt = tx->find("format"); fmt && fmt->is_object()) {
      const std::string ft = fmt->find("type") ? fmt->find("type")->as_string() : "text";
      if (ft == "json_object") {
        out.response_schema_json = R"({"type":"object"})";
      } else if (ft == "json_schema") {
        if (const auto* sch = fmt->find("schema"); sch && sch->is_object()) {
          out.response_schema_json = sch->dump();
        } else {
          err_out = "text.format.type='json_schema' requires a 'schema' object";
          return false;
        }
      }
    }
  }

  std::vector<ChatMessage> base_conv;
  if (const auto* prev = body.find("previous_response_id"); prev && prev->is_string() && !prev->str.empty()) {
    StoredResponseRecord rec;
    if (!store.get(prev->str, rec)) {
      err_http_code = 404;
      err_out = "previous_response_id '" + prev->str + "' not found";
      return false;
    }
    out.previous_response_id = prev->str;
    base_conv = std::move(rec.conversation);
  }

  std::string req_instructions;
  if (const auto* inst = body.find("instructions"); inst && inst->is_string() && !inst->str.empty()) {
    req_instructions = inst->str;
  }

  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      const std::string tp = t.find("type") ? t.find("type")->as_string() : "function";
      if (tp != "function") continue;
      const JsonValue* fn = (t.find("function") && t.find("function")->is_object()) ? t.find("function") : &t;
      const auto* nm = fn->find("name");
      if (!nm || !nm->is_string() || nm->str.empty()) continue;
      ToolDef td;
      td.name = nm->str;
      if (const auto* d = fn->find("description"); d && d->is_string()) td.description = d->str;
      if (const auto* p = fn->find("parameters"); p && p->is_object()) {
        td.parameters = *p;
      } else {
        td.parameters.kind = JsonValue::Kind::Object;
      }
      out.tools.push_back(std::move(td));
    }
  }

  if (const auto* tc = body.find("tool_choice"); tc) {
    if (tc->is_string()) {
      if (tc->str == "none") out.tool_choice = ToolChoiceMode::None;
      else if (tc->str == "required") out.tool_choice = ToolChoiceMode::Required;
      else out.tool_choice = ToolChoiceMode::Auto;
    } else if (tc->is_object()) {
      const std::string tp = tc->find("type") ? tc->find("type")->as_string() : "";
      if (tp == "function") {
        out.tool_choice = ToolChoiceMode::Named;
        if (const auto* nm = tc->find("name"); nm && nm->is_string()) out.forced_tool_name = nm->str;
        else if (const auto* fn = tc->find("function"); fn && fn->is_object() && fn->find("name")) {
          out.forced_tool_name = fn->find("name")->as_string();
        }
      }
    }
  }

  const auto* inp = body.find("input");
  if (!inp || inp->is_null()) {
    err_out = "input is required";
    return false;
  }
  auto extract_reasoning_item_text = [](const JsonValue& item) -> std::string {
    std::string out_r;
    auto append_part = [&](const std::string& s) {
      if (s.empty()) return;
      if (!out_r.empty()) out_r += "\n";
      out_r += s;
    };
    auto scan_blocks = [&](const JsonValue* v) {
      if (!v) return;
      if (v->is_string()) {
        append_part(v->str);
      } else if (v->is_array()) {
        for (const auto& b : v->arr) {
          if (b.is_string()) {
            append_part(b.str);
          } else if (b.is_object()) {
            if (const auto* tx = b.find("text"); tx && tx->is_string()) {
              append_part(tx->str);
            }
          }
        }
      }
    };
    scan_blocks(item.find("summary"));
    if (out_r.empty()) scan_blocks(item.find("content"));
    if (out_r.empty()) {
      if (const auto* tx = item.find("text"); tx && tx->is_string()) append_part(tx->str);
    }
    return out_r;
  };
  auto attach_reasoning = [](ChatMessage& am, std::string& pending) {
    if (pending.empty()) return;
    if (am.reasoning_content.empty()) {
      am.reasoning_content = std::move(pending);
    } else {
      am.reasoning_content += "\n" + pending;
    }
    pending.clear();
  };

  if (inp->is_string()) {
    ChatMessage um;
    um.role = "user";
    um.content = inp->str;
    base_conv.push_back(std::move(um));
  } else if (inp->is_array()) {
    std::string pending_reasoning;
    auto flush_pending_reasoning_to_prev_assistant = [&]() {
      if (pending_reasoning.empty()) return;
      if (!base_conv.empty() && (base_conv.back().role == "assistant" || base_conv.back().role == "model")) {
        attach_reasoning(base_conv.back(), pending_reasoning);
      } else {
        pending_reasoning.clear();
      }
    };
    for (const auto& item : inp->arr) {
      if (item.is_string()) {
        flush_pending_reasoning_to_prev_assistant();
        ChatMessage um;
        um.role = "user";
        um.content = item.str;
        base_conv.push_back(std::move(um));
        continue;
      }
      if (!item.is_object()) continue;
      const auto* tp_val = item.find("type");
      const bool has_explicit_type = (tp_val && tp_val->is_string() && !tp_val->str.empty());
      const std::string itype = has_explicit_type ? tp_val->str : "message";
      if (itype == "reasoning") {
        // R17 P1-5: Explicitly parse Responses API `type:"reasoning"` items (e.g. re-fed from prior `output`),
        // attaching reasoning text to the corresponding assistant message and NEVER fabricating a bogus `user` turn!
        const std::string rtxt = extract_reasoning_item_text(item);
        if (!rtxt.empty()) {
          if (!pending_reasoning.empty()) pending_reasoning += "\n";
          pending_reasoning += rtxt;
        }
        continue;
      } else if (itype == "function_call_output") {
        flush_pending_reasoning_to_prev_assistant();
        ChatMessage tm;
        tm.role = "tool";
        tm.tool_call_id = item.find("call_id") ? item.find("call_id")->as_string() : "";
        tm.content = stringify_content_blocks(item.find("output"));
        base_conv.push_back(std::move(tm));
      } else if (itype == "function_call") {
        ToolCall fc;
        fc.id = item.find("call_id") ? item.find("call_id")->as_string()
                                     : (item.find("id") ? item.find("id")->as_string() : "");
        fc.name = item.find("name") ? item.find("name")->as_string() : "";
        fc.arguments = item.find("arguments") ? item.find("arguments")->as_string("{}") : "{}";
        if (!base_conv.empty() && base_conv.back().role == "assistant") {
          attach_reasoning(base_conv.back(), pending_reasoning);
          base_conv.back().tool_calls.push_back(std::move(fc));
        } else {
          ChatMessage am;
          am.role = "assistant";
          attach_reasoning(am, pending_reasoning);
          am.tool_calls.push_back(std::move(fc));
          base_conv.push_back(std::move(am));
        }
      } else if (itype == "message" || item.find("role") != nullptr || item.find("content") != nullptr) {
        ChatMessage cm;
        cm.role = item.find("role") ? item.find("role")->as_string("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (cm.role == "assistant" || cm.role == "model") {
          attach_reasoning(cm, pending_reasoning);
        } else {
          flush_pending_reasoning_to_prev_assistant();
        }
        const auto* cnt = item.find("content");
        if (cnt && cnt->is_string()) {
          cm.content = cnt->str;
        } else if (cnt && cnt->is_array()) {
          for (const auto& part : cnt->arr) {
            if (!part.is_object()) continue;
            const std::string pt = part.find("type") ? part.find("type")->as_string() : "";
            if (pt == "input_text" || pt == "output_text" || pt == "text") {
              if (const auto* tx = part.find("text"); tx && tx->is_string()) {
                if (!cm.content.empty()) cm.content += "\n";
                cm.content += tx->str;
              }
            } else if (pt == "input_image" || pt == "image_url") {
              std::string u;
              if (const auto* iu = part.find("image_url")) {
                if (iu->is_string()) u = iu->str;
                else if (iu->is_object() && iu->find("url")) u = iu->find("url")->as_string();
              }
              if (!u.empty()) {
                cm.images.push_back(std::move(u));
                cm.content += kImagePlaceholderSentinel;
              }
            }
          }
        }
        base_conv.push_back(std::move(cm));
      }
      // Any other non-message Responses item without role/content (e.g. item_reference) is skipped cleanly.
    }
    flush_pending_reasoning_to_prev_assistant();
  } else {
    err_out = "input must be a string or an array of items";
    return false;
  }

  if (base_conv.empty()) {
    err_out = "input produced no messages";
    return false;
  }
  // R17 P1-4: Keep per-request `instructions` strictly ephemeral to THIS turn's prompt (`out.messages`),
  // while storing ONLY the underlying conversation (`out.stored_messages`) for `previous_response_id` chaining!
  out.stored_messages = base_conv;
  out.messages = std::move(base_conv);
  if (!req_instructions.empty()) {
    ChatMessage sm;
    sm.role = "system";
    sm.content = std::move(req_instructions);
    out.messages.insert(out.messages.begin(), std::move(sm));
  }
  return true;
}

std::vector<ChatMessage> build_responses_stored_conversation(const CanonicalChatInput& cin,
                                                             const CanonicalChatOutcome& outcome) {
  std::vector<ChatMessage> conv = !cin.stored_messages.empty() ? cin.stored_messages : cin.messages;
  ChatMessage am;
  am.role = "assistant";
  am.content = outcome.content;
  am.reasoning_content = outcome.reasoning;
  am.tool_calls = outcome.tool_calls;
  conv.push_back(std::move(am));
  return conv;
}

std::string format_openai_response_object(const CanonicalChatOutcome& o) {
  const bool is_incomplete = (o.stop_reason == "length" || o.hit_max_tokens);
  const std::string status = is_incomplete ? "incomplete" : "completed";
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(o.id);
  jw.key("object").value("response");
  jw.key("created_at").value(o.created_unix);
  jw.key("status").value(status);
  if (is_incomplete) {
    jw.key("incomplete_details").begin_object();
    jw.key("reason").value("max_output_tokens");
    jw.end_object();
  } else {
    jw.key("incomplete_details").null();
  }
  jw.key("model").value(o.model);
  jw.key("output").begin_array();

  std::string aggregate_output_text = o.content;
  if (!o.response_items.empty()) {
    size_t fc_emitted = 0;
    size_t msg_emitted = 0;
    size_t rs_emitted = 0;
    std::string joined_msg_text;
    for (const auto& item : o.response_items) {
      if (item.kind == ResponseOutputItem::Kind::Reasoning) {
        const std::string item_id = !item.id.empty()
                                        ? item.id
                                        : (rs_emitted == 0 ? ("rs_" + o.id)
                                                           : ("rs_" + o.id + "_" + std::to_string(rs_emitted)));
        ++rs_emitted;
        jw.begin_object();
        jw.key("id").value(item_id);
        jw.key("type").value("reasoning");
        jw.key("status").value("completed");
        jw.key("summary").begin_array();
        jw.begin_object();
        jw.key("type").value("summary_text");
        jw.key("text").value(item.text);
        jw.end_object();
        jw.end_array();
        jw.end_object();
      } else if (item.kind == ResponseOutputItem::Kind::Message) {
        const std::string item_id = !item.id.empty()
                                        ? item.id
                                        : (msg_emitted == 0 ? ("msg_" + o.id)
                                                            : ("msg_" + o.id + "_" + std::to_string(msg_emitted)));
        ++msg_emitted;
        joined_msg_text += item.text;
        jw.begin_object();
        jw.key("id").value(item_id);
        jw.key("type").value("message");
        jw.key("status").value("completed");
        jw.key("role").value("assistant");
        jw.key("content").begin_array();
        jw.begin_object();
        jw.key("type").value("output_text");
        jw.key("text").value(item.text);
        jw.key("annotations").begin_array().end_array();
        jw.end_object();
        jw.end_array();
        jw.end_object();
      } else if (item.kind == ResponseOutputItem::Kind::FunctionCall) {
        if (!o.parallel_tool_calls && fc_emitted >= 1) continue;
        const std::string item_id = !item.id.empty()
                                        ? item.id
                                        : ("fc_" + o.id + "_" + std::to_string(fc_emitted));
        ++fc_emitted;
        jw.begin_object();
        jw.key("id").value(item_id);
        jw.key("type").value("function_call");
        jw.key("status").value("completed");
        jw.key("call_id").value(item.tool_call.id);
        jw.key("name").value(item.tool_call.name);
        jw.key("arguments").value(item.tool_call.arguments);
        jw.end_object();
      }
    }
    if (aggregate_output_text.empty()) aggregate_output_text = std::move(joined_msg_text);
  } else {
    const auto effective_tcs = apply_parallel_tool_call_limit(o.tool_calls, o.parallel_tool_calls);
    if (!o.reasoning.empty()) {
      jw.begin_object();
      jw.key("id").value("rs_" + o.id);
      jw.key("type").value("reasoning");
      jw.key("status").value("completed");
      jw.key("summary").begin_array();
      jw.begin_object();
      jw.key("type").value("summary_text");
      jw.key("text").value(o.reasoning);
      jw.end_object();
      jw.end_array();
      jw.end_object();
    }
    if (!o.content.empty() || effective_tcs.empty()) {
      jw.begin_object();
      jw.key("id").value("msg_" + o.id);
      jw.key("type").value("message");
      jw.key("status").value("completed");
      jw.key("role").value("assistant");
      jw.key("content").begin_array();
      jw.begin_object();
      jw.key("type").value("output_text");
      jw.key("text").value(o.content);
      jw.key("annotations").begin_array().end_array();
      jw.end_object();
      jw.end_array();
      jw.end_object();
    }
    for (size_t i = 0; i < effective_tcs.size(); ++i) {
      const auto& tc = effective_tcs[i];
      jw.begin_object();
      jw.key("id").value("fc_" + o.id + "_" + std::to_string(i));
      jw.key("type").value("function_call");
      jw.key("status").value("completed");
      jw.key("call_id").value(tc.id);
      jw.key("name").value(tc.name);
      jw.key("arguments").value(tc.arguments);
      jw.end_object();
    }
  }
  jw.end_array();
  jw.key("output_text").value(aggregate_output_text);
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(o.prompt_tokens);
  jw.key("input_tokens_details").begin_object();
  jw.key("cached_tokens").value(o.cached_prompt_tokens);
  jw.end_object();
  jw.key("output_tokens").value(o.completion_tokens);
  jw.key("total_tokens").value(o.prompt_tokens + o.completion_tokens);
  jw.end_object();
  jw.end_object();
  return jw.str();
}

ResponsesSseFormatter::ResponsesSseFormatter(std::string resp_id,
                                             std::string model,
                                             int64_t created_unix,
                                             bool parallel_tool_calls)
    : resp_id_(std::move(resp_id)),
      model_(std::move(model)),
      created_unix_(created_unix),
      parallel_tool_calls_(parallel_tool_calls) {}

std::string ResponsesSseFormatter::emit_start() {
  if (started_) return {};
  started_ = true;
  auto make_resp_shell = [&](std::string_view status) {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(resp_id_);
    jw.key("object").value("response");
    jw.key("created_at").value(created_unix_);
    jw.key("status").value(status);
    jw.key("model").value(model_);
    jw.key("output").begin_array().end_array();
    jw.end_object();
    return jw.str();
  };
  std::string out;
  {
    vx::JsonWriter e1;
    e1.begin_object();
    e1.key("type").value("response.created");
    e1.key("sequence_number").value(seq_++);
    e1.key("response").raw(make_resp_shell("in_progress"));
    e1.end_object();
    out += sse_event("response.created", e1.str());
  }
  {
    vx::JsonWriter e2;
    e2.begin_object();
    e2.key("type").value("response.in_progress");
    e2.key("sequence_number").value(seq_++);
    e2.key("response").raw(make_resp_shell("in_progress"));
    e2.end_object();
    out += sse_event("response.in_progress", e2.str());
  }
  return out;
}

std::string ResponsesSseFormatter::close_reasoning_if_open() {
  if (active_reasoning_idx_ < 0) return {};
  const int idx = active_reasoning_idx_;
  active_reasoning_idx_ = -1;
  const auto& item = items_[static_cast<size_t>(idx)];
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("response.output_item.done");
  jw.key("sequence_number").value(seq_++);
  jw.key("output_index").value(idx);
  jw.key("item").begin_object();
  jw.key("id").value(item.id);
  jw.key("type").value("reasoning");
  jw.key("status").value("completed");
  jw.key("summary").begin_array();
  jw.begin_object();
  jw.key("type").value("summary_text");
  jw.key("text").value(item.text);
  jw.end_object();
  jw.end_array();
  jw.end_object();
  jw.end_object();
  return sse_event("response.output_item.done", jw.str());
}

std::string ResponsesSseFormatter::close_text_if_open() {
  if (active_message_idx_ < 0) return {};
  const int idx = active_message_idx_;
  active_message_idx_ = -1;
  const auto& item = items_[static_cast<size_t>(idx)];
  std::string out;
  {
    vx::JsonWriter td;
    td.begin_object();
    td.key("type").value("response.output_text.done");
    td.key("sequence_number").value(seq_++);
    td.key("item_id").value(item.id);
    td.key("output_index").value(idx);
    td.key("content_index").value(0);
    td.key("text").value(item.text);
    td.end_object();
    out += sse_event("response.output_text.done", td.str());
  }
  {
    vx::JsonWriter id;
    id.begin_object();
    id.key("type").value("response.output_item.done");
    id.key("sequence_number").value(seq_++);
    id.key("output_index").value(idx);
    id.key("item").begin_object();
    id.key("id").value(item.id);
    id.key("type").value("message");
    id.key("status").value("completed");
    id.key("role").value("assistant");
    id.key("content").begin_array();
    id.begin_object();
    id.key("type").value("output_text");
    id.key("text").value(item.text);
    id.key("annotations").begin_array().end_array();
    id.end_object();
    id.end_array();
    id.end_object();
    id.end_object();
    out += sse_event("response.output_item.done", id.str());
  }
  return out;
}

std::string ResponsesSseFormatter::emit_reasoning_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out;
  if (!started_) out += emit_start();
  out += close_text_if_open();
  if (active_reasoning_idx_ < 0) {
    const int rseq = next_reasoning_seq_++;
    ResponseOutputItem item;
    item.kind = ResponseOutputItem::Kind::Reasoning;
    item.id = (rseq == 0) ? ("rs_" + resp_id_) : ("rs_" + resp_id_ + "_" + std::to_string(rseq));
    active_reasoning_idx_ = static_cast<int>(items_.size());
    items_.push_back(std::move(item));
    const auto& cur = items_[static_cast<size_t>(active_reasoning_idx_)];
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("response.output_item.added");
    jw.key("sequence_number").value(seq_++);
    jw.key("output_index").value(active_reasoning_idx_);
    jw.key("item").begin_object();
    jw.key("id").value(cur.id);
    jw.key("type").value("reasoning");
    jw.key("status").value("in_progress");
    jw.key("summary").begin_array().end_array();
    jw.end_object();
    jw.end_object();
    out += sse_event("response.output_item.added", jw.str());
  }
  auto& cur = items_[static_cast<size_t>(active_reasoning_idx_)];
  cur.text.append(delta.data(), delta.size());
  vx::JsonWriter dj;
  dj.begin_object();
  dj.key("type").value("response.reasoning_summary_text.delta");
  dj.key("sequence_number").value(seq_++);
  dj.key("item_id").value(cur.id);
  dj.key("output_index").value(active_reasoning_idx_);
  dj.key("summary_index").value(0);
  dj.key("delta").value(delta);
  dj.end_object();
  out += sse_event("response.reasoning_summary_text.delta", dj.str());
  return out;
}

std::string ResponsesSseFormatter::emit_text_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out;
  if (!started_) out += emit_start();
  out += close_reasoning_if_open();
  if (active_message_idx_ < 0) {
    const int mseq = next_message_seq_++;
    ResponseOutputItem item;
    item.kind = ResponseOutputItem::Kind::Message;
    item.id = (mseq == 0) ? ("msg_" + resp_id_) : ("msg_" + resp_id_ + "_" + std::to_string(mseq));
    active_message_idx_ = static_cast<int>(items_.size());
    items_.push_back(std::move(item));
    const auto& cur = items_[static_cast<size_t>(active_message_idx_)];
    {
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("type").value("response.output_item.added");
      jw.key("sequence_number").value(seq_++);
      jw.key("output_index").value(active_message_idx_);
      jw.key("item").begin_object();
      jw.key("id").value(cur.id);
      jw.key("type").value("message");
      jw.key("status").value("in_progress");
      jw.key("role").value("assistant");
      jw.key("content").begin_array().end_array();
      jw.end_object();
      jw.end_object();
      out += sse_event("response.output_item.added", jw.str());
    }
    {
      vx::JsonWriter cp;
      cp.begin_object();
      cp.key("type").value("response.content_part.added");
      cp.key("sequence_number").value(seq_++);
      cp.key("item_id").value(cur.id);
      cp.key("output_index").value(active_message_idx_);
      cp.key("content_index").value(0);
      cp.key("part").begin_object();
      cp.key("type").value("output_text");
      cp.key("text").value("");
      cp.key("annotations").begin_array().end_array();
      cp.end_object();
      cp.end_object();
      out += sse_event("response.content_part.added", cp.str());
    }
  }
  auto& cur = items_[static_cast<size_t>(active_message_idx_)];
  cur.text.append(delta.data(), delta.size());
  vx::JsonWriter dj;
  dj.begin_object();
  dj.key("type").value("response.output_text.delta");
  dj.key("sequence_number").value(seq_++);
  dj.key("item_id").value(cur.id);
  dj.key("output_index").value(active_message_idx_);
  dj.key("content_index").value(0);
  dj.key("delta").value(delta);
  dj.end_object();
  out += sse_event("response.output_text.delta", dj.str());
  return out;
}

std::string ResponsesSseFormatter::emit_tool_call(const ToolCall& tc) {
  if (!parallel_tool_calls_ && next_tool_call_idx_ >= 1) return {};
  std::string out;
  if (!started_) out += emit_start();
  out += close_reasoning_if_open();
  out += close_text_if_open();
  const int idx = static_cast<int>(items_.size());
  const int tc_seq = next_tool_call_idx_++;
  const std::string item_id = "fc_" + resp_id_ + "_" + std::to_string(tc_seq);
  ResponseOutputItem item;
  item.kind = ResponseOutputItem::Kind::FunctionCall;
  item.id = item_id;
  item.tool_call = tc;
  items_.push_back(std::move(item));
  {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("type").value("response.output_item.added");
    jw.key("sequence_number").value(seq_++);
    jw.key("output_index").value(idx);
    jw.key("item").begin_object();
    jw.key("id").value(item_id);
    jw.key("type").value("function_call");
    jw.key("status").value("in_progress");
    jw.key("call_id").value(tc.id);
    jw.key("name").value(tc.name);
    jw.key("arguments").value("");
    jw.end_object();
    jw.end_object();
    out += sse_event("response.output_item.added", jw.str());
  }
  {
    vx::JsonWriter dj;
    dj.begin_object();
    dj.key("type").value("response.function_call_arguments.delta");
    dj.key("sequence_number").value(seq_++);
    dj.key("item_id").value(item_id);
    dj.key("output_index").value(idx);
    dj.key("delta").value(tc.arguments);
    dj.end_object();
    out += sse_event("response.function_call_arguments.delta", dj.str());
  }
  {
    vx::JsonWriter dn;
    dn.begin_object();
    dn.key("type").value("response.function_call_arguments.done");
    dn.key("sequence_number").value(seq_++);
    dn.key("item_id").value(item_id);
    dn.key("output_index").value(idx);
    dn.key("arguments").value(tc.arguments);
    dn.end_object();
    out += sse_event("response.function_call_arguments.done", dn.str());
  }
  {
    vx::JsonWriter id;
    id.begin_object();
    id.key("type").value("response.output_item.done");
    id.key("sequence_number").value(seq_++);
    id.key("output_index").value(idx);
    id.key("item").begin_object();
    id.key("id").value(item_id);
    id.key("type").value("function_call");
    id.key("status").value("completed");
    id.key("call_id").value(tc.id);
    id.key("name").value(tc.name);
    id.key("arguments").value(tc.arguments);
    id.end_object();
    id.end_object();
    out += sse_event("response.output_item.done", id.str());
  }
  return out;
}

std::string ResponsesSseFormatter::emit_completed(const CanonicalChatOutcome& final_outcome) {
  std::string out;
  if (!started_) out += emit_start();
  out += close_reasoning_if_open();
  out += close_text_if_open();

  CanonicalChatOutcome eff = final_outcome;
  if (!items_.empty()) {
    eff.response_items = items_;
  }
  if (!parallel_tool_calls_) eff.parallel_tool_calls = false;

  const bool is_incomplete = (eff.stop_reason == "length" || eff.hit_max_tokens);
  const std::string_view ev_name = is_incomplete ? std::string_view("response.incomplete")
                                                 : std::string_view("response.completed");
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value(ev_name);
  jw.key("sequence_number").value(seq_++);
  jw.key("response").raw(format_openai_response_object(eff));
  jw.end_object();
  out += sse_event(ev_name, jw.str());
  return out;
}

// ============================================================================
// 3. Ollama Compatibility API (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`)
// ============================================================================

namespace {

void parse_ollama_options(const JsonValue& body, CanonicalChatInput& out) {
  if (const auto* m = body.find("model"); m && m->is_string()) out.requested_model = m->str;
  out.stream = true;
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) out.parallel_tool_calls = ptc->b;
  if (const auto* th = body.find("think"); th && th->is_bool()) {
    out.has_explicit_thinking = true;
    out.explicit_thinking = th->b;
    out.reasoning_effort = th->b ? "medium" : "none";
  }
  if (const auto* fmt = body.find("format"); fmt) {
    if (fmt->is_string() && fmt->str == "json") {
      out.response_schema_json = R"({"type":"object"})";
    } else if (fmt->is_object()) {
      out.response_schema_json = fmt->dump();
    }
  }
  if (const auto* opts = body.find("options"); opts && opts->is_object()) {
    parse_common_sampling_fields(*opts, out);
    if (const auto* np = opts->find("num_predict"); np && np->is_number()) {
      const int64_t v = np->as_int64(out.max_tokens);
      if (v > 0) out.max_tokens = static_cast<int>(std::min<int64_t>(v, 1048576));
    }
    parse_stop_field(opts->find("stop"), out.stop_sequences);
  }
  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      const JsonValue* fn = (t.find("function") && t.find("function")->is_object()) ? t.find("function") : &t;
      const auto* nm = fn->find("name");
      if (!nm || !nm->is_string() || nm->str.empty()) continue;
      ToolDef td;
      td.name = nm->str;
      if (const auto* d = fn->find("description"); d && d->is_string()) td.description = d->str;
      if (const auto* p = fn->find("parameters"); p && p->is_object()) td.parameters = *p;
      else td.parameters.kind = JsonValue::Kind::Object;
      out.tools.push_back(std::move(td));
    }
  }
}

}  // namespace

bool parse_ollama_chat_request(const JsonValue& body,
                               int default_max_tokens,
                               CanonicalChatInput& out,
                               std::string& err_out) {
  out = CanonicalChatInput{};
  out.max_tokens = default_max_tokens;
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  parse_ollama_options(body, out);
  const auto* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    err_out = "messages must be a non-empty array";
    return false;
  }
  for (const auto& m : msgs->arr) {
    if (!m.is_object()) continue;
    ChatMessage cm;
    cm.role = m.find("role") ? m.find("role")->as_string("user") : "user";
    cm.content = m.find("content") ? m.find("content")->as_string() : "";
    if (const auto* th = m.find("thinking"); th && th->is_string()) cm.reasoning_content = th->str;
    if (const auto* tn = m.find("tool_name"); tn && tn->is_string() && !tn->str.empty()) {
      cm.name = tn->str;
    } else if (const auto* nm = m.find("name"); nm && nm->is_string() && !nm->str.empty()) {
      cm.name = nm->str;
    }
    if (const auto* tcid = m.find("tool_call_id"); tcid && tcid->is_string() && !tcid->str.empty()) {
      cm.tool_call_id = tcid->str;
    } else if (const auto* cid = m.find("call_id"); cid && cid->is_string() && !cid->str.empty()) {
      cm.tool_call_id = cid->str;
    }
    if (cm.role == "tool" && cm.name.empty() && !cm.tool_call_id.empty()) {
      for (auto it = out.messages.rbegin(); it != out.messages.rend(); ++it) {
        if (it->role != "assistant") continue;
        for (const auto& prev_tc : it->tool_calls) {
          if (prev_tc.id == cm.tool_call_id && !prev_tc.name.empty()) {
            cm.name = prev_tc.name;
            break;
          }
        }
        if (!cm.name.empty()) break;
      }
    }
    if (const auto* imgs = m.find("images"); imgs && imgs->is_array()) {
      for (const auto& im : imgs->arr) {
        if (!im.is_string() || im.str.empty()) continue;
        const std::string src = im.str.starts_with("data:") ? im.str : ("data:image/png;base64," + im.str);
        cm.images.push_back(src);
        cm.content += kImagePlaceholderSentinel;
      }
    }
    if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
      for (size_t i = 0; i < tcs->arr.size(); ++i) {
        const auto& tc_v = tcs->arr[i];
        const JsonValue* fn = (tc_v.find("function") && tc_v.find("function")->is_object()) ? tc_v.find("function") : &tc_v;
        if (!fn || !fn->find("name")) continue;
        ToolCall tc;
        tc.id = tc_v.find("id") ? tc_v.find("id")->as_string("call_" + std::to_string(i)) : ("call_" + std::to_string(i));
        tc.name = fn->find("name")->as_string();
        tc.arguments = fn->find("arguments")
                           ? (fn->find("arguments")->is_string() ? fn->find("arguments")->str : fn->find("arguments")->dump())
                           : "{}";
        cm.tool_calls.push_back(std::move(tc));
      }
    }
    out.messages.push_back(std::move(cm));
  }
  return !out.messages.empty();
}

bool parse_ollama_generate_request(const JsonValue& body,
                                   int default_max_tokens,
                                   CanonicalChatInput& out,
                                   std::string& err_out) {
  out = CanonicalChatInput{};
  out.max_tokens = default_max_tokens;
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  parse_ollama_options(body, out);
  if (const auto* sys = body.find("system"); sys && sys->is_string() && !sys->str.empty()) {
    ChatMessage sm;
    sm.role = "system";
    sm.content = sys->str;
    out.messages.push_back(std::move(sm));
  }
  const auto* pr = body.find("prompt");
  if (!pr || !pr->is_string()) {
    err_out = "prompt string is required";
    return false;
  }
  ChatMessage um;
  um.role = "user";
  um.content = pr->str;
  if (const auto* imgs = body.find("images"); imgs && imgs->is_array()) {
    for (const auto& im : imgs->arr) {
      if (!im.is_string() || im.str.empty()) continue;
      const std::string src = im.str.starts_with("data:") ? im.str : ("data:image/png;base64," + im.str);
      um.images.push_back(src);
      um.content += kImagePlaceholderSentinel;
    }
  }
  out.messages.push_back(std::move(um));
  return true;
}

std::string format_ollama_chat_chunk_ndjson(std::string_view model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            const std::vector<ToolCall>& tool_calls,
                                            bool done,
                                            const CanonicalChatOutcome* final_outcome) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  jw.key("content").value(content_delta);
  if (!thinking_delta.empty()) jw.key("thinking").value(thinking_delta);
  const auto effective_tcs =
      (final_outcome && !final_outcome->parallel_tool_calls)
          ? apply_parallel_tool_call_limit(tool_calls, false)
          : tool_calls;
  if (!effective_tcs.empty()) {
    jw.key("tool_calls").begin_array();
    for (const auto& tc : effective_tcs) {
      jw.begin_object();
      jw.key("function").begin_object();
      jw.key("name").value(tc.name);
      jw.key("arguments");
      write_raw_json_or_empty_obj(jw, tc.arguments);
      jw.end_object();
      jw.end_object();
    }
    jw.end_array();
  }
  jw.end_object();
  jw.key("done").value(done);
  if (done && final_outcome) {
    jw.key("done_reason").value(final_outcome->stop_reason == "length" ? "length" : "stop");
    const int64_t pf_ns = static_cast<int64_t>(final_outcome->prefill_ms * 1e6);
    const int64_t gen_ns = static_cast<int64_t>(final_outcome->gen_ms * 1e6);
    jw.key("total_duration").value(pf_ns + gen_ns);
    jw.key("prompt_eval_count").value(final_outcome->prompt_tokens);
    jw.key("prompt_eval_duration").value(pf_ns);
    jw.key("eval_count").value(final_outcome->completion_tokens);
    jw.key("eval_duration").value(gen_ns);
  }
  jw.end_object();
  return jw.str() + "\n";
}

std::string format_ollama_generate_chunk_ndjson(std::string_view model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatOutcome* final_outcome) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("response").value(response_delta);
  if (!thinking_delta.empty()) jw.key("thinking").value(thinking_delta);
  jw.key("done").value(done);
  if (done && final_outcome) {
    jw.key("done_reason").value(final_outcome->stop_reason == "length" ? "length" : "stop");
    const int64_t pf_ns = static_cast<int64_t>(final_outcome->prefill_ms * 1e6);
    const int64_t gen_ns = static_cast<int64_t>(final_outcome->gen_ms * 1e6);
    jw.key("total_duration").value(pf_ns + gen_ns);
    jw.key("prompt_eval_count").value(final_outcome->prompt_tokens);
    jw.key("prompt_eval_duration").value(pf_ns);
    jw.key("eval_count").value(final_outcome->completion_tokens);
    jw.key("eval_duration").value(gen_ns);
  }
  jw.end_object();
  return jw.str() + "\n";
}

std::string format_ollama_tags_json(const std::vector<ModelCatalogInfo>& models) {
  const std::string now = iso8601_utc_now();
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("models").begin_array();
  for (const auto& m : models) {
    jw.begin_object();
    jw.key("name").value(m.id);
    jw.key("model").value(m.id);
    jw.key("modified_at").value(now);
    jw.key("size").value(static_cast<int64_t>(m.size_bytes));
    jw.key("details").begin_object();
    jw.key("format").value("gguf");
    jw.key("family").value(m.family.empty() ? "dense" : m.family);
    jw.key("quantization_level").value(m.quant.empty() ? "FITQ" : m.quant);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
  return jw.str();
}

std::string format_ollama_ps_json(const std::vector<ModelCatalogInfo>& models) {
  const std::string now = iso8601_utc_now();
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("models").begin_array();
  for (const auto& m : models) {
    if (!m.loaded) continue;
    jw.begin_object();
    jw.key("name").value(m.id);
    jw.key("model").value(m.id);
    jw.key("size").value(static_cast<int64_t>(m.size_bytes));
    jw.key("size_vram").value(static_cast<int64_t>(m.vram_bytes > 0 ? m.vram_bytes : m.size_bytes));
    jw.key("context_length").value(m.context_length);
    jw.key("expires_at").value(now);
    jw.key("details").begin_object();
    jw.key("format").value("gguf");
    jw.key("family").value(m.family.empty() ? "dense" : m.family);
    jw.key("quantization_level").value(m.quant.empty() ? "FITQ" : m.quant);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
  return jw.str();
}

std::string format_ollama_show_json(const ModelCatalogInfo& m) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("details").begin_object();
  jw.key("format").value("gguf");
  jw.key("family").value(m.family.empty() ? "dense" : m.family);
  jw.key("quantization_level").value(m.quant.empty() ? "FITQ" : m.quant);
  jw.end_object();
  jw.key("model_info").begin_object();
  jw.key("general.architecture").value(m.family.empty() ? "dense" : m.family);
  jw.key("context_length").value(m.context_length);
  jw.end_object();
  jw.key("capabilities").begin_array();
  jw.value("completion");
  if (m.has_tools) jw.value("tools");
  if (m.has_vision) jw.value("vision");
  if (m.has_thinking) jw.value("thinking");
  jw.end_array();
  jw.end_object();
  return jw.str();
}

}  // namespace axd::server
