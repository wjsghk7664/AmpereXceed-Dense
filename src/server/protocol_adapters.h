#pragma once
// Native Multi-Protocol API Adapters for AmpereXceed-Dense (`axd serve`):
//   1. Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) — zero-proxy Claude Code & SDK support
//   2. OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`) — Codex CLI & agentic `previous_response_id` support
//   3. Ollama Compatibility API (`/api/tags`, `/api/show`, `/api/ps`, `/api/version`, `/api/chat`, `/api/generate`)
//
// Pure C++20 host module (compiled in `axdhost`, zero external deps, 100% unit-testable without CUDA).
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "server/openai_server.h"

namespace axd::server {

// Canonical inference request produced by Anthropic, OpenAI Responses, and Ollama adapters.
struct CanonicalChatInput {
  std::string requested_model;
  std::vector<ChatMessage> messages;         // Effective prompt messages for this turn (includes per-request `instructions`)
  std::vector<ChatMessage> stored_messages;  // Conversation history to persist for `previous_response_id` (excludes ephemeral `instructions`)
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;
  bool parallel_tool_calls = true;
  std::string response_schema_json;

  int max_tokens = 0;  // 0 -> caller fills default
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  uint64_t seed = 42;
  bool has_seed = false;
  std::vector<std::string> stop_sequences;

  std::string reasoning_effort;  // "", "auto", "none", "low", "medium", "high"
  bool has_explicit_thinking = false;
  bool explicit_thinking = false;
  bool stream = false;
  bool store_response = true;
  std::string previous_response_id;
};

struct ResponseOutputItem {
  enum class Kind : uint8_t { Reasoning = 0, Message = 1, FunctionCall = 2 };
  Kind kind = Kind::Message;
  std::string id;
  std::string text;
  ToolCall tool_call;
};

struct CanonicalChatOutcome {
  std::string id;
  std::string model;
  int64_t created_unix = 0;
  std::string content;
  std::string reasoning;
  std::vector<ToolCall> tool_calls;
  std::vector<ResponseOutputItem> response_items;  // Optional ordered Responses API output items (`Text A -> Tool -> Text B`)
  bool parallel_tool_calls = true;                 // When false, emit at most 1 tool call across all protocol formatters
  bool hit_max_tokens = false;                     // True whenever token budget was exhausted (even if earlier tool calls were emitted)
  std::string stop_reason;  // "stop", "length", "stop_sequence", "tool_calls"
  std::string matched_stop_seq;
  int prompt_tokens = 0;
  int cached_prompt_tokens = 0;
  int completion_tokens = 0;
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
};

struct FinishReasonDerivation {
  std::string stop_reason;
  bool hit_max_tokens = false;
};

// Derives canonical `stop_reason` + `hit_max_tokens` from actual generation termination flags so:
// 1) Intentional live callback stop on single tool (`stopped_on_single_tool == true`) counts as clean `"tool_calls"`.
// 2) Exhausting `max_output_tokens` AFTER an earlier tool call (or post-generation fallback parse) is NEVER masked!
FinishReasonDerivation derive_canonical_finish_reason(bool has_tool_calls,
                                                      bool hit_stop_sequence,
                                                      bool hit_stop_token,
                                                      bool stopped_on_single_tool = false);

// Filters & caps a chunk of parsed tool calls using `existing_count + accepted.size()` for both the
// single-tool cap (`parallel_tool_calls == false`) and sequential fallback call IDs (`<id_prefix><seq>`).
std::vector<ToolCall> accept_chunk_tool_calls(
    const std::vector<ToolCall>& incoming,
    size_t existing_count,
    bool parallel_tool_calls,
    std::string_view id_prefix,
    const std::function<bool(const std::string&)>& is_permitted = {});

// Enforces `parallel_tool_calls` policy on a list of parsed tool calls (at most 1 when false).
std::vector<ToolCall> apply_parallel_tool_call_limit(const std::vector<ToolCall>& calls, bool parallel_tool_calls);

// Bounded thread-safe LRU store for OpenAI Responses API `previous_response_id` chaining + `GET/DELETE`.
struct StoredResponseRecord {
  std::string response_id;
  std::string model;
  std::vector<ChatMessage> conversation;  // Full message history including assistant output
  std::string response_json;
};

class ResponseStateStore {
 public:
  static constexpr size_t kMaxEntries = 256;

  bool get(const std::string& id, StoredResponseRecord& out) const;
  void put(StoredResponseRecord rec);
  bool erase(const std::string& id);

 private:
  mutable std::mutex mu_;
  std::deque<std::string> order_;
  std::unordered_map<std::string, StoredResponseRecord> map_;
};

// --- 1. Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) ---
bool parse_anthropic_messages_request(const JsonValue& body,
                                      int default_max_tokens,
                                      CanonicalChatInput& out,
                                      std::string& err_out);

std::string format_anthropic_message_response(const CanonicalChatOutcome& o);

class AnthropicSseFormatter {
 public:
  AnthropicSseFormatter(std::string msg_id,
                        std::string model,
                        int input_tokens,
                        int cached_input_tokens,
                        bool parallel_tool_calls = true);

  std::string emit_start();
  std::string emit_thinking_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  std::string emit_finish(std::string_view canonical_stop_reason,
                          int output_tokens,
                          std::string_view matched_stop_seq = "");

 private:
  std::string close_active_block();

  std::string msg_id_;
  std::string model_;
  int input_tokens_ = 0;
  int cached_input_tokens_ = 0;
  bool parallel_tool_calls_ = true;
  int emitted_tool_calls_ = 0;
  int next_block_idx_ = 0;
  int active_block_idx_ = -1;
  enum class BlockKind : uint8_t { None, Thinking, Text } active_kind_ = BlockKind::None;
  bool started_ = false;
  bool finished_ = false;
};

// --- 2. OpenAI Responses API (`/v1/responses`) ---
bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore& store,
                                    int default_max_tokens,
                                    CanonicalChatInput& out,
                                    int& err_http_code,
                                    std::string& err_out);

// Builds the conversation history stored in `ResponseStateStore` for `previous_response_id` chaining:
// preserves explicit `system`/`developer` items from `input` while excluding ephemeral per-request `instructions`.
std::vector<ChatMessage> build_responses_stored_conversation(const CanonicalChatInput& cin,
                                                             const CanonicalChatOutcome& outcome);

std::string format_openai_response_object(const CanonicalChatOutcome& o);

class ResponsesSseFormatter {
 public:
  ResponsesSseFormatter(std::string resp_id,
                        std::string model,
                        int64_t created_unix,
                        bool parallel_tool_calls = true);

  std::string emit_start();
  std::string emit_reasoning_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  std::string emit_completed(const CanonicalChatOutcome& final_outcome);

  const std::vector<ResponseOutputItem>& items() const { return items_; }

 private:
  std::string close_reasoning_if_open();
  std::string close_text_if_open();

  std::string resp_id_;
  std::string model_;
  int64_t created_unix_ = 0;
  bool parallel_tool_calls_ = true;
  int seq_ = 0;
  int next_reasoning_seq_ = 0;
  int next_message_seq_ = 0;
  int next_tool_call_idx_ = 0;
  int active_reasoning_idx_ = -1;
  int active_message_idx_ = -1;
  std::vector<ResponseOutputItem> items_;
  bool started_ = false;
};

// --- 3. Ollama Compatibility API (`/api/tags`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate`) ---
// `ModelCatalogInfo` is declared in `server/openai_server.h`.

bool parse_ollama_chat_request(const JsonValue& body,
                               int default_max_tokens,
                               CanonicalChatInput& out,
                               std::string& err_out);

bool parse_ollama_generate_request(const JsonValue& body,
                                   int default_max_tokens,
                                   CanonicalChatInput& out,
                                   std::string& err_out);

std::string format_ollama_chat_chunk_ndjson(std::string_view model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            const std::vector<ToolCall>& tool_calls,
                                            bool done,
                                            const CanonicalChatOutcome* final_outcome = nullptr);

std::string format_ollama_generate_chunk_ndjson(std::string_view model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatOutcome* final_outcome = nullptr);

std::string format_ollama_tags_json(const std::vector<ModelCatalogInfo>& models);
std::string format_ollama_ps_json(const std::vector<ModelCatalogInfo>& models);
std::string format_ollama_show_json(const ModelCatalogInfo& m);

}  // namespace axd::server
