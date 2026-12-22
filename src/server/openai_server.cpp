#include "server/openai_server.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"
#include "platform/platform.h"

#if defined(AXD_HAVE_CUDA)
#include "server/protocol_adapters.h"
#include "server/webui_html.h"
#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#endif

namespace axd::server {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string ascii_upper(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::string replace_all(std::string_view src, std::string_view from, std::string_view to) {
  if (from.empty()) return std::string(src);
  std::string out;
  out.reserve(src.size());
  size_t pos = 0;
  while (pos < src.size()) {
    const size_t found = src.find(from, pos);
    if (found == std::string_view::npos) {
      out.append(src.substr(pos));
      break;
    }
    out.append(src.substr(pos, found - pos));
    out.append(to);
    pos = found + from.size();
  }
  return out;
}

class JsonDomParser {
 public:
  explicit JsonDomParser(std::string_view s) : s_(s) {}

  JsonValue parse_root() {
    skip_ws();
    if (pos_ >= s_.size()) throw std::runtime_error("Empty JSON payload");
    JsonValue v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Trailing characters after JSON root at byte " + std::to_string(pos_));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape in JSON");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
      else throw std::runtime_error("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  std::string parse_string_raw() {
    if (peek() != '"') throw std::runtime_error("Expected '\"' at byte " + std::to_string(pos_));
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<uint8_t>(c) < 0x20u) {
        throw std::runtime_error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape sequence in JSON string");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              const size_t saved = pos_;
              pos_ += 2;
              const uint32_t lo = parse_hex4();
              if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                pos_ = saved;
                cp = 0xFFFDu;
              }
            } else {
              cp = 0xFFFDu;
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
          }
          append_utf8_cp(out, cp);
          break;
        }
        default:
          throw std::runtime_error("Invalid JSON string escape");
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      throw std::runtime_error("Invalid JSON number at byte " + std::to_string(start));
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid fractional number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid exponent in JSON number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    const std::string tok(s_.substr(start, pos_ - start));
    JsonValue v;
    v.kind = JsonValue::Kind::Number;
    errno = 0;
    char* endd = nullptr;
    const double dv = std::strtod(tok.c_str(), &endd);
    if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') {
      throw std::runtime_error("JSON number out of range at byte " + std::to_string(start));
    }
    v.num = dv;
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (errno == 0 && endp && *endp == '\0') {
        v.is_int = true;
        v.i64 = static_cast<int64_t>(iv);
      }
    }
    return v;
  }

  JsonValue parse_value(int depth) {
    if (depth > 128) throw std::runtime_error("JSON nesting depth exceeds 128");
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.kind = JsonValue::Kind::String;
      v.str = parse_string_raw();
      return v;
    }
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Object;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_string_raw();
        skip_ws();
        if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
        ++pos_;
        JsonValue val = parse_value(depth + 1);
        v.obj.emplace_back(std::move(k), std::move(val));
        skip_ws();
        const char sep = peek();
        if (sep == '}') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        ++pos_;
      }
      return v;
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Array;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr.push_back(parse_value(depth + 1));
        skip_ws();
        const char sep = peek();
        if (sep == ']') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        ++pos_;
      }
      return v;
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) != "true") throw std::runtime_error("Invalid token (expected true)");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) != "false") throw std::runtime_error("Invalid token (expected false)");
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      if (s_.substr(pos_, 4) != "null") throw std::runtime_error("Invalid token (expected null)");
      pos_ += 4;
      return JsonValue{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    throw std::runtime_error("Unexpected character in JSON at byte " + std::to_string(pos_));
  }

  std::string_view s_;
  size_t pos_ = 0;
};

void dump_json_impl(const JsonValue& v, std::string& out) {
  switch (v.kind) {
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Number: {
      char buf[64];
      if (v.is_int) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.i64));
      } else if (std::isfinite(v.num)) {
        std::snprintf(buf, sizeof(buf), "%.15g", v.num);
      } else {
        std::snprintf(buf, sizeof(buf), "null");
      }
      out += buf;
      break;
    }
    case JsonValue::Kind::String:
      out.push_back('"');
      out += vx::json_escape(v.str);
      out.push_back('"');
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_json_impl(v.arr[i], out);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += vx::json_escape(v.obj[i].first);
        out += "\":";
        dump_json_impl(v.obj[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

std::string json_quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  out += vx::json_escape(s);
  out.push_back('"');
  return out;
}

std::string escape_muse_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += "<|patch|>";
      i += slen - 1;
    } else if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
      out += "< |";
      ++i;
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<image>") {
      out += "< image>";
      i += 6;
    } else if (i + 7 <= s.size() && s.substr(i, 7) == "<video>") {
      out += "< video>";
      i += 6;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string escape_muse_header(std::string_view s) {
  std::string out = escape_muse_text(s);
  for (char& c : out) {
    if (c == '\r' || c == '\n') c = ' ';
  }
  return out;
}

std::string escape_muse_attr(std::string_view s) {
  std::string h = escape_muse_header(s);
  std::string out;
  out.reserve(h.size() + 8);
  for (char c : h) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string unescape_xml_attr(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '&') {
      if (s.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 4; continue; }
      if (s.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 5; continue; }
      if (s.substr(i).starts_with("&#39;")) { out.push_back('\''); i += 4; continue; }
      if (s.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 5; continue; }
      if (s.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 3; continue; }
      if (s.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 3; continue; }
    }
    out.push_back(s[i]);
  }
  return out;
}

std::string render_muse_fn_line(const ToolDef& fn) {
  std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  if (fn.defer_loading) {
    std::string desc = fn.description;
    if (!desc.empty()) desc.push_back(' ');
    desc += "[deferred: use tool_search to load full schema]";
    return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
           ", \"description\": " + escape_muse_text(json_quote(desc)) +
           ", \"defer_loading\": true}";
  }
  std::string p_str;
  if (!fn.parameters.is_object() || fn.parameters.obj.empty()) {
    p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else {
    JsonValue pcopy = fn.parameters;
    if (!pcopy.find("additionalProperties")) {
      JsonValue f;
      f.kind = JsonValue::Kind::Bool;
      f.b = false;
      pcopy.obj.emplace_back("additionalProperties", std::move(f));
    }
    p_str = pcopy.dump();
  }
  return "\n{\"name\": " + escape_muse_text(json_quote(full_name)) +
         ", \"description\": " + escape_muse_text(json_quote(fn.description)) +
         ", \"parameters\": " + escape_muse_text(p_str) + "}";
}

std::string render_muse_tool_defs(const std::vector<ToolDef>& tools, bool parallel_tool_calls) {
  std::string out;
  out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
  out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
  out += "<atem:function_calls>\n"
         "<atem:invoke name=\"$FUNCTION_NAME\">\n"
         "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
         "...\n"
         "</atem:invoke>\n"
         "</atem:function_calls>\n\n";
  out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
         "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
  out += "Here are the functions available in JSONSchema format:\n";

  std::string meta;
  std::string fns;
  bool has_loose = false;
  std::vector<std::string> emitted_ns;
  for (const auto& t : tools) {
    if (!t.namespace_name.empty()) {
      if (std::find(emitted_ns.begin(), emitted_ns.end(), t.namespace_name) == emitted_ns.end()) {
        emitted_ns.push_back(t.namespace_name);
        meta += "\n{\"name\": " + escape_muse_text(json_quote(t.namespace_name)) + ", \"description\": \"\"}";
      }
    } else if (!has_loose) {
      has_loose = true;
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
    }
    fns += render_muse_fn_line(t);
  }
  out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
  out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
  out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
  out += "to=example_tool_name_1.example_function_name_1\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "to=example_tool_name_2.example_function_name_2\n\n";
  out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "Tool Use Constraints:\n";
  if (parallel_tool_calls) {
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
  } else {
    out += "You can only invoke one tool call per assistant turn.";
  }
  return out;
}

std::string render_muse_valid_recipients(const std::vector<ToolDef>& tools) {
  std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
  std::string out;
  out += "Use the appropriate recipient for each message:\n\n";
  out += "- \"self\": private reasoning and tool planning.\n";
  out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
  if (!tools.empty()) {
    std::vector<std::string> tool_names;
    std::string first_loose;
    for (const auto& t : tools) {
      if (!t.namespace_name.empty()) {
        const std::string ns_pat = t.namespace_name + ".*";
        if (std::find(tool_names.begin(), tool_names.end(), ns_pat) == tool_names.end()) {
          tool_names.push_back(ns_pat);
        }
      } else if (first_loose.empty()) {
        first_loose = t.name;
        tool_names.push_back("[func_name] (e.g., " + first_loose + ")");
      }
    }
    std::sort(tool_names.begin(), tool_names.end());
    for (const auto& tn : tool_names) {
      recipients.push_back("\"" + escape_muse_header(tn) + "\"");
    }
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  }
  recipients.push_back("\"user\"");
  out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
  out += "# Valid recipients: ";
  for (size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) out += ", ";
    out += recipients[i];
  }
  out.push_back('.');
  return out;
}

std::string render_muse_atem_call(const ToolCall& tc) {
  std::string out;
  out += "<atem:function_calls>\n<atem:invoke name=\"";
  out += escape_muse_attr(tc.name);
  out += "\">\n";
  if (!tc.arguments.empty()) {
    try {
      const JsonValue args = JsonValue::parse(tc.arguments);
      if (args.is_object()) {
        for (const auto& [k, v] : args.obj) {
          out += "<atem:parameter name=\"";
          out += escape_muse_attr(k);
          out += "\">";
          if (v.is_bool()) {
            out += v.b ? "true" : "false";
          } else if (v.is_null()) {
            out += "null";
          } else if (v.is_object() || v.is_array()) {
            out += escape_muse_text(v.dump());
          } else if (v.is_string()) {
            out += escape_muse_text(v.str);
          } else {
            out += escape_muse_text(v.dump());
          }
          out += "</atem:parameter>\n";
        }
      }
    } catch (...) {
      // Malformed historical arguments: omit parameters rather than crashing the request.
    }
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

bool parse_strict_json_number_sv(std::string_view sv, JsonValue& out) {
  if (sv.empty()) return false;
  size_t i = 0;
  if (sv[i] == '-') ++i;
  if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
  if (sv[i] == '0') {
    ++i;
    if (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) return false;  // reject leading zero like "01234"
  } else {
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  bool is_float = false;
  if (i < sv.size() && sv[i] == '.') {
    is_float = true;
    ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
    is_float = true;
    ++i;
    if (i < sv.size() && (sv[i] == '+' || sv[i] == '-')) ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) ++i;
  }
  if (i != sv.size()) return false;
  const std::string s(sv);
  errno = 0;
  char* endd = nullptr;
  const double dv = std::strtod(s.c_str(), &endd);
  if (errno == ERANGE || !std::isfinite(dv) || !endd || *endd != '\0') return false;
  out = JsonValue{};
  out.kind = JsonValue::Kind::Number;
  out.num = dv;
  if (!is_float) {
    errno = 0;
    char* endp = nullptr;
    const long long iv = std::strtoll(s.c_str(), &endp, 10);
    if (errno == 0 && endp && *endp == '\0') {
      out.is_int = true;
      out.i64 = static_cast<int64_t>(iv);
    }
  }
  return true;
}

JsonValue coerce_atem_param_value(std::string_view raw_val, const JsonValue* prop_schema) {
  const std::string_view tr = trim_sv(raw_val);
  auto make_str = [&](std::string_view s) {
    JsonValue v;
    v.kind = JsonValue::Kind::String;
    v.str.assign(s);
    return v;
  };

  // Inspect declared schema types (supports `"type": "integer"` and `"type": ["integer", "null"]`).
  bool allows_str = false, allows_int = false, allows_num = false, allows_bool = false;
  bool allows_null = false, allows_arr = false, allows_obj = false, has_typed_schema = false;
  auto mark_type = [&](std::string_view t) {
    if (t == "string") { allows_str = true; has_typed_schema = true; }
    else if (t == "integer") { allows_int = true; has_typed_schema = true; }
    else if (t == "number") { allows_num = true; has_typed_schema = true; }
    else if (t == "boolean") { allows_bool = true; has_typed_schema = true; }
    else if (t == "null") { allows_null = true; has_typed_schema = true; }
    else if (t == "array") { allows_arr = true; has_typed_schema = true; }
    else if (t == "object") { allows_obj = true; has_typed_schema = true; }
  };
  if (prop_schema && prop_schema->is_object()) {
    if (const JsonValue* tv = prop_schema->find("type")) {
      if (tv->is_string()) {
        mark_type(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (elem.is_string()) mark_type(elem.str);
        }
      }
    }
    const JsonValue* un = prop_schema->find("anyOf");
    if (!un) un = prop_schema->find("oneOf");
    if (un && un->is_array()) {
      for (const auto& br : un->arr) {
        if (br.is_object()) {
          if (const JsonValue* btv = br.find("type"); btv && btv->is_string()) mark_type(btv->str);
        }
      }
    }
  }

  if (has_typed_schema) {
    if (allows_str && !allows_int && !allows_num && !allows_bool && !allows_null && !allows_arr && !allows_obj) {
      return make_str(raw_val);
    }
    if (allows_null && tr == "null") {
      return JsonValue{};
    }
    if (allows_bool && (tr == "true" || tr == "false")) {
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = (tr == "true");
      return v;
    }
    if ((allows_int || allows_num)) {
      JsonValue nv;
      if (parse_strict_json_number_sv(tr, nv)) {
        if (allows_num || nv.is_int) return nv;
      }
    }
    if (allows_arr || allows_obj) {
      try {
        JsonValue pv = JsonValue::parse(tr);
        if ((allows_arr && pv.is_array()) || (allows_obj && pv.is_object())) {
          return pv;
        }
      } catch (...) {}
    }
    return make_str(raw_val);
  }

  // Unspecified schema: infer JSON native scalars/containers cleanly while keeping leading-zero strings intact.
  if (tr == "true" || tr == "false") {
    JsonValue v;
    v.kind = JsonValue::Kind::Bool;
    v.b = (tr == "true");
    return v;
  }
  if (tr == "null") {
    return JsonValue{};
  }
  if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
    try {
      return JsonValue::parse(tr);
    } catch (...) {}
  }
  JsonValue nv;
  if (parse_strict_json_number_sv(tr, nv)) {
    return nv;
  }
  return make_str(raw_val);
}

const ToolDef* find_tool_def(const std::vector<ToolDef>& tools, std::string_view name) {
  for (const auto& t : tools) {
    if (t.namespace_name.empty()) {
      if (t.name == name) return &t;
    } else {
      if ((t.namespace_name + "." + t.name) == name || t.name == name) return &t;
    }
  }
  return nullptr;
}

bool is_tool_call_permitted(std::string_view name,
                            const std::vector<ToolDef>& tools,
                            bool tools_enabled,
                            ToolChoiceMode tool_choice,
                            std::string_view forced_tool_name) {
  if (!tools_enabled || tool_choice == ToolChoiceMode::None) return false;
  if (!tools.empty() && find_tool_def(tools, name) == nullptr) return false;
  if (tool_choice == ToolChoiceMode::Named && !forced_tool_name.empty() && name != forced_tool_name) {
    return false;
  }
  return true;
}

bool extract_attr_value(std::string_view tag_attrs, std::string_view attr_name, std::string& out_val) {
  size_t pos = 0;
  while (pos < tag_attrs.size()) {
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const size_t name_start = pos;
    while (pos < tag_attrs.size() && tag_attrs[pos] != '=' && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    const std::string_view cur_name = tag_attrs.substr(name_start, pos - name_start);
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size() || tag_attrs[pos] != '=') {
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      continue;
    }
    ++pos;
    while (pos < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
    if (pos >= tag_attrs.size()) break;
    std::string_view val_sv;
    if (tag_attrs[pos] == '"' || tag_attrs[pos] == '\'') {
      const char q = tag_attrs[pos++];
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && tag_attrs[pos] != q) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
      if (pos < tag_attrs.size()) ++pos;
    } else {
      const size_t vstart = pos;
      while (pos < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) ++pos;
      val_sv = tag_attrs.substr(vstart, pos - vstart);
    }
    if (cur_name == attr_name) {
      out_val = unescape_xml_attr(val_sv);
      return true;
    }
  }
  return false;
}

std::string resolve_tool_name_from_history(const ChatMessage& m, const std::vector<ChatMessage>& messages) {
  if (!m.name.empty()) return m.name;
  if (!m.tool_call_id.empty()) {
    for (const auto& prev : messages) {
      for (const auto& tc : prev.tool_calls) {
        if (tc.id == m.tool_call_id && !tc.name.empty()) return tc.name;
      }
    }
    return m.tool_call_id;
  }
  return "tool";
}

std::string render_gemma4_text(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  static constexpr std::string_view kImgTok = "<|image|>";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      out += kImgTok;
      i += slen - 1;
    } else if (i + kImgTok.size() <= s.size() && s.substr(i, kImgTok.size()) == kImgTok) {
      out += "< |image|>";
      i += kImgTok.size() - 1;
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

std::string strip_gemma4_thinking(std::string_view text) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  std::string out;
  out.reserve(text.size());
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t open_pos = text.find(kChanOpen, pos);
    if (open_pos == std::string_view::npos) {
      out.append(text.substr(pos));
      break;
    }
    out.append(text.substr(pos, open_pos - pos));
    const size_t close_pos = text.find(kChanClose, open_pos + kChanOpen.size());
    if (close_pos == std::string_view::npos) {
      break;
    }
    pos = close_pos + kChanClose.size();
  }
  return std::string(trim_sv(out));
}

std::vector<size_t> sorted_obj_indices(const JsonValue& obj) {
  std::vector<size_t> idx(obj.obj.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    return obj.obj[a].first < obj.obj[b].first;
  });
  return idx;
}

void format_gemma4_argument_impl(const JsonValue& v, bool escape_keys, std::string& out, int depth) {
  if (depth > 128) {
    out += "null";
    return;
  }
  switch (v.kind) {
    case JsonValue::Kind::String:
      out += "<|\"|>";
      out += v.str;
      out += "<|\"|>";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Number:
      out += v.dump();
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        format_gemma4_argument_impl(v.arr[i], escape_keys, out, depth + 1);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object: {
      out.push_back('{');
      const auto order = sorted_obj_indices(v);
      for (size_t i = 0; i < order.size(); ++i) {
        const auto& kv = v.obj[order[i]];
        if (i > 0) out.push_back(',');
        if (escape_keys) {
          out += "<|\"|>";
          out += kv.first;
          out += "<|\"|>";
        } else {
          out += kv.first;
        }
        out.push_back(':');
        format_gemma4_argument_impl(kv.second, escape_keys, out, depth + 1);
      }
      out.push_back('}');
      break;
    }
  }
}

std::string format_gemma4_argument(const JsonValue& v, bool escape_keys = true) {
  std::string out;
  format_gemma4_argument_impl(v, escape_keys, out, 0);
  return out;
}

void format_gemma4_parameters_impl(const JsonValue& properties, bool filter_keys, std::string& out, int depth) {
  if (!properties.is_object() || depth > 64) return;
  const auto order = sorted_obj_indices(properties);
  bool found_first = false;
  for (size_t idx : order) {
    const std::string& key = properties.obj[idx].first;
    const JsonValue& val = properties.obj[idx].second;
    if (filter_keys &&
        (key == "description" || key == "type" || key == "properties" || key == "required" || key == "nullable")) {
      continue;
    }
    if (!val.is_object()) continue;
    if (found_first) out.push_back(',');
    found_first = true;
    out += key;
    out += ":{";
    bool add_comma = false;

    if (const JsonValue* desc = val.find("description"); desc && desc->is_string() && !desc->str.empty()) {
      out += "description:<|\"|>" + desc->str + "<|\"|>";
      add_comma = true;
    }

    std::string type_upper;
    bool is_nullable = false;
    if (const JsonValue* nv = val.find("nullable"); nv && nv->is_bool() && nv->b) {
      is_nullable = true;
    }
    if (const JsonValue* tv = val.find("type")) {
      if (tv->is_string() && !tv->str.empty()) {
        type_upper = ascii_upper(tv->str);
      } else if (tv->is_array()) {
        for (const auto& elem : tv->arr) {
          if (!elem.is_string()) continue;
          const std::string u = ascii_upper(elem.str);
          if (u == "NULL") is_nullable = true;
          else if (type_upper.empty()) type_upper = u;
        }
      }
    }

    if (type_upper == "STRING") {
      if (const JsonValue* ev = val.find("enum"); ev && ev->is_array() && !ev->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "enum:" + format_gemma4_argument(*ev, true);
      }
    } else if (type_upper == "ARRAY") {
      if (const JsonValue* iv = val.find("items"); iv && iv->is_object() && !iv->obj.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "items:{";
        const auto iorder = sorted_obj_indices(*iv);
        bool first_item = false;
        for (size_t iidx : iorder) {
          const std::string& ik = iv->obj[iidx].first;
          const JsonValue& ival = iv->obj[iidx].second;
          if (ival.is_null()) continue;
          if (first_item) out.push_back(',');
          first_item = true;
          if (ik == "properties") {
            out += "properties:{";
            if (ival.is_object()) {
              format_gemma4_parameters_impl(ival, false, out, depth + 1);
            }
            out.push_back('}');
          } else if (ik == "required" && ival.is_array()) {
            out += "required:[";
            for (size_t ri = 0; ri < ival.arr.size(); ++ri) {
              if (ri > 0) out.push_back(',');
              out += "<|\"|>" + ival.arr[ri].as_string() + "<|\"|>";
            }
            out.push_back(']');
          } else if (ik == "type") {
            if (ival.is_string()) {
              out += "type:<|\"|>" + ascii_upper(ival.str) + "<|\"|>";
            } else if (ival.is_array()) {
              out += "type:[";
              for (size_t ti = 0; ti < ival.arr.size(); ++ti) {
                if (ti > 0) out.push_back(',');
                out += "<|\"|>" + ascii_upper(ival.arr[ti].as_string()) + "<|\"|>";
              }
              out.push_back(']');
            } else {
              out += "type:" + format_gemma4_argument(ival, true);
            }
          } else {
            out += ik + ":" + format_gemma4_argument(ival, true);
          }
        }
        out.push_back('}');
      }
    }

    if (is_nullable) {
      if (add_comma) out.push_back(',');
      add_comma = true;
      out += "nullable:true";
    }

    if (type_upper == "OBJECT") {
      if (const JsonValue* pv = val.find("properties"); pv && pv->is_object()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(*pv, false, out, depth + 1);
        out.push_back('}');
      } else {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "properties:{";
        format_gemma4_parameters_impl(val, true, out, depth + 1);
        out.push_back('}');
      }
      if (const JsonValue* rv = val.find("required"); rv && rv->is_array() && !rv->arr.empty()) {
        if (add_comma) out.push_back(',');
        add_comma = true;
        out += "required:[";
        for (size_t ri = 0; ri < rv->arr.size(); ++ri) {
          if (ri > 0) out.push_back(',');
          out += "<|\"|>" + rv->arr[ri].as_string() + "<|\"|>";
        }
        out.push_back(']');
      }
    }

    if (!type_upper.empty()) {
      if (add_comma) out.push_back(',');
      out += "type:<|\"|>" + type_upper + "<|\"|>";
    }
    out.push_back('}');
  }
}

std::string format_gemma4_function_declaration(const ToolDef& fn) {
  const std::string full_name = fn.namespace_name.empty() ? fn.name : (fn.namespace_name + "." + fn.name);
  std::string out;
  out += "declaration:" + full_name + "{description:<|\"|>" + fn.description + "<|\"|>";
  if (fn.parameters.is_object() && !fn.parameters.obj.empty()) {
    out += ",parameters:{";
    bool pfirst = false;
    if (const JsonValue* props = fn.parameters.find("properties"); props && props->is_object() && !props->obj.empty()) {
      out += "properties:{";
      format_gemma4_parameters_impl(*props, false, out, 0);
      out.push_back('}');
      pfirst = true;
    }
    if (const JsonValue* req = fn.parameters.find("required"); req && req->is_array() && !req->arr.empty()) {
      if (pfirst) out.push_back(',');
      out += "required:[";
      for (size_t i = 0; i < req->arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += "<|\"|>" + req->arr[i].as_string() + "<|\"|>";
      }
      out.push_back(']');
      pfirst = true;
    }
    std::string ptype = "OBJECT";
    if (const JsonValue* tv = fn.parameters.find("type"); tv && tv->is_string() && !tv->str.empty()) {
      ptype = ascii_upper(tv->str);
    }
    if (pfirst) out.push_back(',');
    out += "type:<|\"|>" + ptype + "<|\"|>}";
  }
  out.push_back('}');
  return "<|tool>" + std::string(trim_sv(out)) + "<tool|>";
}

std::string format_gemma4_tool_call(const ToolCall& tc) {
  std::string out = "<|tool_call>call:" + tc.name + "{";
  if (!tc.arguments.empty()) {
    bool emitted = false;
    try {
      const JsonValue parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted = true;
      }
    } catch (...) {}
    if (!emitted) {
      out += tc.arguments;
    }
  }
  out += "}<tool_call|>";
  return out;
}

std::string format_gemma4_tool_response_block(std::string_view tool_name, std::string_view content) {
  std::string out = "<|tool_response>response:";
  out.append(tool_name);
  out.push_back('{');
  const std::string_view tr = trim_sv(content);
  bool emitted_map = false;
  if (!tr.empty() && tr.front() == '{') {
    try {
      const JsonValue parsed = JsonValue::parse(tr);
      if (parsed.is_object()) {
        const auto order = sorted_obj_indices(parsed);
        for (size_t i = 0; i < order.size(); ++i) {
          if (i > 0) out.push_back(',');
          const auto& kv = parsed.obj[order[i]];
          out += kv.first;
          out.push_back(':');
          format_gemma4_argument_impl(kv.second, /*escape_keys=*/false, out, 0);
        }
        emitted_map = true;
      }
    } catch (...) {}
  }
  if (!emitted_map) {
    out += "value:<|\"|>";
    out.append(content);
    out += "<|\"|>";
  }
  out += "}<tool_response|>";
  return out;
}

bool extract_one_json_tool_call(const JsonValue& obj, ToolCall& out_tc) {
  if (!obj.is_object()) return false;
  const JsonValue* fn = obj.find("function");
  const JsonValue* src = (fn && fn->is_object()) ? fn : &obj;
  const JsonValue* nv = src->find("name");
  if (!nv || !nv->is_string() || nv->str.empty()) return false;
  out_tc = ToolCall{};
  out_tc.name = nv->str;
  const JsonValue* av = src->find("arguments");
  if (!av) av = src->find("parameters");
  if (!av || av->is_null()) {
    out_tc.arguments = "{}";
  } else if (av->is_string()) {
    try {
      const JsonValue parsed = JsonValue::parse(av->str);
      out_tc.arguments = parsed.is_object() ? parsed.dump() : av->str;
    } catch (...) {
      out_tc.arguments = av->str;
    }
  } else {
    out_tc.arguments = av->dump();
  }
  return true;
}

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const {
  if (kind != Kind::Object) return nullptr;
  for (const auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

std::string JsonValue::as_string(std::string_view def) const {
  return (kind == Kind::String) ? str : std::string(def);
}

double JsonValue::as_double(double def) const {
  if (kind == Kind::Number) return is_int ? static_cast<double>(i64) : num;
  return def;
}

int64_t JsonValue::as_int64(int64_t def) const {
  if (kind == Kind::Number) return is_int ? i64 : static_cast<int64_t>(num);
  return def;
}

bool JsonValue::as_bool(bool def) const {
  return (kind == Kind::Bool) ? b : def;
}

std::string JsonValue::dump() const {
  std::string out;
  dump_json_impl(*this, out);
  return out;
}

JsonValue JsonValue::parse(std::string_view src) {
  return JsonDomParser(src).parse_root();
}

bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema) {
  if (has_json_schema) return false;
  std::string last_user;
  for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
    if (it->role == "user") {
      last_user = it->content;
      break;
    }
  }
  if (last_user.empty()) return true;

  const std::string low = ascii_lower(last_user);
  auto has = [&](std::string_view pat) -> bool {
    return low.find(pat) != std::string::npos;
  };

  // Narrow direct raw/structured/no-preamble cues so general coding & Q&A questions still think properly.
  static constexpr std::string_view kDirectCues[] = {
      "output only", "emit only", "return only", "print only", "only the numbers",
      "only python", "only code", "only json", "only a json", "json only",
      "no other text", "no markdown", "no explanation", "without explanation",
      "no comments", "csv only", "yaml only", "sql only", "count from ",
      // Korean direct raw/code/structured/JSON output cues (UTF-8)
      "\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5",                         // 만 출력
      "\xeb\xa7\x8c \xec\x9e\x91\xec\x84\xb1",                         // 만 작성
      "\xeb\xa7\x8c \xeb\xb0\x98\xed\x99\x98",                         // 만 반환
      "\xec\xbd\x94\xeb\x93\x9c\xeb\xa7\x8c",                          // 코드만
      "\xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c",                          // 숫자만
      "\xeb\xb0\xb0\xec\x97\xb4\xeb\xa7\x8c",                          // 배열만
      "\xec\x84\xa4\xeb\xaa\x85 \xec\x97\x86\xec\x9d\xb4",             // 설명 없이
      "\xec\x84\xa4\xeb\xaa\x85\xec\x97\x86\xec\x9d\xb4",              // 설명없이
      "\xeb\xa7\x88\xed\x81\xac\xeb\x8b\xa4\xec\x9a\xb4 \xec\xbd\x94\xeb\x93\x9c \xeb\xb8\x94\xeb\xa1\x9d \xec\x97\x86\xec\x9d\xb4",  // 마크다운 코드 블록 없이
      "\xec\xa0\x88\xeb\x8c\x80 \xec\x93\xb0\xec\xa7\x80",             // 절대 쓰지
  };
  for (std::string_view cue : kDirectCues) {
    if (has(cue)) return false;
  }
  // Korean numeric enumeration ("1부터 200까지 출력/나열/숫자") without catching travel/time questions.
  if (has("\xeb\xb6\x80\xed\x84\xb0 ") && has("\xea\xb9\x8c\xec\xa7\x80") &&
      (has("\xec\xb6\x9c\xeb\xa0\xa5") || has("\xeb\x82\x98\xec\x97\xb4") || has("\xec\x88\xab\xec\x9e\x90"))) {
    return false;
  }
  return true;
}

model::ChatTemplateKind resolve_chat_template(model::Family family, model::ChatTemplateKind hint) {
  if (hint != model::ChatTemplateKind::Auto) return hint;
  switch (family) {
    case model::Family::MuseGlimmer: return model::ChatTemplateKind::MuseGlimmer;
    case model::Family::Gemma4:      return model::ChatTemplateKind::Gemma4;
    case model::Family::Gemma2:
    case model::Family::Gemma3:      return model::ChatTemplateKind::Gemma23;
    case model::Family::Llama:       return model::ChatTemplateKind::Llama3;
    case model::Family::Mistral:     return model::ChatTemplateKind::MistralInst;
    case model::Family::Phi:         return model::ChatTemplateKind::Phi3;
    case model::Family::DeepSeek:    return model::ChatTemplateKind::DeepSeek;
    case model::Family::Qwen:
    case model::Family::GenericDense:
    default:                         return model::ChatTemplateKind::ChatML;
  }
}

std::vector<int32_t> collect_model_extra_eos(const model::DenseModelSpec& spec, const tok::Tokenizer& tok) {
  std::vector<int32_t> out;
  const int32_t muse_eom = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|eom|>") : -1;
  const int32_t muse_start = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|start|>") : -1;
  const int32_t muse_msg = (spec.family == model::Family::MuseGlimmer) ? tok.find_token_id("<|message|>") : -1;
  const int32_t gemma4_chan = (spec.family == model::Family::Gemma4) ? tok.find_token_id("<channel|>") : -1;

  auto add_id = [&](int32_t id) {
    if (id < 0 || id >= tok.vocab_size()) return;
    if (id == muse_eom || id == muse_start || id == muse_msg || id == gemma4_chan) return;
    if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
  };
  auto add_tok = [&](std::string_view s) {
    if (!s.empty()) add_id(tok.find_token_id(s));
  };

  for (int32_t id : spec.extra_eos_token_ids) add_id(id);
  if (!spec.extra_eos_token_str.empty()) add_tok(spec.extra_eos_token_str);

  const auto tpl = resolve_chat_template(spec.family, spec.chat_template_hint);
  switch (tpl) {
    case model::ChatTemplateKind::MuseGlimmer:
      add_tok("<|eot|>");
      break;
    case model::ChatTemplateKind::Gemma4:
      add_tok("<turn|>");
      add_tok("<|tool_response>");
      break;
    case model::ChatTemplateKind::Gemma23:
      add_tok("<end_of_turn>");
      break;
    case model::ChatTemplateKind::Llama3:
      add_tok("<|eot_id|>");
      add_tok("<|eom_id|>");
      add_tok("<|end_of_text|>");
      break;
    case model::ChatTemplateKind::ChatML:
      add_tok("<|im_end|>");
      add_tok("<|endoftext|>");
      break;
    case model::ChatTemplateKind::MistralInst:
      add_tok("</s>");
      add_tok("<|im_end|>");
      break;
    case model::ChatTemplateKind::Phi3:
      add_tok("<|end|>");
      add_tok("<|endoftext|>");
      add_tok("<|im_end|>");
      break;
    case model::ChatTemplateKind::DeepSeek:
      add_tok("<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>");
      add_tok("<|EOT|>");
      add_tok("</s>");
      break;
    case model::ChatTemplateKind::Exaone:
      add_tok("[|endofturn|]");
      break;
    default:
      break;
  }

  // For truly generic models with no explicit template hint, also probe standard exact special stop tokens.
  if (spec.family == model::Family::GenericDense && spec.chat_template_hint == model::ChatTemplateKind::Auto) {
    for (std::string_view s : {"<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>",
                               "<end_of_turn>", "<turn|>", "<|eot|>",
                               "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                               "[|endofturn|]", "</s>"}) {
      add_tok(s);
    }
  }
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatFormatOptions& opts,
                                 MuseInitialChannel* out_muse_channel) {
  std::string out;
  bool enable_thinking = opts.enable_thinking;
  const std::string_view reasoning_effort = opts.reasoning_effort;
  const bool tools_active = (!opts.tools.empty() && opts.tool_choice != ToolChoiceMode::None);
  const model::ChatTemplateKind tpl = resolve_chat_template(family, opts.template_hint);

  if (tpl == model::ChatTemplateKind::MuseGlimmer) {
    size_t idx = 0;
    std::string sys_instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
      sys_instructions = escape_muse_text(messages[0].content);
      sys_instructions = replace_all(sys_instructions, "Reasoning effort", "Reasoning strength");
      sys_instructions = replace_all(sys_instructions, "Reasoning Effort", "Reasoning Strength");
      sys_instructions = replace_all(sys_instructions, "reasoning effort", "reasoning strength");
      sys_instructions = replace_all(sys_instructions, "REASONING EFFORT", "REASONING STRENGTH");
      idx = 1;
    }

    const char* strength = tools_active ? "32" : "8";
    if (reasoning_effort == "xhigh") strength = "512";
    else if (reasoning_effort == "high") strength = "256";
    else if (reasoning_effort == "medium") strength = "32";
    else if (reasoning_effort == "low") strength = "8";
    else if (reasoning_effort == "none" || reasoning_effort == "off") {
      strength = "8";
      enable_thinking = false;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!sys_instructions.empty()) {
      sys_parts.push_back(sys_instructions);
    }
    if (tools_active) {
      sys_parts.push_back(render_muse_tool_defs(opts.tools, opts.parallel_tool_calls));
      if (opts.tool_choice == ToolChoiceMode::Required) {
        sys_parts.push_back("You must call at least one of the available tools to answer the user's request.");
      } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
        sys_parts.push_back("You must invoke the function `" + escape_muse_header(opts.forced_tool_name) + "` to answer the user's request.");
      }
    }
    if (!opts.response_schema_json.empty()) {
      sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " +
                          escape_muse_text(opts.response_schema_json));
    }
    if (ascii_lower(sys_instructions).find("reasoning strength:") == std::string::npos) {
      sys_parts.push_back(std::string("Reasoning strength: ") + strength + ".");
    }
    sys_parts.push_back(render_muse_valid_recipients(tools_active ? opts.tools : std::vector<ToolDef>{}));

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
      if (i > 0) out += "\n\n";
      out += sys_parts[i];
    }
    out += "<|eot|>";

    for (; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      const bool same_next_role = (idx + 1 < messages.size() && messages[idx + 1].role == m.role);
      const char* end_token = same_next_role ? "<|eom|>" : "<|eot|>";

      if (m.role == "system" || m.role == "developer") {
        out += "<|start|>" + m.role + "<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "user") {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      } else if (m.role == "tool") {
        std::string tname = m.name;
        if (tname.empty() && !m.tool_call_id.empty()) {
          for (const auto& prev : messages) {
            for (const auto& tc : prev.tool_calls) {
              if (tc.id == m.tool_call_id) {
                tname = tc.name;
                break;
              }
            }
            if (!tname.empty()) break;
          }
          if (tname.empty()) tname = m.tool_call_id;
        }
        if (tname.empty()) tname = "tool";
        out += "<|start|>tool " + escape_muse_header(tname) + "<|message|><tool_output name=\"" +
               escape_muse_attr(tname) + "\">\n" + escape_muse_text(m.content) + "\n</tool_output><|eot|>";
      } else if (m.role == "assistant" || m.role == "model") {
        if (!m.reasoning_content.empty()) {
          out += "<|start|>assistant to=self<|message|>" + escape_muse_text(m.reasoning_content) + "<|eom|>";
        }
        if (!m.tool_calls.empty()) {
          if (!m.content.empty()) {
            out += "<|start|>assistant to=commentary<|message|>" + escape_muse_text(m.content) + "<|eom|>";
          }
          for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
            const auto& tc = m.tool_calls[ti];
            out += "<|start|>assistant to=" + escape_muse_header(tc.name) + "<|message|>";
            out += render_muse_atem_call(tc);
            out += (ti + 1 == m.tool_calls.size()) ? end_token : "<|eom|>";
          }
        } else if (!m.content.empty() || m.reasoning_content.empty()) {
          out += "<|start|>assistant to=user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
        }
      } else {
        out += "<|start|>user<|message|>" + escape_muse_text(m.content) + "<|eot|>";
      }
    }

    // Generation prompt:
    // - When tools are active: NEVER force `to=user`! Match official `chat_template.jinja` (`<|start|>assistant`)
    //   or force `to=<tool_name><|message|>` when `tool_choice` forces a specific function without thinking.
    // - When no tools are active: use `to=user<|message|>` for JSON schema / no-thinking, or `to=self<|message|>` for thinking.
    if (tools_active) {
      if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty() && !enable_thinking) {
        out += "<|start|>assistant to=" + escape_muse_header(opts.forced_tool_name) + "<|message|>";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Tool;
      } else {
        out += "<|start|>assistant";
        if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Header;
      }
    } else if (enable_thinking) {
      out += "<|start|>assistant to=self<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::Self;
    } else {
      out += "<|start|>assistant to=user<|message|>";
      if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;
    }
    return out;
  }

  if (out_muse_channel) *out_muse_channel = MuseInitialChannel::User;

  if (tpl == model::ChatTemplateKind::Gemma4) {
    // Official Google Gemma 4 chat template (`<|turn>system\n<|think|>\n...<|tool>declaration:...<tool|><turn|>\n`,
    // `<|channel>thought\n...<channel|>`, `<|tool_call>call:...<tool_call|>`, same-turn `<|tool_response>response:...<tool_response|>`).
    const bool has_leading_sys =
        !messages.empty() && (messages[0].role == "system" || messages[0].role == "developer");
    const size_t start_idx = has_leading_sys ? 1 : 0;

    enum class G4PrevType : uint8_t { None = 0, Think, Tool, ToolCall, ToolResponse };
    G4PrevType prev_type = G4PrevType::None;

    if (enable_thinking || tools_active || has_leading_sys || !opts.response_schema_json.empty()) {
      out += "<|turn>system\n";
      if (enable_thinking) {
        out += "<|think|>\n";
        prev_type = G4PrevType::Think;
      }
      std::string sys_text;
      if (has_leading_sys) {
        sys_text = std::string(trim_sv(render_gemma4_text(messages[0].content)));
      }
      auto append_sys_line = [&](std::string_view line) {
        if (line.empty()) return;
        if (!sys_text.empty()) sys_text += "\n";
        sys_text.append(line);
      };
      if (tools_active) {
        if (opts.tool_choice == ToolChoiceMode::Required) {
          append_sys_line("You must call at least one of the declared tools.");
        } else if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
          append_sys_line("You must invoke the function " + opts.forced_tool_name + ".");
        }
        if (!opts.parallel_tool_calls) {
          append_sys_line("Call at most one tool in this turn.");
        }
      }
      if (!opts.response_schema_json.empty()) {
        append_sys_line("Your response must strictly adhere to the following JSON schema: " + opts.response_schema_json);
      }
      out += sys_text;
      if (tools_active) {
        for (const auto& t : opts.tools) {
          out += format_gemma4_function_declaration(t);
        }
        prev_type = G4PrevType::Tool;
      }
      out += "<turn|>\n";
    }

    int last_user_idx = -1;
    for (size_t i = start_idx; i < messages.size(); ++i) {
      if (messages[i].role == "user") last_user_idx = static_cast<int>(i);
    }

    std::vector<bool> consumed(messages.size(), false);
    for (size_t i = start_idx; i < messages.size(); ++i) {
      if (consumed[i]) continue;
      const auto& m = messages[i];
      if (m.role == "tool") {
        // Defensive fallback for orphaned `role:"tool"` messages without a preceding assistant tool_calls turn.
        const std::string tname = resolve_tool_name_from_history(m, messages);
        out += "<|turn>model\n" + format_gemma4_tool_response_block(tname, m.content);
        prev_type = G4PrevType::ToolResponse;
        continue;
      }

      prev_type = G4PrevType::None;
      const bool is_model = (m.role == "assistant" || m.role == "model");
      const std::string role = is_model ? "model" : m.role;

      // Continuation detection: suppress duplicate `<|turn>model\n` when previous non-tool message was also assistant.
      bool continue_same_model_turn = false;
      if (is_model && i > start_idx) {
        for (size_t j = i; j-- > start_idx;) {
          if (messages[j].role != "tool") {
            continue_same_model_turn = (messages[j].role == "assistant" || messages[j].role == "model");
            break;
          }
        }
      }
      if (!continue_same_model_turn) {
        out += "<|turn>" + role + "\n";
      }

      if (is_model && !m.reasoning_content.empty() && static_cast<int>(i) > last_user_idx && !m.tool_calls.empty()) {
        out += "<|channel>thought\n" + m.reasoning_content + "\n<channel|>";
      }

      if (!m.tool_calls.empty()) {
        for (const auto& tc : m.tool_calls) {
          out += format_gemma4_tool_call(tc);
        }
        prev_type = G4PrevType::ToolCall;
      }

      bool tr_out = false;
      if (!m.tool_calls.empty()) {
        for (size_t k = i + 1; k < messages.size() && messages[k].role == "tool"; ++k) {
          const auto& follow = messages[k];
          std::string tname = follow.name;
          if (!follow.tool_call_id.empty()) {
            for (const auto& tc : m.tool_calls) {
              if (tc.id == follow.tool_call_id && !tc.name.empty()) {
                tname = tc.name;
                break;
              }
            }
          }
          if (tname.empty()) tname = resolve_tool_name_from_history(follow, messages);
          out += format_gemma4_tool_response_block(tname, follow.content);
          consumed[k] = true;
          tr_out = true;
          prev_type = G4PrevType::ToolResponse;
        }
      }

      std::string rendered = render_gemma4_text(m.content);
      if (is_model) {
        rendered = strip_gemma4_thinking(rendered);
      } else {
        rendered = std::string(trim_sv(rendered));
      }
      out += rendered;
      const bool has_content = !trim_sv(rendered).empty();

      if (prev_type == G4PrevType::ToolCall && !tr_out) {
        out += "<|tool_response>";
      } else if (!(tr_out && !has_content)) {
        out += "<turn|>\n";
      }
    }

    if (prev_type != G4PrevType::ToolResponse && prev_type != G4PrevType::ToolCall) {
      out += "<|turn>model\n";
      if (!enable_thinking) {
        out += "<|channel>thought\n<channel|>";
      }
    }
    return out;
  }

  // For non-Muse/non-Gemma4 models, inject tool schemas / structured JSON instructions cleanly into messages when active.
  std::vector<ChatMessage> eff_messages = messages;
  if (tools_active || !opts.response_schema_json.empty()) {
    std::string extra_sys;
    if (tools_active) {
      extra_sys += "You have access to the following tools (JSON Schema):\n";
      for (const auto& t : opts.tools) {
        const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
        extra_sys += "- " + full_name;
        if (!t.description.empty()) extra_sys += ": " + t.description;
        extra_sys += "\n  parameters: ";
        if (t.parameters.is_object() && !t.parameters.obj.empty()) {
          extra_sys += t.parameters.dump();
        } else {
          extra_sys += "{\"type\":\"object\",\"properties\":{}}";
        }
        extra_sys += "\n";
      }
      if (opts.tool_choice == ToolChoiceMode::Named && !opts.forced_tool_name.empty()) {
        extra_sys += "You MUST call the function `" + opts.forced_tool_name +
                     "`. Respond ONLY with a valid JSON object matching its parameters schema.\n";
      } else if (opts.tool_choice == ToolChoiceMode::Required) {
        extra_sys += "You MUST invoke one of the available tools. Respond ONLY with a valid JSON object "
                     "of the form {\"name\": \"<tool_name>\", \"arguments\": {<parameters>}}.\n";
      } else {
        extra_sys += "To invoke a tool, emit `<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {<parameters>}}</tool_call>`.\n";
      }
      if (!opts.parallel_tool_calls) {
        extra_sys += "Call at most one tool in this turn.\n";
      }
    }
    if (!opts.response_schema_json.empty()) {
      extra_sys += "In your final response to the user, output valid JSON adhering to this JSON Schema: " +
                   opts.response_schema_json + "\n";
    }
    if (!eff_messages.empty() && (eff_messages[0].role == "system" || eff_messages[0].role == "developer")) {
      if (!eff_messages[0].content.empty()) eff_messages[0].content += "\n\n";
      eff_messages[0].content += extra_sys;
    } else {
      ChatMessage sys_msg;
      sys_msg.role = "system";
      sys_msg.content = std::move(extra_sys);
      eff_messages.insert(eff_messages.begin(), std::move(sys_msg));
    }
  }
  for (auto& m : eff_messages) {
    if (m.role == "tool") {
      std::string tlabel = !m.name.empty() ? m.name : (!m.tool_call_id.empty() ? m.tool_call_id : "tool");
      m.role = "user";
      m.content = "<tool_response name=\"" + tlabel + "\">\n" + m.content + "\n</tool_response>";
    } else if ((m.role == "assistant" || m.role == "model") && !m.tool_calls.empty()) {
      for (const auto& tc : m.tool_calls) {
        if (!m.content.empty()) m.content += "\n";
        m.content += "<tool_call>{\"name\":" + json_quote(tc.name) + ",\"arguments\":" +
                     (tc.arguments.empty() ? "{}" : tc.arguments) + "}</tool_call>";
      }
    }
  }

  if (tpl == model::ChatTemplateKind::Gemma23) {
    std::string pending_sys;
    for (const auto& m : eff_messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += "<start_of_turn>model\n";
        out += m.content;
        out += "<end_of_turn>\n";
      } else {
        out += "<start_of_turn>user\n";
        if (!pending_sys.empty()) {
          out += pending_sys;
          out += "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += "<end_of_turn>\n";
      }
    }
    if (!pending_sys.empty()) {
      out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
    }
    out += "<start_of_turn>model\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::Llama3) {
    for (const auto& m : eff_messages) {
      const std::string role = (m.role == "developer") ? "system" : m.role;
      out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
    }
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::MistralInst) {
    std::string pending_sys;
    for (const auto& m : eff_messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += m.content;
        out += "</s>";
      } else {
        out += "[INST] ";
        if (!pending_sys.empty()) {
          out += pending_sys;
          out += "\n\n";
          pending_sys.clear();
        }
        out += m.content;
        out += " [/INST]";
      }
    }
    if (!pending_sys.empty()) {
      out += "[INST] " + pending_sys + " [/INST]";
    }
    return out;
  }

  if (tpl == model::ChatTemplateKind::Phi3) {
    for (const auto& m : eff_messages) {
      const std::string role = (m.role == "developer") ? "system"
                                                       : ((m.role == "model") ? "assistant" : m.role);
      out += "<|" + role + "|>\n" + m.content + "<|end|>\n";
    }
    out += "<|assistant|>\n";
    return out;
  }

  if (tpl == model::ChatTemplateKind::DeepSeek) {
    std::string sys_prefix;
    static constexpr std::string_view kDsUser = "<\xef\xbd\x9c" "User\xef\xbd\x9c>";
    static constexpr std::string_view kDsAsst = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
    static constexpr std::string_view kDsEos  = "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
    for (const auto& m : eff_messages) {
      if (m.role == "system" || m.role == "developer") {
        if (!sys_prefix.empty()) sys_prefix += "\n\n";
        sys_prefix += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        out += kDsAsst;
        if (!m.reasoning_content.empty()) {
          out += "<think>\n" + m.reasoning_content + "\n</think>\n";
        }
        out += m.content;
        out += kDsEos;
      } else {
        if (!sys_prefix.empty()) {
          out += sys_prefix;
          out += "\n\n";
          sys_prefix.clear();
        }
        out += kDsUser;
        out += m.content;
      }
    }
    if (!sys_prefix.empty()) out += sys_prefix + "\n\n";
    out += kDsAsst;
    return out;
  }

  if (tpl == model::ChatTemplateKind::Exaone) {
    for (const auto& m : eff_messages) {
      const std::string role = (m.role == "developer") ? "system"
                                                       : ((m.role == "model") ? "assistant" : m.role);
      out += "[|" + role + "|]" + m.content + "[|endofturn|]\n";
    }
    out += "[|assistant|]";
    return out;
  }

  // Qwen / ChatML / Generic default:
  for (const auto& m : eff_messages) {
    const std::string role = (m.role == "developer") ? "system" : m.role;
    out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
  }
  out += (family == model::Family::Qwen && !enable_thinking)
             ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
             : "<|im_start|>assistant\n";
  return out;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking,
                                 std::string_view reasoning_effort) {
  ChatFormatOptions opts;
  opts.enable_thinking = enable_thinking;
  opts.reasoning_effort = std::string(reasoning_effort);
  return format_chat_messages(family, messages, opts, nullptr);
}

std::vector<ToolCall> parse_atem_function_calls(std::string_view text,
                                                const std::vector<ToolDef>& tools,
                                                std::string_view fallback_tool_name) {
  std::vector<ToolCall> calls;
  size_t pos = 0;
  static constexpr std::string_view kInvOpen = "<atem:invoke";
  static constexpr std::string_view kInvClose = "</atem:invoke>";
  static constexpr std::string_view kParamOpen = "<atem:parameter";
  static constexpr std::string_view kParamClose = "</atem:parameter>";

  while (pos < text.size()) {
    const size_t inv_pos = text.find(kInvOpen, pos);
    if (inv_pos == std::string_view::npos) break;
    const size_t tag_end = text.find('>', inv_pos + kInvOpen.size());
    if (tag_end == std::string_view::npos) break;

    const std::string_view inv_attrs = text.substr(inv_pos + kInvOpen.size(), tag_end - (inv_pos + kInvOpen.size()));
    std::string fn_name;
    (void)extract_attr_value(inv_attrs, "name", fn_name);
    if (fn_name.empty()) fn_name = std::string(fallback_tool_name);

    const bool self_closing = (tag_end > inv_pos && text[tag_end - 1] == '/');
    size_t body_end = tag_end + 1;
    std::string_view body;
    if (!self_closing) {
      const size_t close_pos = text.find(kInvClose, tag_end + 1);
      if (close_pos == std::string_view::npos) {
        // Incomplete/truncated `<atem:invoke>` (e.g. hit `max_tokens`): never fabricate a partial tool call!
        break;
      }
      body = text.substr(tag_end + 1, close_pos - (tag_end + 1));
      body_end = close_pos + kInvClose.size();
    }

    const ToolDef* tdef = find_tool_def(tools, fn_name);
    const JsonValue* props_obj = (tdef && tdef->parameters.is_object()) ? tdef->parameters.find("properties") : nullptr;

    JsonValue args_obj;
    args_obj.kind = JsonValue::Kind::Object;

    size_t ppos = 0;
    bool invoke_truncated = false;
    while (ppos < body.size()) {
      const size_t p_open = body.find(kParamOpen, ppos);
      if (p_open == std::string_view::npos) break;
      const size_t p_gt = body.find('>', p_open + kParamOpen.size());
      if (p_gt == std::string_view::npos) {
        invoke_truncated = true;
        break;
      }

      const std::string_view p_attrs = body.substr(p_open + kParamOpen.size(), p_gt - (p_open + kParamOpen.size()));
      std::string pname;
      (void)extract_attr_value(p_attrs, "name", pname);

      const bool p_self_closing = (p_gt > p_open && body[p_gt - 1] == '/');
      std::string_view raw_val;
      if (p_self_closing) {
        ppos = p_gt + 1;
      } else {
        const size_t p_close = body.find(kParamClose, p_gt + 1);
        if (p_close == std::string_view::npos) {
          invoke_truncated = true;
          break;
        }
        raw_val = body.substr(p_gt + 1, p_close - (p_gt + 1));
        ppos = p_close + kParamClose.size();
      }
      if (!pname.empty()) {
        const JsonValue* pschema = (props_obj && props_obj->is_object()) ? props_obj->find(pname) : nullptr;
        args_obj.obj.emplace_back(std::move(pname), coerce_atem_param_value(raw_val, pschema));
      }
    }

    if (!invoke_truncated && !fn_name.empty()) {
      ToolCall tc;
      tc.name = std::move(fn_name);
      tc.arguments = args_obj.dump();
      calls.push_back(std::move(tc));
    }
    pos = body_end;
  }

  // Fallback for fine-tuned / uncensored variants that emit raw JSON arguments inside `to=<tool_name>`.
  if (calls.empty() && !fallback_tool_name.empty()) {
    const std::string_view tr = trim_sv(text);
    if (!tr.empty() && tr.front() == '{') {
      try {
        const JsonValue parsed = JsonValue::parse(tr);
        if (parsed.is_object()) {
          ToolCall tc;
          tc.name = std::string(fallback_tool_name);
          tc.arguments = parsed.dump();
          calls.push_back(std::move(tc));
        }
      } catch (...) {}
    }
  }

  return calls;
}

std::string build_constrained_tool_schema(const std::vector<ToolDef>& tools,
                                          ToolChoiceMode choice,
                                          std::string_view forced_tool_name) {
  if (tools.empty() || choice == ToolChoiceMode::Auto || choice == ToolChoiceMode::None) {
    return {};
  }
  auto tool_params_json = [](const ToolDef& t) -> std::string {
    if (t.parameters.is_object() && !t.parameters.obj.empty()) {
      return t.parameters.dump();
    }
    return R"({"type":"object","properties":{},"additionalProperties":false})";
  };

  if (choice == ToolChoiceMode::Named) {
    const ToolDef* td = find_tool_def(tools, forced_tool_name);
    if (!td) return {};
    return tool_params_json(*td);
  }

  // ToolChoiceMode::Required: union over all declared tools `{name: const, arguments: <params>}`
  auto make_branch = [&](const ToolDef& t) -> std::string {
    const std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "." + t.name);
    return "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":" + json_quote(full_name) +
           "},\"arguments\":" + tool_params_json(t) +
           "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}";
  };
  if (tools.size() == 1) {
    return make_branch(tools[0]);
  }
  std::string out = "{\"oneOf\":[";
  for (size_t i = 0; i < tools.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += make_branch(tools[i]);
  }
  out += "]}";
  return out;
}

std::vector<ToolCall> parse_generic_tool_calls(std::string_view text,
                                               const std::vector<ToolDef>& tools,
                                               ToolChoiceMode choice,
                                               std::string_view forced_tool_name) {
  std::vector<ToolCall> calls;
  if (tools.empty() || choice == ToolChoiceMode::None) return calls;

  auto try_push_json_obj = [&](const JsonValue& obj, bool allow_raw_named) {
    if (!obj.is_object()) return;
    const JsonValue* fn_obj = obj.find("function");
    const JsonValue* src = (fn_obj && fn_obj->is_object()) ? fn_obj : &obj;
    const JsonValue* name_v = src->find("name");
    const JsonValue* args_v = src->find("arguments");
    if (name_v && name_v->is_string() && !name_v->str.empty() &&
        is_tool_call_permitted(name_v->str, tools, true, choice, forced_tool_name)) {
      ToolCall tc;
      tc.name = name_v->str;
      if (!args_v || args_v->is_null()) {
        tc.arguments = "{}";
      } else if (args_v->is_string()) {
        tc.arguments = args_v->str;
      } else {
        tc.arguments = args_v->dump();
      }
      calls.push_back(std::move(tc));
      return;
    }
    if (allow_raw_named && choice == ToolChoiceMode::Named && !forced_tool_name.empty() &&
        is_tool_call_permitted(forced_tool_name, tools, true, choice, forced_tool_name)) {
      ToolCall tc;
      tc.name = std::string(forced_tool_name);
      tc.arguments = obj.dump();
      calls.push_back(std::move(tc));
    }
  };

  // 1) Parse explicit `<tool_call>...</tool_call>` blocks
  static constexpr std::string_view kTcOpen = "<tool_call>";
  static constexpr std::string_view kTcClose = "</tool_call>";
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t o = text.find(kTcOpen, pos);
    if (o == std::string_view::npos) break;
    const size_t c = text.find(kTcClose, o + kTcOpen.size());
    if (c == std::string_view::npos) break;
    const std::string_view inner = trim_sv(text.substr(o + kTcOpen.size(), c - (o + kTcOpen.size())));
    try {
      const JsonValue v = JsonValue::parse(inner);
      if (v.is_object()) {
        try_push_json_obj(v, /*allow_raw_named=*/false);
      } else if (v.is_array()) {
        for (const auto& elem : v.arr) try_push_json_obj(elem, /*allow_raw_named=*/false);
      }
    } catch (...) {}
    pos = c + kTcClose.size();
  }
  if (!calls.empty()) return calls;

  // 2) Forced `Named` or `Required` raw JSON response (with optional markdown fence strip)
  std::string_view tr = trim_sv(text);
  if (tr.starts_with("```")) {
    const size_t nl = tr.find('\n');
    if (nl != std::string_view::npos) {
      tr.remove_prefix(nl + 1);
      if (const size_t endf = tr.rfind("```"); endf != std::string_view::npos) {
        tr = trim_sv(tr.substr(0, endf));
      }
    }
  }
  if (!tr.empty() && (tr.front() == '{' || tr.front() == '[')) {
    try {
      const JsonValue v = JsonValue::parse(tr);
      if (v.is_object()) {
        try_push_json_obj(v, /*allow_raw_named=*/(choice == ToolChoiceMode::Named));
      } else if (v.is_array()) {
        for (const auto& elem : v.arr) try_push_json_obj(elem, /*allow_raw_named=*/false);
      }
    } catch (...) {}
  }
  return calls;
}

std::vector<ToolCall> parse_json_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  std::string_view tr = trim_sv(text);
  if (tr.empty()) return out;
  if (tr.starts_with("```")) {
    const size_t nl = tr.find('\n');
    if (nl != std::string_view::npos) {
      tr.remove_prefix(nl + 1);
      if (const size_t endf = tr.rfind("```"); endf != std::string_view::npos) {
        tr = trim_sv(tr.substr(0, endf));
      }
    }
  }
  try {
    const JsonValue v = JsonValue::parse(tr);
    if (v.is_object()) {
      ToolCall tc;
      if (extract_one_json_tool_call(v, tc)) out.push_back(std::move(tc));
    } else if (v.is_array()) {
      for (const auto& elem : v.arr) {
        ToolCall tc;
        if (extract_one_json_tool_call(elem, tc)) out.push_back(std::move(tc));
      }
    }
  } catch (...) {}
  return out;
}

namespace {

class Gemma4CallParser {
 public:
  explicit Gemma4CallParser(std::string_view src) : s_(src) {}

  bool parse_call(ToolCall& out_tc) {
    skip_ws();
    if (!s_.substr(pos_).starts_with("call:")) return false;
    pos_ += 5;
    const size_t name_start = pos_;
    while (pos_ < s_.size() && s_[pos_] != '{' && !std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
    const std::string_view fn_name = trim_sv(s_.substr(name_start, pos_ - name_start));
    if (fn_name.empty()) return false;
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '{') return false;
    JsonValue args_obj;
    if (!parse_object(args_obj, 0)) return false;
    skip_ws();
    if (pos_ != s_.size()) return false;
    out_tc = ToolCall{};
    out_tc.name = std::string(fn_name);
    out_tc.arguments = args_obj.dump();
    return true;
  }

 private:
  static constexpr std::string_view kEscQuote = "<|\"|>";

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
      else break;
    }
  }

  static bool is_delim_or_ws(char c) {
    return c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n';
  }

  bool parse_esc_string(std::string& out) {
    if (!s_.substr(pos_).starts_with(kEscQuote)) return false;
    pos_ += kEscQuote.size();
    const size_t close = s_.find(kEscQuote, pos_);
    if (close == std::string_view::npos) return false;
    out.assign(s_.substr(pos_, close - pos_));
    pos_ = close + kEscQuote.size();
    return true;
  }

  bool parse_json_string(std::string& out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    const size_t start = pos_;
    ++pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        ++pos_;
      } else if (c == '"') {
        try {
          const JsonValue v = JsonValue::parse(s_.substr(start, pos_ - start));
          if (!v.is_string()) return false;
          out = v.str;
          return true;
        } catch (...) {
          return false;
        }
      }
    }
    return false;
  }

  bool parse_key(std::string& out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) {
      return parse_esc_string(out);
    }
    if (s_[pos_] == '"') {
      return parse_json_string(out);
    }
    const size_t start = pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ':' || c == '{' || c == '}' || c == '[' || c == ']' || c == ',') break;
      ++pos_;
    }
    const std::string_view k = trim_sv(s_.substr(start, pos_ - start));
    if (k.empty()) return false;
    out.assign(k);
    return true;
  }

  bool parse_object(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '{') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      std::string key;
      if (!parse_key(key)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return false;
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth + 1)) return false;
      out.obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_array(JsonValue& out, int depth) {
    if (depth > 128 || pos_ >= s_.size() || s_[pos_] != '[') return false;
    ++pos_;
    out = JsonValue{};
    out.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (pos_ < s_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth + 1)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= s_.size()) return false;
      if (s_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (s_[pos_] != ',') return false;
      ++pos_;
      skip_ws();
    }
    return false;
  }

  bool parse_value(JsonValue& out, int depth) {
    if (depth > 128) return false;
    skip_ws();
    if (pos_ >= s_.size()) return false;
    if (s_.substr(pos_).starts_with(kEscQuote)) {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_esc_string(out.str);
    }
    const char c = s_[pos_];
    if (c == '"') {
      out = JsonValue{};
      out.kind = JsonValue::Kind::String;
      return parse_json_string(out.str);
    }
    if (c == '{') return parse_object(out, depth);
    if (c == '[') return parse_array(out, depth);
    if (s_.substr(pos_).starts_with("true") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = true;
      return true;
    }
    if (s_.substr(pos_).starts_with("false") &&
        (pos_ + 5 == s_.size() || is_delim_or_ws(s_[pos_ + 5]))) {
      pos_ += 5;
      out = JsonValue{};
      out.kind = JsonValue::Kind::Bool;
      out.b = false;
      return true;
    }
    if (s_.substr(pos_).starts_with("null") &&
        (pos_ + 4 == s_.size() || is_delim_or_ws(s_[pos_ + 4]))) {
      pos_ += 4;
      out = JsonValue{};
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      while (pos_ < s_.size() && !is_delim_or_ws(s_[pos_])) ++pos_;
      return parse_strict_json_number_sv(s_.substr(start, pos_ - start), out);
    }
    return false;
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

std::vector<ToolCall> parse_gemma4_tool_calls(std::string_view text) {
  std::vector<ToolCall> out;
  const std::string_view tr = trim_sv(text);
  if (tr.empty()) return out;
  ToolCall tc;
  Gemma4CallParser parser(tr);
  if (parser.parse_call(tc)) {
    out.push_back(std::move(tc));
    return out;
  }
  if (tr.front() == '{' || tr.front() == '[') {
    return parse_json_tool_calls(tr);
  }
  return out;
}

Gemma4OutputStreamParser::Gemma4OutputStreamParser(const tok::Tokenizer* tok,
                                                   Gemma4ControlTokens ctrl,
                                                   bool parse_channels,
                                                   bool initial_in_thought,
                                                   std::vector<ToolDef> tools,
                                                   bool tools_enabled,
                                                   ToolChoiceMode tool_choice,
                                                   std::string forced_tool_name,
                                                   bool parallel_tool_calls)
    : dec_(tok ? std::make_unique<tok::StreamDecoder>(*tok) : nullptr),
      ctrl_(ctrl),
      parse_channels_(parse_channels),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      state_((parse_channels && initial_in_thought) ? State::Thought : State::Content) {}

void Gemma4OutputStreamParser::emit_content(std::string_view s, MuseParsedChunk& out) {
  if (trim_leading_content_nl_) {
    size_t skip = 0;
    while (skip < s.size() && (s[skip] == '\r' || s[skip] == '\n')) ++skip;
    s.remove_prefix(skip);
    if (!s.empty()) trim_leading_content_nl_ = false;
  }
  if (s.empty()) return;
  out.content_delta.append(s);
  has_emitted_content_ = true;
}

void Gemma4OutputStreamParser::emit_reasoning(std::string_view s, MuseParsedChunk& out) {
  if (s.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    out.reasoning_delta += "\n\n";
  }
  out.reasoning_delta.append(s);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void Gemma4OutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void Gemma4OutputStreamParser::process(MuseParsedChunk& out, bool final_flush) {
  static constexpr std::string_view kChanOpen = "<|channel>";
  static constexpr std::string_view kChanClose = "<channel|>";
  static constexpr std::string_view kToolOpen = "<|tool_call>";
  static constexpr std::string_view kToolClose = "<tool_call|>";
  static constexpr std::string_view kRespOpen = "<|tool_response>";
  static constexpr std::string_view kRespClose = "<tool_response|>";
  static constexpr size_t kMaxToolBodyBytes = 256u * 1024u;

  while (!buf_.empty()) {
    if (state_ == State::ChannelName) {
      const size_t nl = buf_.find('\n');
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos && (nl == std::string::npos || cpos < nl)) {
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        continue;
      }
      if (nl != std::string::npos) {
        const std::string cname = ascii_lower(trim_sv(std::string_view(buf_).substr(0, nl)));
        buf_.erase(0, nl + 1);
        if (cname.empty() || cname == "thought" || cname == "thinking" ||
            cname == "reasoning" || cname == "analysis") {
          state_ = State::Thought;
          reasoning_seg_started_ = false;
        } else {
          state_ = State::ChannelOther;
        }
        continue;
      }
      if (final_flush) {
        buf_.clear();
        state_ = State::Content;
        return;
      }
      if (buf_.size() > 64) {
        state_ = State::Thought;
        reasoning_seg_started_ = false;
        continue;
      }
      return;
    }

    if (state_ == State::Thought || state_ == State::ChannelOther) {
      const bool is_thought = (state_ == State::Thought);
      const size_t cpos = buf_.find(kChanClose);
      if (cpos != std::string::npos) {
        if (cpos > 0) {
          const std::string_view seg = std::string_view(buf_).substr(0, cpos);
          if (is_thought) emit_reasoning(seg, out);
          else emit_content(seg, out);
        }
        buf_.erase(0, cpos + kChanClose.size());
        state_ = State::Content;
        if (is_thought) {
          reasoning_seg_started_ = false;
          trim_leading_content_nl_ = true;
        }
        continue;
      }
      if (final_flush) {
        if (is_thought) emit_reasoning(buf_, out);
        else emit_content(buf_, out);
        buf_.clear();
        return;
      }
      size_t hold = 0;
      const size_t lim = std::min(buf_.size(), kChanClose.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), kChanClose.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = buf_.size() - hold;
      if (safe > 0) {
        const std::string_view seg = std::string_view(buf_).substr(0, safe);
        if (is_thought) emit_reasoning(seg, out);
        else emit_content(seg, out);
        buf_.erase(0, safe);
      }
      return;
    }

    if (state_ == State::ToolCall) {
      const size_t cpos = buf_.find(kToolClose);
      if (cpos != std::string::npos) {
        const std::string body = buf_.substr(0, cpos);
        buf_.erase(0, cpos + kToolClose.size());
        if (tools_enabled_) {
          auto parsed = parse_gemma4_tool_calls(body);
          emit_parsed_tool_calls(parsed, out);
        }
        state_ = State::Content;
        if (!has_emitted_content_) trim_leading_content_nl_ = true;
        continue;
      }
      if (final_flush || buf_.size() > kMaxToolBodyBytes) {
        buf_.clear();
        state_ = State::Content;
      }
      return;
    }

    if (state_ == State::DiscardToolResp) {
      const size_t cpos = buf_.find(kRespClose);
      if (cpos != std::string::npos) {
        buf_.erase(0, cpos + kRespClose.size());
        state_ = State::Content;
        continue;
      }
      if (final_flush) {
        buf_.clear();
        state_ = State::Content;
        return;
      }
      const size_t keep = std::min(buf_.size(), kRespClose.size() - 1);
      if (buf_.size() > keep) {
        buf_.erase(0, buf_.size() - keep);
      }
      return;
    }

    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    State next_state = State::Content;
    auto check_open = [&](std::string_view tag, State st) {
      const size_t p = buf_.find(tag);
      if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
        best_pos = p;
        best_len = tag.size();
        next_state = st;
      }
    };
    if (parse_channels_) {
      check_open(kChanOpen, State::ChannelName);
    }
    check_open(kToolOpen, State::ToolCall);
    check_open(kRespOpen, State::DiscardToolResp);

    if (best_pos != std::string::npos) {
      if (best_pos > 0) emit_content(std::string_view(buf_).substr(0, best_pos), out);
      buf_.erase(0, best_pos + best_len);
      state_ = next_state;
      continue;
    }

    if (final_flush) {
      emit_content(buf_, out);
      buf_.clear();
      return;
    }

    size_t hold = 0;
    auto check_hold = [&](std::string_view tag) {
      const size_t lim = std::min(buf_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(buf_.data() + (buf_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    };
    if (parse_channels_) check_hold(kChanOpen);
    check_hold(kToolOpen);
    check_hold(kRespOpen);

    const size_t safe = buf_.size() - hold;
    if (safe > 0) {
      emit_content(std::string_view(buf_).substr(0, safe), out);
      buf_.erase(0, safe);
    }
    return;
  }
}

void Gemma4OutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  std::string_view ctrl_str;
  if (ctrl_.channel_open_id >= 0 && tok_id == ctrl_.channel_open_id) ctrl_str = "<|channel>";
  else if (ctrl_.channel_close_id >= 0 && tok_id == ctrl_.channel_close_id) ctrl_str = "<channel|>";
  else if (ctrl_.tool_call_open_id >= 0 && tok_id == ctrl_.tool_call_open_id) ctrl_str = "<|tool_call>";
  else if (ctrl_.tool_call_close_id >= 0 && tok_id == ctrl_.tool_call_close_id) ctrl_str = "<tool_call|>";
  else if (ctrl_.tool_resp_open_id >= 0 && tok_id == ctrl_.tool_resp_open_id) ctrl_str = "<|tool_response>";
  else if (ctrl_.tool_resp_close_id >= 0 && tok_id == ctrl_.tool_resp_close_id) ctrl_str = "<tool_response|>";
  else if (ctrl_.quote_escape_id >= 0 && tok_id == ctrl_.quote_escape_id) ctrl_str = "<|\"|>";

  if (!ctrl_str.empty()) {
    if (dec_) {
      const std::string pre = dec_->flush();
      if (!pre.empty()) buf_.append(pre);
    }
    buf_.append(ctrl_str);
    process(out, /*final_flush=*/false);
    return;
  }

  if (!dec_) return;
  const std::string piece = dec_->push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;
  buf_.append(piece);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::push_text(std::string_view text, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (text.empty()) return;
  buf_.append(text);
  process(out, /*final_flush=*/false);
}

void Gemma4OutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (dec_) {
    const std::string rem = dec_->flush();
    if (!rem.empty()) buf_.append(rem);
  }
  process(out, /*final_flush=*/true);
}

MuseOutputStreamParser::MuseOutputStreamParser(const tok::Tokenizer& tok,
                                               int32_t start_tok_id,
                                               int32_t eom_tok_id,
                                               int32_t msg_tok_id,
                                               MuseInitialChannel init_channel,
                                               std::string init_tool_name,
                                               std::vector<ToolDef> tools,
                                               bool tools_enabled,
                                               ToolChoiceMode tool_choice,
                                               std::string forced_tool_name,
                                               bool parallel_tool_calls)
    : tok_(tok),
      dec_(tok),
      start_tok_id_(start_tok_id),
      eom_tok_id_(eom_tok_id),
      msg_tok_id_(msg_tok_id),
      tools_(std::move(tools)),
      tools_enabled_(tools_enabled && tool_choice != ToolChoiceMode::None),
      tool_choice_(tool_choice),
      forced_tool_name_(std::move(forced_tool_name)),
      parallel_tool_calls_(parallel_tool_calls),
      tool_name_(std::move(init_tool_name)) {
  switch (init_channel) {
    case MuseInitialChannel::Header: mode_ = Mode::Header; break;
    case MuseInitialChannel::Self:   mode_ = Mode::BodySelf; break;
    case MuseInitialChannel::User:   mode_ = Mode::BodyUser; break;
    case MuseInitialChannel::Tool:   mode_ = tools_enabled_ ? Mode::BodyTool : Mode::Discard; break;
  }
}

void MuseOutputStreamParser::emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out) {
  for (auto& tc : parsed) {
    if (!parallel_tool_calls_ && emitted_tool_calls_ >= 1) break;
    if (!is_tool_call_permitted(tc.name, tools_, tools_enabled_, tool_choice_, forced_tool_name_)) continue;
    ++emitted_tool_calls_;
    out.tool_calls.push_back(std::move(tc));
  }
}

void MuseOutputStreamParser::apply_header(std::string_view hdr) {
  std::string_view recipient;
  const size_t to_pos = hdr.find("to=");
  if (to_pos != std::string_view::npos) {
    recipient = trim_sv(hdr.substr(to_pos + 3));
    // Stop at first whitespace if trailing tokens exist.
    size_t sp = 0;
    while (sp < recipient.size() && !std::isspace(static_cast<unsigned char>(recipient[sp]))) ++sp;
    recipient = recipient.substr(0, sp);
  }
  tool_name_.clear();
  tool_body_.clear();
  reasoning_seg_started_ = false;
  content_seg_started_ = false;

  if (recipient == "self" || recipient == "thought" || recipient == "thinking") {
    mode_ = Mode::BodySelf;
  } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
    mode_ = Mode::BodyUser;
  } else if (tools_enabled_) {
    mode_ = Mode::BodyTool;
    tool_name_ = std::string(recipient);
  } else {
    // Tools are disabled (`tool_choice: "none"` or no tools): silently discard until next segment boundary
    // so raw ATEM XML leaks into NEITHER `content_delta` NOR `reasoning_delta` NOR `tool_calls`.
    mode_ = Mode::Discard;
  }
}

void MuseOutputStreamParser::emit_user_text(std::string_view text, MuseParsedChunk& out, bool final_flush) {
  auto append_content = [&](std::string_view s) {
    if (s.empty()) return;
    if (!content_seg_started_ && has_emitted_content_) {
      out.content_delta += "\n";
    }
    out.content_delta.append(s);
    has_emitted_content_ = true;
    content_seg_started_ = true;
  };

  if (!tools_enabled_) {
    append_content(text);
    return;
  }

  atem_hold_.append(text);
  static constexpr std::string_view kOpenTag1 = "<atem:function_calls>";
  static constexpr std::string_view kOpenTag2 = "<atem:invoke";
  static constexpr std::string_view kCloseTag1 = "</atem:function_calls>";
  static constexpr std::string_view kCloseTag2 = "</atem:invoke>";

  while (!atem_hold_.empty()) {
    if (in_inline_atem_) {
      size_t cpos = atem_hold_.find(kCloseTag1);
      size_t clen = kCloseTag1.size();
      if (cpos == std::string::npos && atem_hold_.find(kOpenTag1) == std::string::npos) {
        cpos = atem_hold_.find(kCloseTag2);
        clen = kCloseTag2.size();
      }
      if (cpos != std::string::npos) {
        const std::string block = atem_hold_.substr(0, cpos + clen);
        atem_hold_.erase(0, cpos + clen);
        in_inline_atem_ = false;
        auto parsed = parse_atem_function_calls(block, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        continue;
      }
      if (final_flush) {
        auto parsed = parse_atem_function_calls(atem_hold_, tools_, "");
        emit_parsed_tool_calls(parsed, out);
        atem_hold_.clear();
        in_inline_atem_ = false;
      }
      return;
    }

    const size_t p1 = atem_hold_.find(kOpenTag1);
    const size_t p2 = atem_hold_.find(kOpenTag2);
    const size_t pos = std::min(p1, p2);
    if (pos != std::string::npos) {
      if (pos > 0) append_content(std::string_view(atem_hold_).substr(0, pos));
      atem_hold_.erase(0, pos);
      in_inline_atem_ = true;
      continue;
    }

    if (final_flush) {
      append_content(atem_hold_);
      atem_hold_.clear();
      return;
    }

    // Hold back only the shortest suffix that could start `<atem:function_calls>` or `<atem:invoke`.
    size_t hold = 0;
    for (std::string_view tag : {kOpenTag1, kOpenTag2}) {
      const size_t lim = std::min(atem_hold_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(atem_hold_.data() + (atem_hold_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    }
    const size_t safe = atem_hold_.size() - hold;
    if (safe > 0) {
      append_content(std::string_view(atem_hold_).substr(0, safe));
      atem_hold_.erase(0, safe);
    }
    return;
  }
}

void MuseOutputStreamParser::flush_segment_body(MuseParsedChunk& out) {
  const std::string rem = dec_.flush();
  if (mode_ == Mode::Header) {
    header_buf_ += rem;
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!rem.empty()) {
      if (!reasoning_seg_started_ && has_emitted_reasoning_) out.reasoning_delta += "\n\n";
      out.reasoning_delta += rem;
      has_emitted_reasoning_ = true;
      reasoning_seg_started_ = true;
    }
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += rem;
    if (!tool_body_.empty()) {
      auto parsed = parse_atem_function_calls(tool_body_, tools_, tool_name_);
      emit_parsed_tool_calls(parsed, out);
    }
    tool_body_.clear();
    tool_name_.clear();
    return;
  }
  emit_user_text(rem, out, /*final_flush=*/true);
}

void MuseOutputStreamParser::push_token(int32_t tok_id, MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  if (eom_tok_id_ >= 0 && tok_id == eom_tok_id_) {
    flush_segment_body(out);
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (start_tok_id_ >= 0 && tok_id == start_tok_id_) {
    if (mode_ != Mode::Header) {
      flush_segment_body(out);
    } else {
      (void)dec_.flush();
    }
    mode_ = Mode::Header;
    header_buf_.clear();
    return;
  }
  if (msg_tok_id_ >= 0 && tok_id == msg_tok_id_) {
    if (mode_ == Mode::Header) {
      header_buf_ += dec_.flush();
      apply_header(header_buf_);
      header_buf_.clear();
    }
    return;
  }

  const std::string piece = dec_.push(tok_id, /*skip_special=*/true);
  if (piece.empty()) return;

  if (mode_ == Mode::Header) {
    header_buf_ += piece;
    if (header_buf_.size() > 160) {
      // Safety fallback if a model never emits `<|message|>`.
      const std::string spilled = std::move(header_buf_);
      header_buf_.clear();
      mode_ = Mode::BodyUser;
      emit_user_text(spilled, out, /*final_flush=*/false);
    }
    return;
  }
  if (mode_ == Mode::Discard) {
    return;
  }
  if (mode_ == Mode::BodySelf) {
    if (!reasoning_seg_started_ && has_emitted_reasoning_) {
      out.reasoning_delta += "\n\n";
    }
    out.reasoning_delta += piece;
    has_emitted_reasoning_ = true;
    reasoning_seg_started_ = true;
    return;
  }
  if (mode_ == Mode::BodyTool) {
    tool_body_ += piece;
    return;
  }
  emit_user_text(piece, out, /*final_flush=*/false);
}

void MuseOutputStreamParser::finish(MuseParsedChunk& out) {
  out = MuseParsedChunk{};
  flush_segment_body(out);
  header_buf_.clear();
}

ThinkTagStreamParser::ThinkTagStreamParser(bool start_inside_think)
    : in_think_(start_inside_think),
      close_tag_("</think>"),
      strip_open_think_nl_(start_inside_think) {}

void ThinkTagStreamParser::append_content(std::string_view sv, std::string& content_out) {
  if (sv.empty()) return;
  if (strip_post_think_nl_) {
    while (!sv.empty() && (sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
    if (!sv.empty()) strip_post_think_nl_ = false;
  }
  if (!sv.empty()) content_out.append(sv);
}

void ThinkTagStreamParser::append_reasoning(std::string_view sv, std::string& reasoning_out) {
  if (sv.empty()) return;
  if (strip_open_think_nl_) {
    if (!sv.empty() && sv.front() == '\r') sv.remove_prefix(1);
    if (!sv.empty() && sv.front() == '\n') sv.remove_prefix(1);
    if (!sv.empty()) strip_open_think_nl_ = false;
  }
  if (sv.empty()) return;
  if (!reasoning_seg_started_ && has_emitted_reasoning_) {
    reasoning_out += "\n\n";
  }
  reasoning_out.append(sv);
  has_emitted_reasoning_ = true;
  reasoning_seg_started_ = true;
}

void ThinkTagStreamParser::push(std::string_view chunk, std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  if (chunk.empty()) return;
  pending_.append(chunk);

  static constexpr std::string_view kOpenThink = "<think>";
  static constexpr std::string_view kOpenThought = "<thought>";

  while (!pending_.empty()) {
    if (in_think_) {
      const size_t cpos = pending_.find(close_tag_);
      if (cpos != std::string::npos) {
        append_reasoning(std::string_view(pending_).substr(0, cpos), reasoning_out);
        pending_.erase(0, cpos + close_tag_.size());
        in_think_ = false;
        reasoning_seg_started_ = false;
        strip_open_think_nl_ = false;
        strip_post_think_nl_ = true;
        continue;
      }
      size_t hold = 0;
      const size_t lim = std::min(pending_.size(), close_tag_.size() - 1);
      for (size_t h = lim; h > 0; --h) {
        if (std::memcmp(pending_.data() + (pending_.size() - h), close_tag_.data(), h) == 0) {
          hold = h;
          break;
        }
      }
      const size_t safe = pending_.size() - hold;
      if (safe > 0) {
        append_reasoning(std::string_view(pending_).substr(0, safe), reasoning_out);
        pending_.erase(0, safe);
      }
      return;
    }

    const size_t p1 = pending_.find(kOpenThink);
    const size_t p2 = pending_.find(kOpenThought);
    const size_t pos = std::min(p1, p2);
    if (pos != std::string::npos) {
      if (pos > 0) append_content(std::string_view(pending_).substr(0, pos), content_out);
      const bool is_thought = (p2 == pos);
      const size_t tag_len = is_thought ? kOpenThought.size() : kOpenThink.size();
      pending_.erase(0, pos + tag_len);
      in_think_ = true;
      close_tag_ = is_thought ? "</thought>" : "</think>";
      strip_open_think_nl_ = true;
      strip_post_think_nl_ = false;
      reasoning_seg_started_ = false;
      continue;
    }

    size_t hold = 0;
    for (std::string_view tag : {kOpenThink, kOpenThought}) {
      const size_t lim = std::min(pending_.size(), tag.size() - 1);
      for (size_t h = lim; h > hold; --h) {
        if (std::memcmp(pending_.data() + (pending_.size() - h), tag.data(), h) == 0) {
          hold = h;
          break;
        }
      }
    }
    const size_t safe = pending_.size() - hold;
    if (safe > 0) {
      append_content(std::string_view(pending_).substr(0, safe), content_out);
      pending_.erase(0, safe);
    }
    return;
  }
}

void ThinkTagStreamParser::push_token(int32_t tok_id, const ThinkSpecialIds& ids, tok::StreamDecoder& dec,
                                      std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  std::string_view special_tag;
  if (ids.think_open >= 0 && tok_id == ids.think_open) special_tag = "<think>";
  else if (ids.think_close >= 0 && tok_id == ids.think_close) special_tag = "</think>";
  else if (ids.thought_open >= 0 && tok_id == ids.thought_open) special_tag = "<thought>";
  else if (ids.thought_close >= 0 && tok_id == ids.thought_close) special_tag = "</thought>";

  if (!special_tag.empty()) {
    const std::string pre = dec.flush();
    std::string r1, c1, r2, c2;
    if (!pre.empty()) push(pre, r1, c1);
    push(special_tag, r2, c2);
    reasoning_out = r1 + r2;
    content_out = c1 + c2;
    return;
  }
  const std::string piece = dec.push(tok_id, /*skip_special=*/true);
  if (!piece.empty()) push(piece, reasoning_out, content_out);
}

void ThinkTagStreamParser::finish(std::string& reasoning_out, std::string& content_out) {
  reasoning_out.clear();
  content_out.clear();
  if (pending_.empty()) return;
  if (in_think_) {
    append_reasoning(pending_, reasoning_out);
  } else {
    append_content(pending_, content_out);
  }
  pending_.clear();
}

StopSequenceFilter::StopSequenceFilter(std::vector<std::string> stops) {
  for (auto& s : stops) {
    if (!s.empty()) stops_.push_back(std::move(s));
  }
}

bool StopSequenceFilter::push(std::string_view chunk, std::string& emit_out) {
  emit_out.clear();
  if (hit_) return true;
  if (stops_.empty()) {
    emit_out.assign(chunk);
    return false;
  }
  pending_.append(chunk);

  size_t best_pos = std::string::npos;
  size_t best_idx = 0;
  for (size_t i = 0; i < stops_.size(); ++i) {
    const size_t p = pending_.find(stops_[i]);
    if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
      best_pos = p;
      best_idx = i;
    }
  }
  if (best_pos != std::string::npos) {
    emit_out = pending_.substr(0, best_pos);
    matched_stop_ = stops_[best_idx];
    pending_.clear();
    hit_ = true;
    return true;
  }

  size_t max_hold = 0;
  for (const auto& st : stops_) {
    const size_t lim = std::min(pending_.size(), st.size() - 1);
    for (size_t h = lim; h > max_hold; --h) {
      if (std::memcmp(pending_.data() + (pending_.size() - h), st.data(), h) == 0) {
        max_hold = h;
        break;
      }
    }
  }

  const size_t safe_len = pending_.size() - max_hold;
  if (safe_len > 0) {
    emit_out = pending_.substr(0, safe_len);
    pending_.erase(0, safe_len);
  }
  return false;
}

std::string StopSequenceFilter::flush() {
  if (hit_) return {};
  std::string out = std::move(pending_);
  pending_.clear();
  return out;
}

int resolve_default_max_tokens() {
  const char* s = std::getenv("AXD_DEFAULT_MAX_TOKENS");
  if (!s || !*s) s = std::getenv("BXD_DEFAULT_MAX_TOKENS");
  if (!s || !*s) s = std::getenv("VXD_DEFAULT_MAX_TOKENS");
  if (s && *s) {
    char* endp = nullptr;
    const long v = std::strtol(s, &endp, 10);
    if (endp != s && (*endp == '\0' || std::isspace(static_cast<unsigned char>(*endp))) && v >= 1) {
      return static_cast<int>(std::min<long>(v, 1048576l));
    }
  }
  return 4096;
}

std::string resolve_catalog_model_id(const std::vector<ModelCatalogInfo>& catalog,
                                     std::string_view active_model_id,
                                     std::string_view requested,
                                     bool strict_match,
                                     bool allow_ollama_tag_strip) {
  const std::string_view req = trim_sv(requested);
  if (catalog.empty()) {
    if (!strict_match || req.empty() || req == "default" || req == active_model_id) {
      return std::string(active_model_id);
    }
    return {};
  }
  if (req.empty() || req == "default") {
    if (!active_model_id.empty()) return std::string(active_model_id);
    return catalog[0].id;
  }
  for (const auto& m : catalog) {
    if (m.id == req) return m.id;
  }
  const std::string req_lo = ascii_lower(req);
  for (const auto& m : catalog) {
    if (ascii_lower(m.id) == req_lo) return m.id;
  }
  // P1 #4: Never strip arbitrary `:tag` suffixes (e.g. `modelB:missing` must 404 and never unload live modelA!).
  // Only Ollama protocol endpoints permit stripping the canonical Ollama `:latest` default alias.
  if (allow_ollama_tag_strip && req_lo.size() > 7 && req_lo.ends_with(":latest")) {
    const std::string base_req = req_lo.substr(0, req_lo.size() - 7);
    for (const auto& m : catalog) {
      if (ascii_lower(m.id) == base_req) return m.id;
    }
  }
  if (!strict_match && catalog.size() == 1) {
    return catalog[0].id;
  }
  return {};
}

HealthEvaluation evaluate_server_health(bool loading,
                                        bool has_active,
                                        bool scheduler_healthy,
                                        std::string_view scheduler_fatal_error,
                                        std::string_view load_error,
                                        bool router_mode) {
  HealthEvaluation ev{};
  if (loading) {
    ev.http_status = 503;
    ev.status_text = "Service Unavailable";
    ev.status_label = "loading";
    return ev;
  }
  if (has_active && !scheduler_healthy) {
    ev.http_status = 503;
    ev.status_text = "Service Unavailable";
    ev.status_label = "unhealthy";
    ev.error_detail = scheduler_fatal_error.empty()
                          ? "Inference scheduler stopped after a fatal error"
                          : std::string(scheduler_fatal_error);
    return ev;
  }
  if (!has_active && !load_error.empty() && !router_mode) {
    ev.http_status = 500;
    ev.status_text = "Internal Server Error";
    ev.status_label = "error";
    ev.error_detail = std::string(load_error);
    return ev;
  }
  ev.http_status = 200;
  ev.status_text = "OK";
  ev.status_label = "ok";
  return ev;
}

RouterRuntimeCoordinator::RouterRuntimeCoordinator(bool router_mode) : router_mode_(router_mode) {}

void RouterRuntimeCoordinator::set_catalog(std::vector<ModelCatalogInfo> catalog) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  catalog_ = std::move(catalog);
  if (active_) {
    for (auto& m : catalog_) m.loaded = (m.id == active_->model_id);
  }
}

void RouterRuntimeCoordinator::set_loader(LoaderFn loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  loader_ = std::move(loader);
}

void RouterRuntimeCoordinator::install_runtime(std::unique_ptr<RuntimeState> rt) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
  active_ = std::move(rt);
  loading_.store(false);
  loading_model_.clear();
  load_error_.clear();
  for (auto& m : catalog_) m.loaded = (active_ && m.id == active_->model_id);
}

void RouterRuntimeCoordinator::mark_active_scheduler_fatal(const std::string& err_msg) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  if (active_) {
    active_->scheduler_fatal_msg = err_msg;
    active_->scheduler_healthy.store(false, std::memory_order_release);
  }
}

HealthEvaluation RouterRuntimeCoordinator::health() const {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  const bool has_active = (active_ != nullptr);
  const bool sched_ok = !has_active || active_->scheduler_healthy.load(std::memory_order_acquire);
  const std::string sched_err = has_active ? active_->scheduler_fatal_msg : std::string();
  return evaluate_server_health(loading_.load(), has_active, sched_ok, sched_err, load_error_, router_mode_);
}

std::string RouterRuntimeCoordinator::active_model_id() const {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  return active_ ? active_->model_id : std::string();
}

bool RouterRuntimeCoordinator::unload_model(int& http_status, std::string& err_out) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  if (!loader_) {
    http_status = 400;
    err_out = "Model unload is not available because no model loader is registered";
    return false;
  }
  active_.reset();
  for (auto& m : catalog_) m.loaded = false;
  http_status = 200;
  err_out.clear();
  return true;
}

bool RouterRuntimeCoordinator::swap_to_model_locked(const std::string& model_id,
                                                    int& http_status,
                                                    std::string& err_out) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  LoaderFn loader_copy;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    // Validate catalog membership BEFORE unloading any live model (P1-10)!
    bool in_cat = false;
    for (const auto& m : catalog_) {
      if (m.id == model_id) { in_cat = true; break; }
    }
    if (!in_cat) {
      http_status = 404;
      err_out = "Model not found in catalog: " + model_id;
      return false;
    }
    if (active_ && active_->model_id == model_id && active_->scheduler_healthy.load(std::memory_order_acquire)) {
      http_status = 200;
      return true;
    }
    loader_copy = loader_;
  }
  if (!loader_copy) {
    http_status = 400;
    err_out = "Dynamic model loading is not enabled on this server";
    return false;
  }
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(true);
    loading_model_ = model_id;
    load_error_.clear();
    active_.reset();
    for (auto& m : catalog_) m.loaded = false;
  }
  try {
    auto next = loader_copy(model_id);
    if (!next) {
      vx::fail("Loader returned null runtime for '{}'", model_id);
    }
    if (next->model_id.empty()) next->model_id = model_id;
    install_runtime(std::move(next));
    http_status = 200;
    return true;
  } catch (const std::exception& e) {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(false);
    loading_model_.clear();
    load_error_ = e.what();
    err_out = e.what();
    http_status = 500;
    return false;
  }
}

bool RouterRuntimeCoordinator::load_model(std::string_view requested_model,
                                          std::string& resolved_out,
                                          int& http_status,
                                          std::string& err_out) {
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    resolved_out = resolve_catalog_model_id(catalog_, active_ ? std::string_view(active_->model_id) : std::string_view(),
                                            requested_model, /*strict_match=*/true);
  }
  if (resolved_out.empty()) {
    http_status = 404;
    err_out = "Model not found in catalog: " + std::string(requested_model);
    return false;
  }
  return swap_to_model_locked(resolved_out, http_status, err_out);
}

bool RouterRuntimeCoordinator::acquire_for_request(std::string_view requested_model,
                                                   Lease& out_lease,
                                                   int& http_status,
                                                   std::string& err_out,
                                                   bool allow_ollama_tag_strip) {
  out_lease.release();
  while (true) {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (loading_.load()) {
      rlk.unlock();
      if (!router_mode_) {
        http_status = 503;
        err_out = "Model is still loading";
        return false;
      }
      {
        std::lock_guard<std::mutex> slk(swap_mu_);
      }
      continue;
    }

    if (active_) {
      if (!active_->scheduler_healthy.load(std::memory_order_acquire)) {
        err_out = "Scheduler unhealthy: " + active_->scheduler_fatal_msg;
        rlk.unlock();
        http_status = 503;
        return false;
      }
      if (!router_mode_ || !loader_) {
        out_lease = Lease(std::move(rlk), active_.get());
        http_status = 200;
        return true;
      }
      const std::string resolved = resolve_catalog_model_id(
          catalog_, active_->model_id, requested_model, /*strict_match=*/true, allow_ollama_tag_strip);
      if (resolved.empty()) {
        rlk.unlock();
        http_status = 404;
        err_out = "Model '" + std::string(requested_model) + "' not found";
        return false;
      }
      if (resolved == active_->model_id) {
        // Hold `rlk` continuously without releasing between active-model verification and inference!
        out_lease = Lease(std::move(rlk), active_.get());
        http_status = 200;
        return true;
      }
      rlk.unlock();
      if (!swap_to_model_locked(resolved, http_status, err_out)) {
        return false;
      }
      continue;
    }

    if (loader_) {
      const std::string resolved = resolve_catalog_model_id(
          catalog_, "", requested_model, /*strict_match=*/router_mode_, allow_ollama_tag_strip);
      if (resolved.empty()) {
        const bool empty_cat = catalog_.empty();
        rlk.unlock();
        http_status = empty_cat ? 503 : 404;
        err_out = empty_cat ? "No models available" : ("Model '" + std::string(requested_model) + "' not found");
        return false;
      }
      rlk.unlock();
      if (!swap_to_model_locked(resolved, http_status, err_out)) {
        return false;
      }
      continue;
    }

    err_out = !load_error_.empty() ? ("Model load failed: " + load_error_) : "No model loaded";
    rlk.unlock();
    http_status = 503;
    return false;
  }
}

#if defined(AXD_HAVE_CUDA)

namespace {

constexpr int kMaxConcurrentClients = 128;
constexpr size_t kMaxHttpBodyBytes = 64u << 20;
constexpr int kKeepAliveTimeoutMs = 15000;
constexpr int kKeepAliveMaxReqs = 100;

#if defined(_WIN32)
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void close_native_sock(NativeSock s) {
  if (s != kInvalidSock) ::closesocket(s);
}
struct WsaGuard {
  WsaGuard() {
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      vx::fail("WSAStartup(2.2) failed");
    }
  }
  ~WsaGuard() { ::WSACleanup(); }
};
void ensure_sockets_init() {
  static WsaGuard guard;
  (void)guard;
}
void set_socket_timeouts(NativeSock s, int timeout_ms) {
  const DWORD tv = static_cast<DWORD>(timeout_ms);
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
bool is_socket_disconnected(NativeSock s) {
  if (s == kInvalidSock) return true;
  WSAPOLLFD pfd{};
  pfd.fd = s;
  pfd.events = POLLRDNORM;
  const int rc = ::WSAPoll(&pfd, 1, 0);
  if (rc < 0) return true;
  if (rc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLRDNORM) {
    char b = 0;
    const int n = ::recv(s, &b, 1, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
      const int err = ::WSAGetLastError();
      if (err != WSAEWOULDBLOCK) return true;
    }
  }
  return false;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(NativeSock s) {
  if (s >= 0) ::close(s);
}
void ensure_sockets_init() {}
void set_socket_timeouts(NativeSock s, int timeout_ms) {
  struct timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
bool is_socket_disconnected(NativeSock s) {
  if (s < 0) return true;
  struct pollfd pfd{};
  pfd.fd = s;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc < 0) return (errno != EINTR);
  if (rc == 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char b = 0;
    const ssize_t n = ::recv(s, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}
#endif

bool send_all(NativeSock s, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
    const size_t rem = data.size() - off;
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<size_t>(rem, 1u << 20));
    const int n = ::send(s, data.data() + off, chunk, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = ::send(s, data.data() + off, rem, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(s, data.data() + off, rem, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_sse_chunk(NativeSock s, std::string_view payload, bool chunked) {
  if (payload.empty()) return true;
  if (!chunked) return send_all(s, payload);
  char hex_hdr[32];
  std::snprintf(hex_hdr, sizeof(hex_hdr), "%zx\r\n", payload.size());
  std::string framed;
  framed.reserve(std::strlen(hex_hdr) + payload.size() + 2);
  framed += hex_hdr;
  framed.append(payload);
  framed += "\r\n";
  return send_all(s, framed);
}

bool finish_sse_chunked(NativeSock s, bool chunked) {
  if (!chunked) return true;
  return send_all(s, "0\r\n\r\n");
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(tri >> 18) & 63u]);
    out.push_back(kTab[(tri >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTab[tri & 63u] : '=');
  }
  return out;
}

bool constant_time_equal(std::string_view a, std::string_view b) {
  volatile uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    diff |= static_cast<uint8_t>(static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i]));
  }
  return diff == 0;
}

bool verify_bearer_auth(std::string_view auth_header, std::string_view expected_key) {
  const std::string_view tr = trim_sv(auth_header);
  if (tr.size() < 7) return false;
  if (ascii_lower(tr.substr(0, 6)) != "bearer") return false;
  if (tr[6] != ' ' && tr[6] != '\t') return false;
  const std::string_view token = trim_sv(tr.substr(7));
  return constant_time_equal(token, expected_key);
}

bool verify_x_api_key_auth(std::string_view key_header, std::string_view expected_key) {
  const std::string_view tr = trim_sv(key_header);
  if (tr.empty()) return false;
  return constant_time_equal(tr, expected_key);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string http_version = "HTTP/1.1";
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view key_lower) const {
    for (const auto& kv : headers) {
      if (kv.first == key_lower) return kv.second;
    }
    return {};
  }
};

bool wants_keep_alive(const HttpRequest& req) {
  const std::string conn = ascii_lower(req.header("connection"));
  if (conn.find("close") != std::string::npos) return false;
  if (req.http_version == "HTTP/1.0") {
    return conn.find("keep-alive") != std::string::npos;
  }
  return true;
}

enum class HttpReadStatus : uint8_t {
  Ok = 0,
  Closed = 1,
  BadRequest = 2,
  PayloadTooLarge = 3,
};

HttpReadStatus read_http_request(NativeSock s, HttpRequest& req, std::string& carry_buf) {
  req = HttpRequest{};
  std::string raw = std::move(carry_buf);
  carry_buf.clear();
  raw.reserve(std::max<size_t>(4096, raw.size()));
  char buf[8192];
  size_t hdr_end = raw.find("\r\n\r\n");

  while (hdr_end == std::string::npos) {
    if (raw.size() > 65536) return HttpReadStatus::BadRequest;
#if defined(_WIN32)
    const int n = ::recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) return raw.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
  }

  const std::string_view hdr_block(raw.data(), hdr_end);
  const size_t line0_end = hdr_block.find("\r\n");
  const std::string_view req_line = (line0_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line0_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string::npos) return HttpReadStatus::BadRequest;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string::npos) return HttpReadStatus::BadRequest;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target_uri = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qpos = target_uri.find('?');
  if (qpos != std::string_view::npos) target_uri = target_uri.substr(0, qpos);
  req.path = std::string(target_uri);
  req.http_version = std::string(trim_sv(req_line.substr(sp2 + 1)));

  size_t cur = (line0_end == std::string::npos) ? hdr_block.size() : (line0_end + 2);
  std::string cl_seen;
  bool cl_conflict = false;
  while (cur < hdr_block.size()) {
    const size_t nl = hdr_block.find("\r\n", cur);
    const std::string_view line = (nl == std::string::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string k = ascii_lower(trim_sv(line.substr(0, colon)));
      std::string v(trim_sv(line.substr(colon + 1)));
      if (k == "content-length") {
        if (!cl_seen.empty() && cl_seen != v) cl_conflict = true;
        cl_seen = v;
      }
      req.headers.emplace_back(std::move(k), std::move(v));
    }
    if (nl == std::string::npos) break;
    cur = nl + 2;
  }
  if (cl_conflict) return HttpReadStatus::BadRequest;

  const size_t body_start = hdr_end + 4;
  std::string rem_buf = raw.substr(body_start);
  const std::string te = ascii_lower(req.header("transfer-encoding"));
  const bool is_chunked = (te.find("chunked") != std::string::npos);

  size_t target_len = 0;
  bool has_cl = false;
  if (!is_chunked && !cl_seen.empty()) {
    for (char ch : cl_seen) {
      if (ch < '0' || ch > '9') return HttpReadStatus::BadRequest;
    }
    errno = 0;
    char* endp = nullptr;
    const unsigned long long cl = std::strtoull(cl_seen.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0') return HttpReadStatus::PayloadTooLarge;
    if (cl > kMaxHttpBodyBytes) return HttpReadStatus::PayloadTooLarge;
    target_len = static_cast<size_t>(cl);
    has_cl = true;
  }

  // RFC 9110: reply `100 Continue` after validating headers/limits so curl/SDK large POST bodies proceed immediately.
  if (ascii_lower(req.header("expect")) == "100-continue") {
    if (!send_all(s, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::Closed;
  }

  if (is_chunked) {
    size_t p = 0;
    auto ensure_bytes = [&](size_t need_more_until) -> HttpReadStatus {
      while (rem_buf.size() < need_more_until) {
        if (rem_buf.size() > kMaxHttpBodyBytes + 65536) return HttpReadStatus::PayloadTooLarge;
#if defined(_WIN32)
        const int n = ::recv(s, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return HttpReadStatus::BadRequest;
        rem_buf.append(buf, static_cast<size_t>(n));
      }
      return HttpReadStatus::Ok;
    };
    while (true) {
      size_t crlf = rem_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        const auto st = ensure_bytes(rem_buf.size() + 1);
        if (st != HttpReadStatus::Ok) return st;
        crlf = rem_buf.find("\r\n", p);
      }
      std::string_view size_line = trim_sv(std::string_view(rem_buf).substr(p, crlf - p));
      if (const size_t semi = size_line.find(';'); semi != std::string_view::npos) {
        size_line = trim_sv(size_line.substr(0, semi));
      }
      if (size_line.empty()) return HttpReadStatus::BadRequest;
      for (char ch : size_line) {
        if (!std::isxdigit(static_cast<unsigned char>(ch))) return HttpReadStatus::BadRequest;
      }
      errno = 0;
      char* endp = nullptr;
      const std::string hex_str(size_line);
      const unsigned long long chunk_sz = std::strtoull(hex_str.c_str(), &endp, 16);
      if (errno == ERANGE || !endp || *endp != '\0' || chunk_sz > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      p = crlf + 2;
      if (chunk_sz == 0) {
        // Consume optional trailers + terminating CRLF so pipelined Keep-Alive requests align cleanly.
        while (true) {
          size_t tr_crlf = rem_buf.find("\r\n", p);
          while (tr_crlf == std::string::npos) {
            const auto st = ensure_bytes(rem_buf.size() + 1);
            if (st != HttpReadStatus::Ok) return st;
            tr_crlf = rem_buf.find("\r\n", p);
          }
          const bool empty_line = (tr_crlf == p);
          p = tr_crlf + 2;
          if (empty_line) break;
        }
        if (p < rem_buf.size()) carry_buf = rem_buf.substr(p);
        break;
      }
      if (req.body.size() + static_cast<size_t>(chunk_sz) > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      const auto st = ensure_bytes(p + static_cast<size_t>(chunk_sz) + 2);
      if (st != HttpReadStatus::Ok) return st;
      req.body.append(rem_buf.data() + p, static_cast<size_t>(chunk_sz));
      p += static_cast<size_t>(chunk_sz) + 2;
    }
    return HttpReadStatus::Ok;
  }

  if (has_cl) {
    while (rem_buf.size() < target_len) {
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return HttpReadStatus::BadRequest;
      rem_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = rem_buf.substr(0, target_len);
    if (rem_buf.size() > target_len) carry_buf = rem_buf.substr(target_len);
  } else if (!rem_buf.empty()) {
    carry_buf = std::move(rem_buf);
  }
  return HttpReadStatus::Ok;
}

void append_cors_headers(std::string& hdr, std::string_view cors_origin) {
  hdr += "Access-Control-Allow-Origin: ";
  hdr.append(cors_origin.empty() ? std::string_view("*") : cors_origin);
  hdr += "\r\n";
  hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
  hdr += "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n";
}

std::string build_stream_http_headers(std::string_view content_type,
                                      bool chunked_keep_alive,
                                      std::string_view cors_origin = "*") {
  std::string hdr;
  hdr.reserve(360);
  hdr += "HTTP/1.1 200 OK\r\n";
  hdr += "Content-Type: ";
  hdr.append(content_type);
  hdr += "\r\nCache-Control: no-cache\r\n";
  if (chunked_keep_alive) {
    hdr += "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\nKeep-Alive: timeout=15, max=100\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  hdr += "X-Accel-Buffering: no\r\n";
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  return hdr;
}

bool send_http_response(NativeSock s,
                        int status_code,
                        std::string_view status_text,
                        std::string_view content_type,
                        std::string_view body,
                        bool head_only = false,
                        bool keep_alive = false,
                        std::string_view cors_origin = "*") {
  std::string hdr;
  hdr.reserve(400 + (head_only ? 0 : body.size()));
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  if (keep_alive) {
    hdr += "Connection: keep-alive\r\n";
    hdr += "Keep-Alive: timeout=15, max=100\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  if (!head_only) hdr.append(body);
  return send_all(s, hdr);
}

bool send_json_error(NativeSock s, int status_code, std::string_view status_text, std::string_view message,
                     bool keep_alive = false, std::string_view cors_origin = "*") {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  jw.key("code").value(status_code);
  jw.end_object();
  jw.end_object();
  return send_http_response(s, status_code, status_text, "application/json; charset=utf-8", jw.str(),
                            false, keep_alive, cors_origin);
}

bool send_anthropic_error(NativeSock s, int status_code, std::string_view status_text, std::string_view message,
                          bool keep_alive = false, std::string_view cors_origin = "*") {
  const char* etype = (status_code == 401)
                          ? "authentication_error"
                          : ((status_code == 404)
                                 ? "not_found_error"
                                 : ((status_code >= 500) ? "api_error" : "invalid_request_error"));
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("error");
  jw.key("error").begin_object();
  jw.key("type").value(etype);
  jw.key("message").value(message);
  jw.end_object();
  jw.end_object();
  return send_http_response(s, status_code, status_text, "application/json; charset=utf-8", jw.str(),
                            false, keep_alive, cors_origin);
}

void write_chat_token_logprob_item(vx::JsonWriter& jw, const tok::Tokenizer& tok, const spec::TokenLogprobInfo& info) {
  const std::string bytes = tok.token_to_bytes(info.token_id);
  jw.begin_object();
  jw.key("token").value(bytes);
  jw.key("logprob").value(static_cast<double>(info.logprob));
  jw.key("bytes").begin_array();
  for (unsigned char b : bytes) jw.value(static_cast<int64_t>(b));
  jw.end_array();
  jw.key("top_logprobs").begin_array();
  for (const auto& t : info.top_logprobs) {
    const std::string tb = tok.token_to_bytes(t.id);
    jw.begin_object();
    jw.key("token").value(tb);
    jw.key("logprob").value(static_cast<double>(t.logprob));
    jw.key("bytes").begin_array();
    for (unsigned char b : tb) jw.value(static_cast<int64_t>(b));
    jw.end_array();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
}

void write_usage_and_telemetry(vx::JsonWriter& jw,
                               int prompt_tokens,
                               int completion_tokens,
                               const spec::SpecResult& res) {
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(prompt_tokens);
  jw.key("completion_tokens").value(completion_tokens);
  jw.key("total_tokens").value(prompt_tokens + completion_tokens);
  jw.key("prompt_tokens_details").begin_object();
  jw.key("cached_tokens").value(res.reused_prefix_tokens);
  jw.end_object();
  jw.end_object();

  jw.key("timings").begin_object();
  jw.key("cache_n").value(res.reused_prefix_tokens);
  jw.key("prompt_n").value(res.prefilled_tokens);
  jw.key("prompt_ms").value(res.prefill_ms);
  jw.key("predicted_n").value(completion_tokens);
  jw.key("predicted_ms").value(res.gen_ms);
  jw.key("predicted_per_second").value(res.tok_per_sec());
  jw.end_object();

  jw.key("meta_info").begin_object();
  jw.key("reused_prefix_tokens").value(res.reused_prefix_tokens);
  jw.key("prefilled_tokens").value(res.prefilled_tokens);
  jw.key("prefill_ms").value(res.prefill_ms);
  jw.key("decode_ms").value(res.gen_ms);
  jw.key("draft_ms").value(res.draft_ms);
  jw.key("decode_tok_per_s").value(res.tok_per_sec());
  jw.key("spec_verify_ct").value(res.rounds);
  jw.key("spec_accept_length").value(res.mean_tau());
  jw.end_object();
}

uint64_t fnv1a_hash_bytes(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) {
  uint64_t h = seed;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t hash_image_source_key(std::string_view src, bool allow_local_files) {
  uint64_t h = fnv1a_hash_bytes(src.data(), src.size());
  if (allow_local_files && !src.starts_with("data:") && !src.starts_with("http://") && !src.starts_with("https://")) {
    std::error_code ec;
    const std::filesystem::path p = vx::platform::utf8_path(src);
    const auto sz = std::filesystem::file_size(p, ec);
    if (!ec) h = fnv1a_hash_bytes(&sz, sizeof(sz), h);
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (!ec) {
      const auto ticks = mt.time_since_epoch().count();
      h = fnv1a_hash_bytes(&ticks, sizeof(ticks), h);
    }
  }
  return h;
}

void extract_message_content(const JsonValue* content_val,
                             std::string& out_text,
                             std::vector<std::string>& out_images) {
  out_text.clear();
  out_images.clear();
  if (!content_val || content_val->is_null()) return;
  if (content_val->is_string()) {
    out_text = content_val->str;
    return;
  }
  if (content_val->is_array()) {
    for (const auto& part : content_val->arr) {
      if (part.is_string()) {
        out_text += part.str;
      } else if (part.is_object()) {
        const auto* tp = part.find("type");
        const std::string tstr = tp ? tp->as_string("text") : "text";
        if (tstr == "text" || tstr == "input_text" || tstr == "output_text") {
          const auto* tx = part.find("text");
          if (tx && tx->is_string()) out_text += tx->str;
        } else if (tstr == "image_url" || tstr == "image" || tstr == "input_image") {
          std::string src;
          if (const auto* iu = part.find("image_url")) {
            if (iu->is_string()) src = iu->str;
            else if (iu->is_object()) {
              if (const auto* u = iu->find("url"); u && u->is_string()) src = u->str;
            }
          }
          if (src.empty()) {
            if (const auto* u = part.find("url"); u && u->is_string()) src = u->str;
            else if (const auto* im = part.find("image"); im && im->is_string()) src = im->str;
          }
          if (!src.empty()) {
            out_text += kImagePlaceholderSentinel;
            out_images.push_back(std::move(src));
          }
        }
      }
    }
  }
}

bool parse_sampling_params(const JsonValue& body,
                           spec::SpecConfig& scfg,
                           int& max_tokens_out,
                           std::string& err_out) {
  scfg.temperature = 0.0f;
  if (const JsonValue* tv = body.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number()) { err_out = "'temperature' must be a number"; return false; }
    const double d = tv->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d > 2.0) {
      err_out = "'temperature' must be finite and in [0.0, 2.0]";
      return false;
    }
    scfg.temperature = static_cast<float>(d);
  }

  scfg.top_p = 1.0f;
  if (const JsonValue* pv = body.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number()) { err_out = "'top_p' must be a number"; return false; }
    const double d = pv->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 1.0) {
      err_out = "'top_p' must be finite and in (0.0, 1.0]";
      return false;
    }
    scfg.top_p = static_cast<float>(d);
  }

  scfg.top_k = 0;
  if (const JsonValue* kv = body.find("top_k"); kv && !kv->is_null()) {
    if (!kv->is_number()) { err_out = "'top_k' must be an integer"; return false; }
    const int64_t k = kv->as_int64(0);
    if (k < 0) { err_out = "'top_k' must be >= 0"; return false; }
    scfg.top_k = static_cast<int>(std::min<int64_t>(k, 1000000));
  }

  scfg.min_p = 0.0f;
  if (const JsonValue* mp = body.find("min_p"); mp && !mp->is_null()) {
    if (!mp->is_number()) { err_out = "'min_p' must be a number"; return false; }
    const double d = mp->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d >= 1.0) {
      err_out = "'min_p' must be finite and in [0.0, 1.0)";
      return false;
    }
    scfg.min_p = static_cast<float>(d);
  }

  scfg.presence_penalty = 0.0f;
  if (const JsonValue* pp = body.find("presence_penalty"); pp && !pp->is_null()) {
    if (!pp->is_number()) { err_out = "'presence_penalty' must be a number"; return false; }
    const double d = pp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'presence_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.presence_penalty = static_cast<float>(d);
  }

  scfg.frequency_penalty = 0.0f;
  if (const JsonValue* fp = body.find("frequency_penalty"); fp && !fp->is_null()) {
    if (!fp->is_number()) { err_out = "'frequency_penalty' must be a number"; return false; }
    const double d = fp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'frequency_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    scfg.frequency_penalty = static_cast<float>(d);
  }

  scfg.repetition_penalty = 1.0f;
  if (const JsonValue* rp = body.find("repetition_penalty"); rp && !rp->is_null()) {
    if (!rp->is_number()) { err_out = "'repetition_penalty' must be a number"; return false; }
    const double d = rp->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 10.0) {
      err_out = "'repetition_penalty' must be finite and in (0.0, 10.0]";
      return false;
    }
    scfg.repetition_penalty = static_cast<float>(d);
  }

  scfg.logit_bias.clear();
  if (const JsonValue* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) { err_out = "'logit_bias' must be an object"; return false; }
    for (const auto& [k, v] : lb->obj) {
      if (!v.is_number()) { err_out = "'logit_bias' values must be numbers"; return false; }
      const double b = v.as_double(0.0);
      if (!std::isfinite(b) || b < -100.0 || b > 100.0) {
        err_out = "'logit_bias' values must be in [-100.0, 100.0]";
        return false;
      }
      errno = 0;
      char* endp = nullptr;
      const long long tid = std::strtoll(k.c_str(), &endp, 10);
      if (errno != 0 || !endp || *endp != '\0' || tid < 0 || tid > 10000000) {
        err_out = "'logit_bias' keys must be valid non-negative integer token IDs";
        return false;
      }
      scfg.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(b));
    }
  }

  max_tokens_out = resolve_default_max_tokens();
  const JsonValue* mt = body.find("max_completion_tokens");
  if (!mt || mt->is_null()) mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    if (!mt->is_number()) { err_out = "'max_tokens' must be a positive integer"; return false; }
    const int64_t m = mt->as_int64(-1);
    if (m < 1) { err_out = "'max_tokens' must be >= 1"; return false; }
    max_tokens_out = static_cast<int>(std::min<int64_t>(m, 1048576));
  }

  if (const JsonValue* sv = body.find("seed"); sv && sv->is_number()) {
    scfg.seed = static_cast<uint64_t>(sv->as_int64(42));
  } else if (scfg.temperature > 0.0f) {
    scfg.seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    scfg.seed = 42;
  }
  return true;
}

int32_t resolve_control_token_id(const tok::Tokenizer& tok, std::string_view token_str) {
  // Only match exact vocabulary special/control tokens; NEVER split unrecognized strings into ordinary pieces!
  return tok.find_token_id(token_str);
}

}  // namespace

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<std::shared_ptr<const vision::VisionEncodeResult>>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (!img) vx::fail("vision: null encoded image entry");
    if (img->num_merged_tokens <= 0 || img->text_hidden_size <= 0 ||
        img->embeds_f32.size() < static_cast<size_t>(img->num_merged_tokens) * static_cast<size_t>(img->text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img->num_merged_tokens, img->text_hidden_size, img->embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img->num_merged_tokens + 2);
  }
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = *encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
          img.text_hidden_size,
          img.embeds_f32.size(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) {
    if (img.num_merged_tokens <= 0 || img.text_hidden_size <= 0 ||
        img.embeds_f32.size() < static_cast<size_t>(img.num_merged_tokens) * static_cast<size_t>(img.text_hidden_size)) {
      vx::fail("vision: malformed encoded image buffer (tokens={}, hidden={}, elems={})",
               img.num_merged_tokens, img.text_hidden_size, img.embeds_f32.size());
    }
    total_extra += static_cast<size_t>(img.num_merged_tokens + 2);
  }
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
          img.text_hidden_size,
          img.embeds_f32.size(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

struct OpenAIServer::ActiveRuntime {
  LoadedModelRuntime rt;
  std::vector<int32_t> extra_eos_ids;
  std::vector<int32_t> all_end_toks;
  int32_t start_tok_id = -1;
  int32_t thought_end_tok_id = -1;
  int32_t content_start_tok_id = -1;
  Gemma4ControlTokens gemma4_ctrl;
  ThinkSpecialIds think_ids;
  std::mutex trie_mu;
  std::shared_ptr<const spec::VocabByteTrie> vocab_trie;
  std::mutex vision_mu;
  std::vector<std::pair<uint64_t, std::shared_ptr<const vision::VisionEncodeResult>>> vision_lru;
  // Declared LAST so its worker thread stops and joins BEFORE `rt.owner_keepalive` releases GPU/tokenizer memory!
  std::unique_ptr<spec::ContinuousBatchScheduler> scheduler;

  ActiveRuntime(LoadedModelRuntime loaded, const ServerConfig& cfg) : rt(std::move(loaded)) {
    if (!rt.target || !rt.tokenizer) {
      vx::fail("OpenAIServer: LoadedModelRuntime requires non-null target and tokenizer");
    }
    if (rt.companion_drafter && rt.companion_drafter->spec().n_vocab != rt.target->spec().n_vocab) {
      vx::fail("OpenAIServer: companion drafter n_vocab ({}) != target n_vocab ({})",
               rt.companion_drafter->spec().n_vocab, rt.target->spec().n_vocab);
    }
    if (rt.vision_encoder && rt.vision_encoder->spec().text_hidden_size != rt.target->spec().n_embd) {
      vx::fail("OpenAIServer: vision encoder text_hidden_size ({}) != target n_embd ({})",
               rt.vision_encoder->spec().text_hidden_size, rt.target->spec().n_embd);
    }
    if (rt.family_name.empty()) {
      rt.family_name = model::family_name(rt.target->spec().family);
    }
    if (rt.max_context <= 0) rt.max_context = cfg.max_context;
    if (rt.default_spec_window <= 0) rt.default_spec_window = cfg.default_spec_window;
    const auto& tok = *rt.tokenizer;
    const auto fam = rt.target->spec().family;
    if (fam == model::Family::MuseGlimmer) {
      start_tok_id = resolve_control_token_id(tok, "<|start|>");
      thought_end_tok_id = resolve_control_token_id(tok, "<|eom|>");
      content_start_tok_id = resolve_control_token_id(tok, "<|message|>");
    } else if (fam == model::Family::Gemma4) {
      gemma4_ctrl.channel_open_id = resolve_control_token_id(tok, "<|channel>");
      gemma4_ctrl.channel_close_id = resolve_control_token_id(tok, "<channel|>");
      gemma4_ctrl.tool_call_open_id = resolve_control_token_id(tok, "<|tool_call>");
      gemma4_ctrl.tool_call_close_id = resolve_control_token_id(tok, "<tool_call|>");
      gemma4_ctrl.tool_resp_open_id = resolve_control_token_id(tok, "<|tool_response>");
      gemma4_ctrl.tool_resp_close_id = resolve_control_token_id(tok, "<tool_response|>");
      gemma4_ctrl.quote_escape_id = resolve_control_token_id(tok, "<|\"|>");
      thought_end_tok_id = gemma4_ctrl.channel_close_id;
    }
    think_ids = ThinkSpecialIds::resolve(tok);
    extra_eos_ids = collect_model_extra_eos(rt.target->spec(), tok);
    all_end_toks = extra_eos_ids;
    if (tok.eos_id() >= 0 &&
        std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
      all_end_toks.push_back(tok.eos_id());
    }
    scheduler = std::make_unique<spec::ContinuousBatchScheduler>(
        *rt.target, rt.companion_drafter, rt.dflash_drafter, cfg.prefill_chunk_size);
  }

  ~ActiveRuntime() {
    if (scheduler) {
      scheduler->stop();
      scheduler.reset();
    }
  }
};

OpenAIServer::OpenAIServer(ServerConfig cfg)
    : cfg_(std::move(cfg)),
      server_start_unix_(static_cast<int64_t>(std::time(nullptr))),
      response_store_(std::make_unique<ResponseStateStore>()) {}

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : OpenAIServer(std::move(cfg)) {
  LoadedModelRuntime rt;
  rt.model_id = cfg_.model_id;
  rt.family_name = model::family_name(target.spec().family);
  rt.max_context = cfg_.max_context;
  rt.default_spec_window = cfg_.default_spec_window;
  rt.loaded_unix = server_start_unix_;
  rt.target = &target;
  rt.companion_drafter = companion_drafter;
  rt.dflash_drafter = dflash_drafter;
  rt.vision_encoder = vision_encoder;
  rt.tokenizer = &tokenizer;
  install_runtime(std::move(rt));
}

OpenAIServer::~OpenAIServer() {
  request_stop();
  {
    std::unique_lock<std::mutex> lk(clients_mu_);
    clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
  }
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
}

void OpenAIServer::set_model_catalog(std::vector<ModelCatalogInfo> catalog) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  catalog_ = std::move(catalog);
  if (active_) {
    bool found = false;
    for (auto& m : catalog_) {
      m.loaded = (m.id == active_->rt.model_id);
      if (m.loaded) {
        found = true;
        m.context_length = active_->rt.max_context;
        m.has_vision = (active_->rt.vision_encoder != nullptr);
        m.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      }
    }
    if (!found && !active_->rt.model_id.empty()) {
      ModelCatalogInfo mi;
      mi.id = active_->rt.model_id;
      mi.family = active_->rt.family_name;
      mi.quant = active_->rt.quant_name;
      mi.size_bytes = active_->rt.size_bytes;
      mi.vram_bytes = active_->rt.vram_bytes;
      mi.context_length = active_->rt.max_context;
      mi.loaded = true;
      mi.has_vision = (active_->rt.vision_encoder != nullptr);
      mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      catalog_.insert(catalog_.begin(), std::move(mi));
    }
  }
}

void OpenAIServer::set_model_loader(RouterModelLoader loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  router_loader_ = std::move(loader);
}

void OpenAIServer::set_loading_state(bool loading, std::string pending_model, std::string load_error) {
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  loading_.store(loading);
  loading_model_ = std::move(pending_model);
  load_error_ = std::move(load_error);
}

bool OpenAIServer::load_initial_runtime(const std::string& model_id,
                                        std::function<LoadedModelRuntime()> loader,
                                        std::string& err_out) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(true);
    loading_model_ = model_id;
    load_error_.clear();
  }
  try {
    LoadedModelRuntime loaded = loader();
    if (loaded.model_id.empty()) loaded.model_id = model_id;
    install_runtime(std::move(loaded));
    return true;
  } catch (const std::exception& e) {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(false);
    loading_model_.clear();
    load_error_ = e.what();
    err_out = e.what();
    return false;
  }
}

void OpenAIServer::install_runtime(LoadedModelRuntime rt) {
  auto next = std::make_unique<ActiveRuntime>(std::move(rt), cfg_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
  active_ = std::move(next);
  cfg_.model_id = active_->rt.model_id;
  cfg_.max_context = active_->rt.max_context;
  loading_.store(false);
  loading_model_.clear();
  load_error_.clear();
  bool found = false;
  for (auto& m : catalog_) {
    m.loaded = (m.id == active_->rt.model_id);
    if (m.loaded) {
      found = true;
      m.context_length = active_->rt.max_context;
      m.family = active_->rt.family_name;
      if (!active_->rt.quant_name.empty()) m.quant = active_->rt.quant_name;
      m.has_vision = (active_->rt.vision_encoder != nullptr);
      m.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
      if (active_->rt.vram_bytes > 0) m.vram_bytes = active_->rt.vram_bytes;
    }
  }
  if (!found && !active_->rt.model_id.empty()) {
    ModelCatalogInfo mi;
    mi.id = active_->rt.model_id;
    mi.family = active_->rt.family_name;
    mi.quant = active_->rt.quant_name;
    mi.size_bytes = active_->rt.size_bytes;
    mi.vram_bytes = active_->rt.vram_bytes;
    mi.context_length = active_->rt.max_context;
    mi.loaded = true;
    mi.has_vision = (active_->rt.vision_encoder != nullptr);
    mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
    catalog_.push_back(std::move(mi));
  }
}

void OpenAIServer::unload_runtime() {
  std::lock_guard<std::mutex> slk(swap_mu_);
  std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
  active_.reset();
  for (auto& m : catalog_) m.loaded = false;
}

void OpenAIServer::request_stop() {
  stop_requested_.store(true);
  const uintptr_t raw = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (raw != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(raw));
  }
}

std::string OpenAIServer::resolve_catalog_model_id_unlocked(std::string_view requested,
                                                            bool strict_match,
                                                            bool allow_ollama_tag_strip) const {
  return resolve_catalog_model_id(
      catalog_, active_ ? std::string_view(active_->rt.model_id) : std::string_view(),
      requested, strict_match, allow_ollama_tag_strip);
}

std::vector<ModelCatalogInfo> OpenAIServer::snapshot_catalog_unlocked() const {
  std::vector<ModelCatalogInfo> out = catalog_;
  if (out.empty() && active_) {
    ModelCatalogInfo mi;
    mi.id = active_->rt.model_id;
    mi.family = active_->rt.family_name;
    mi.quant = active_->rt.quant_name;
    mi.size_bytes = active_->rt.size_bytes;
    mi.vram_bytes = active_->rt.vram_bytes;
    mi.context_length = active_->rt.max_context;
    mi.loaded = true;
    mi.has_vision = (active_->rt.vision_encoder != nullptr);
    mi.has_drafter = (active_->rt.dflash_drafter != nullptr || active_->rt.companion_drafter != nullptr);
    out.push_back(std::move(mi));
  }
  return out;
}

bool OpenAIServer::ensure_model_loaded_locked_swap(const std::string& model_id,
                                                   std::string& err_out,
                                                   int* out_http_status) {
  if (out_http_status) *out_http_status = 500;
  std::lock_guard<std::mutex> slk(swap_mu_);
  RouterModelLoader loader_copy;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    // P1-10: Verify `model_id` exists in `catalog_` BEFORE unloading any currently serving live model!
    bool in_catalog = false;
    for (const auto& m : catalog_) {
      if (m.id == model_id) { in_catalog = true; break; }
    }
    if (!in_catalog) {
      if (out_http_status) *out_http_status = 404;
      err_out = "Model not found in catalog: " + model_id;
      return false;
    }
    if (active_ && active_->rt.model_id == model_id && active_->scheduler && active_->scheduler->is_healthy()) {
      if (out_http_status) *out_http_status = 200;
      return true;
    }
    loader_copy = router_loader_;
  }
  if (!loader_copy) {
    if (out_http_status) *out_http_status = 400;
    err_out = "Dynamic model loading is not enabled on this server";
    return false;
  }

  // Drain in-flight requests (via exclusive `runtime_mu_` lock) and free previous GPU VRAM BEFORE loading next model!
  {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(true);
    loading_model_ = model_id;
    load_error_.clear();
    active_.reset();
    for (auto& m : catalog_) m.loaded = false;
  }

  try {
    LoadedModelRuntime loaded = loader_copy(model_id);
    if (loaded.model_id.empty()) loaded.model_id = model_id;
    install_runtime(std::move(loaded));
    if (out_http_status) *out_http_status = 200;
    return true;
  } catch (const std::exception& e) {
    std::unique_lock<std::shared_mutex> ulk(runtime_mu_);
    loading_.store(false);
    loading_model_.clear();
    load_error_ = e.what();
    err_out = e.what();
    if (out_http_status) *out_http_status = 500;
    return false;
  }
}

bool OpenAIServer::ensure_model_for_request(uintptr_t sock_handle,
                                            std::string_view requested_model,
                                            bool keep_alive,
                                            std::shared_lock<std::shared_mutex>& out_lock,
                                            ActiveRuntime*& out_rt,
                                            bool anthropic_error_format,
                                            bool allow_ollama_tag_strip) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  auto send_err = [&](int code, std::string_view text, std::string_view msg) -> bool {
    if (anthropic_error_format) {
      return send_anthropic_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
    }
    return send_json_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
  };
  out_rt = nullptr;

  while (true) {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (loading_.load()) {
      rlk.unlock();
      if (!cfg_.router_mode) {
        (void)send_err(503, "Service Unavailable",
                       "Model is still loading into GPU VRAM; retry once /health returns 200");
        return false;
      }
      // In Router Mode, serialize behind the active startup/swap load under `swap_mu_` so we never
      // launch a concurrent second GPU load while VRAM is still being allocated by the first load.
      {
        std::lock_guard<std::mutex> slk(swap_mu_);
      }
      if (stop_requested_.load()) return false;
      continue;
    }

    if (active_) {
      if (!active_->scheduler || !active_->scheduler->is_healthy()) {
        const std::string fe = active_->scheduler ? active_->scheduler->fatal_error() : "Scheduler unavailable";
        rlk.unlock();
        (void)send_err(503, "Service Unavailable", "Inference scheduler unhealthy: " + fe);
        return false;
      }
      if (!cfg_.router_mode || !router_loader_) {
        out_rt = active_.get();
        out_lock = std::move(rlk);
        return true;
      }
      // Strict catalog resolution in Router Mode (P1-10 + P1 #4): unknown model returns 404 without unloading live model!
      const std::string resolved =
          resolve_catalog_model_id_unlocked(requested_model, /*strict_match=*/true, allow_ollama_tag_strip);
      if (resolved.empty()) {
        std::string avail;
        for (size_t i = 0; i < catalog_.size(); ++i) {
          if (i) avail += ", ";
          avail += catalog_[i].id;
        }
        rlk.unlock();
        (void)send_err(404, "Not Found",
                       "Model '" + std::string(requested_model) + "' not found. Available: " + avail);
        return false;
      }
      if (resolved == active_->rt.model_id) {
        // CX P1 #7: Keep `rlk` held continuously from active-model check through inference completion!
        out_rt = active_.get();
        out_lock = std::move(rlk);
        return true;
      }
      rlk.unlock();
      std::string err;
      int http_code = 500;
      if (!ensure_model_loaded_locked_swap(resolved, err, &http_code)) {
        (void)send_err(http_code, http_code == 404 ? "Not Found" : "Internal Server Error",
                       "Failed to load model '" + resolved + "': " + err);
        return false;
      }
      continue;
    }

    if (router_loader_) {
      const std::string resolved =
          resolve_catalog_model_id_unlocked(requested_model, /*strict_match=*/cfg_.router_mode, allow_ollama_tag_strip);
      if (resolved.empty()) {
        const bool empty_cat = catalog_.empty();
        rlk.unlock();
        (void)send_err(empty_cat ? 503 : 404,
                       empty_cat ? "Service Unavailable" : "Not Found",
                       empty_cat ? "No models discovered in --models-dir"
                                 : ("Model '" + std::string(requested_model) + "' not found"));
        return false;
      }
      rlk.unlock();
      std::string err;
      int http_code = 500;
      if (!ensure_model_loaded_locked_swap(resolved, err, &http_code)) {
        (void)send_err(http_code, http_code == 404 ? "Not Found" : "Internal Server Error",
                       "Failed to load model '" + resolved + "': " + err);
        return false;
      }
      continue;
    }

    const std::string msg = !load_error_.empty() ? ("Model load failed: " + load_error_)
                                                 : "Model is still loading into GPU VRAM";
    rlk.unlock();
    (void)send_err(503, "Service Unavailable", msg);
    return false;
  }
}

void OpenAIServer::bind_listening_socket() {
  if (listen_sock_.load() != ~static_cast<uintptr_t>(0)) return;
  if (stop_requested_.load()) return;
  ensure_sockets_init();

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_PASSIVE;

  const std::string port_str = std::to_string(cfg_.port);
  const char* node = (cfg_.host.empty() || cfg_.host == "*") ? "0.0.0.0" : cfg_.host.c_str();
  struct addrinfo* res_ai = nullptr;
  const int gai = ::getaddrinfo(node, port_str.c_str(), &hints, &res_ai);
  if (gai != 0 || !res_ai) {
    vx::fail("OpenAIServer: getaddrinfo({}:{}) failed (rc={})", node, cfg_.port, gai);
  }

  NativeSock lsock = kInvalidSock;
  for (struct addrinfo* ai = res_ai; ai != nullptr; ai = ai->ai_next) {
    NativeSock cand = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (cand == kInvalidSock) continue;

    int opt = 1;
#if defined(_WIN32)
    (void)::setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    (void)::setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    if (ai->ai_family == AF_INET6 && cfg_.host == "::") {
      int v6only = 0;
#if defined(_WIN32)
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6only), sizeof(v6only));
#else
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
#endif
    }
    if (::bind(cand, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0 && ::listen(cand, 128) == 0) {
      lsock = cand;
      break;
    }
    close_native_sock(cand);
  }
  ::freeaddrinfo(res_ai);

  if (lsock == kInvalidSock) {
    vx::fail("OpenAIServer: bind/listen({}:{}) failed (port already in use?)", cfg_.host, cfg_.port);
  }

  listen_sock_.store(static_cast<uintptr_t>(lsock));

  int slots = 1;
  bool paged_kv = false;
  const char* kv_str = "loading";
  size_t cat_count = 0;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat_count = catalog_.size();
    if (active_ && active_->rt.target) {
      slots = active_->rt.target->max_slots();
      paged_kv = active_->rt.target->uses_paged_kv();
      kv_str = active_->rt.target->uses_fp4_kv()
                   ? "fp4"
                   : (active_->rt.target->uses_int8_kv() ? "int8" : "fp16");
    }
  }

  const std::string router_str =
      cfg_.router_mode ? (", router_models=" + std::to_string(cat_count)) : std::string();
  std::printf("[SERVER] AmpereXceed-Dense v0.8.1 Multi-Protocol Server listening on http://%s:%u (max_slots=%d%s, kv=%s%s)\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port), slots,
              paged_kv ? ", Paged+RadixKV" : "", kv_str, router_str.c_str());
  std::printf("[SERVER]   * WebUI Playground : http://%s:%u/ (or /ui)\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * OpenAI APIs      : /v1/chat/completions, /v1/responses, /v1/completions, /v1/embeddings, /v1/models\n");
  std::printf("[SERVER]   * Anthropic API    : /v1/messages, /v1/messages/count_tokens (Claude Code zero-proxy)\n");
  std::printf("[SERVER]   * Ollama API       : /api/chat, /api/generate, /api/tags, /api/ps, /api/show, /api/version\n");
  std::printf("[SERVER]   * Ops & Telemetry  : /health, /props, /slots, /metrics, /tokenize, /detokenize\n");
  std::fflush(stdout);
}

void OpenAIServer::serve_forever() {
  bind_listening_socket();
  const NativeSock lsock = static_cast<NativeSock>(listen_sock_.load());
  if (lsock == kInvalidSock) return;

  while (!stop_requested_.load()) {
#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = lsock;
    pfd.events = POLLRDNORM;
    const int prc = ::WSAPoll(&pfd, 1, 200);
#else
    struct pollfd pfd{};
    pfd.fd = lsock;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, 200);
#endif
    if (prc == 0) continue;
    if (prc < 0) {
      if (stop_requested_.load()) break;
      continue;
    }

    sockaddr_storage cli_addr{};
#if defined(_WIN32)
    int cli_len = sizeof(cli_addr);
#else
    socklen_t cli_len = sizeof(cli_addr);
#endif
    const NativeSock csock = ::accept(lsock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
    if (csock == kInvalidSock) {
      if (stop_requested_.load()) break;
      continue;
    }

    int nodelay = 1;
#if defined(_WIN32)
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
    set_socket_timeouts(csock, 30000);

    if (active_clients_.load() >= kMaxConcurrentClients) {
      (void)send_json_error(csock, 503, "Service Unavailable", "Too many concurrent connections",
                            false, cfg_.cors_origin);
      close_native_sock(csock);
      continue;
    }

    {
      std::lock_guard<std::mutex> lk(clients_mu_);
      active_clients_.fetch_add(1);
    }
    std::thread([this, csock]() {
      struct ActiveGuard {
        OpenAIServer* self;
        ~ActiveGuard() {
          std::lock_guard<std::mutex> lk(self->clients_mu_);
          if (self->active_clients_.fetch_sub(1) == 1) {
            self->clients_cv_.notify_all();
          }
        }
      } guard{this};
      this->handle_client(static_cast<uintptr_t>(csock));
    }).detach();
  }

  const uintptr_t rem = listen_sock_.exchange(~static_cast<uintptr_t>(0));
  if (rem != ~static_cast<uintptr_t>(0)) {
    close_native_sock(static_cast<NativeSock>(rem));
  }

  std::unique_lock<std::mutex> lk(clients_mu_);
  clients_cv_.wait(lk, [&]() { return active_clients_.load() == 0; });
}

void OpenAIServer::handle_client(uintptr_t sock_handle) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  struct SockCleanup {
    NativeSock s;
    ~SockCleanup() {
      if (s != kInvalidSock) {
#if defined(_WIN32)
        (void)::shutdown(s, SD_SEND);
#else
        (void)::shutdown(s, SHUT_WR);
#endif
        close_native_sock(s);
      }
    }
  } cleanup{csock};

  std::string carry_buf;
  for (int req_idx = 0; req_idx < kKeepAliveMaxReqs && !stop_requested_.load(); ++req_idx) {
    const int wait_ms = (req_idx == 0) ? 30000 : kKeepAliveTimeoutMs;
    if (carry_buf.empty()) {
      int waited = 0;
      bool ready = false;
      while (waited < wait_ms && !stop_requested_.load()) {
        const int slice = std::min(250, wait_ms - waited);
#if defined(_WIN32)
        WSAPOLLFD pfd{};
        pfd.fd = csock;
        pfd.events = POLLRDNORM;
        const int prc = ::WSAPoll(&pfd, 1, slice);
#else
        struct pollfd pfd{};
        pfd.fd = csock;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, slice);
#endif
        if (prc > 0) {
          ready = true;
          break;
        }
        if (prc < 0) return;
        waited += slice;
      }
      if (!ready || stop_requested_.load()) return;
    }
    set_socket_timeouts(csock, 30000);

    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(csock, req, carry_buf);
    if (rstat == HttpReadStatus::Closed) return;
    if (rstat == HttpReadStatus::PayloadTooLarge) {
      (void)send_json_error(csock, 413, "Payload Too Large", "Request body exceeds 64 MiB limit",
                            false, cfg_.cors_origin);
      return;
    }
    if (rstat == HttpReadStatus::BadRequest) {
      (void)send_json_error(csock, 400, "Bad Request", "Malformed HTTP request", false, cfg_.cors_origin);
      return;
    }

    const bool keep_alive = wants_keep_alive(req) && (req_idx + 1 < kKeepAliveMaxReqs) && !stop_requested_.load();

    if (req.method == "OPTIONS") {
      if (!send_http_response(csock, 204, "No Content", "text/plain; charset=utf-8", "",
                              false, keep_alive, cfg_.cors_origin) || !keep_alive) {
        return;
      }
      continue;
    }

    const bool is_public_route =
        ((req.method == "GET" || req.method == "HEAD") &&
         (req.path == "/" || req.path == "/index.html" || req.path == "/ui" ||
          req.path == "/health" || req.path == "/v1/health" || req.path == "/api/version"));

    if (!cfg_.api_key.empty() && !is_public_route) {
      const bool ok_auth = verify_bearer_auth(req.header("authorization"), cfg_.api_key) ||
                           verify_x_api_key_auth(req.header("x-api-key"), cfg_.api_key);
      if (!ok_auth) {
        bool sent = false;
        if (req.path.starts_with("/v1/messages")) {
          sent = send_anthropic_error(csock, 401, "Unauthorized",
                                      "Invalid or missing API key (Bearer or x-api-key)",
                                      keep_alive, cfg_.cors_origin);
        } else {
          sent = send_json_error(csock, 401, "Unauthorized",
                                 "Invalid or missing API key (Bearer or x-api-key)",
                                 keep_alive, cfg_.cors_origin);
        }
        if (!sent || !keep_alive) return;
        continue;
      }
    }

    bool ok_continue = false;
    if ((req.method == "GET" || req.method == "HEAD") &&
        (req.path == "/" || req.path == "/index.html" || req.path == "/ui")) {
      ok_continue = send_http_response(csock, 200, "OK", "text/html; charset=utf-8",
                                       webui_playground_html(), req.method == "HEAD", keep_alive, cfg_.cors_origin);
    } else if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/health" || req.path == "/v1/health")) {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      const bool has_active = (active_ != nullptr);
      const bool sched_healthy = !has_active || (active_->scheduler && active_->scheduler->is_healthy());
      const std::string sched_err =
          (has_active && active_->scheduler) ? active_->scheduler->fatal_error() : std::string();
      const HealthEvaluation hev = evaluate_server_health(
          loading_.load(), has_active, sched_healthy, sched_err, load_error_, cfg_.router_mode);
      vx::JsonWriter jw;
      jw.begin_object();
      if (hev.status_label == "loading") {
        jw.key("status").value("loading");
        jw.key("model").value(loading_model_.empty() ? cfg_.model_id : loading_model_);
        jw.key("router_mode").value(cfg_.router_mode);
        jw.end_object();
        rlk.unlock();
        ok_continue = send_http_response(csock, hev.http_status, hev.status_text, "application/json; charset=utf-8",
                                         jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin);
      } else if (hev.status_label == "unhealthy") {
        jw.key("status").value("unhealthy");
        jw.key("model").value(active_->rt.model_id);
        jw.key("error").value(hev.error_detail);
        jw.end_object();
        rlk.unlock();
        ok_continue = send_http_response(csock, hev.http_status, hev.status_text, "application/json; charset=utf-8",
                                         jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin);
      } else if (hev.status_label == "error") {
        jw.key("status").value("error");
        jw.key("error").value(hev.error_detail);
        jw.end_object();
        rlk.unlock();
        ok_continue = send_http_response(csock, hev.http_status, hev.status_text, "application/json; charset=utf-8",
                                         jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin);
      } else {
        jw.key("status").value("ok");
        jw.key("version").value("0.8.1");
        jw.key("router_mode").value(cfg_.router_mode);
        jw.key("loaded").value(active_ != nullptr);
        jw.key("default_max_tokens").value(resolve_default_max_tokens());
        if (active_) {
          const auto& rt = active_->rt;
          const auto m = active_->scheduler->snapshot_metrics();
          jw.key("model").value(rt.model_id);
          jw.key("family").value(rt.family_name);
          jw.key("dflash").value(rt.dflash_drafter != nullptr);
          jw.key("vision").value(rt.vision_encoder != nullptr);
          if (rt.vision_encoder) {
            jw.key("vision_mode").value(vision::vision_mode_name(rt.vision_encoder->placement().effective_mode));
            jw.key("vision_vram_layers").value(rt.vision_encoder->placement().vram_layers);
            jw.key("vision_total_layers").value(rt.vision_encoder->placement().total_layers);
          }
          jw.key("max_slots").value(m.max_slots);
          jw.key("active_slots").value(m.active_slots);
          jw.key("queued_requests").value(m.queued_requests);
          jw.key("paged_kv").value(m.uses_paged_kv);
          jw.key("kv_mode").value(m.uses_fp4_kv ? "fp4" : (m.uses_int8_kv ? "int8" : "fp16"));
          jw.key("num_devices").value(std::max<int>(1, static_cast<int>(rt.target->split_plan().opts.devices.size())));
          jw.key("spec_window").value(rt.default_spec_window > 0 ? rt.default_spec_window : cfg_.default_spec_window);
          jw.key("max_context").value(rt.max_context);
        } else {
          jw.key("model").value(catalog_.empty() ? cfg_.model_id : catalog_[0].id);
          jw.key("models_available").value(static_cast<int64_t>(catalog_.size()));
          jw.key("max_context").value(cfg_.max_context);
          jw.key("vision").value(false);
          jw.key("dflash").value(false);
        }
        jw.end_object();
        rlk.unlock();
        ok_continue = send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                         jw.str(), req.method == "HEAD", keep_alive, cfg_.cors_origin);
      }
    } else if ((req.method == "GET" || req.method == "HEAD") && req.path == "/props") {
      ok_continue = handle_props(sock_handle, req.method == "HEAD", keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/slots" || req.path == "/v1/slots")) {
      ok_continue = handle_slots(sock_handle, req.method == "HEAD", keep_alive);
    } else if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/metrics" || req.path == "/v1/metrics")) {
      ok_continue = handle_metrics(sock_handle, req.method == "HEAD", keep_alive);
    } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("object").value("list");
      jw.key("data").begin_array();
      for (const auto& m : cat) {
        jw.begin_object();
        jw.key("id").value(m.id);
        jw.key("object").value("model");
        jw.key("created").value(server_start_unix_);
        jw.key("owned_by").value("amperexceed-dense");
        jw.key("context_length").value(m.context_length);
        jw.key("max_model_len").value(m.context_length);
        jw.key("family").value(m.family);
        if (!m.quant.empty()) jw.key("quantization").value(m.quant);
        jw.key("loaded").value(m.loaded);
        jw.key("capabilities").begin_object();
        jw.key("vision").value(m.has_vision);
        jw.key("tools").value(m.has_tools);
        jw.key("thinking").value(m.has_thinking);
        jw.key("structured_outputs").value(true);
        jw.key("dflash").value(m.has_drafter);
        jw.end_object();
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      ok_continue = send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                       jw.str(), false, keep_alive, cfg_.cors_origin);
    } else if (req.method == "POST" && req.path == "/v1/models/load") {
      ok_continue = handle_router_load(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/models/unload") {
      ok_continue = handle_router_unload(sock_handle, keep_alive);
    } else if (req.method == "GET" && req.path.starts_with("/v1/models/")) {
      const std::string_view req_mid = std::string_view(req.path).substr(11);
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      const ModelCatalogInfo* found = nullptr;
      for (const auto& m : cat) {
        if (m.id == req_mid) { found = &m; break; }
      }
      if (found) {
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(found->id);
        jw.key("object").value("model");
        jw.key("created").value(server_start_unix_);
        jw.key("owned_by").value("amperexceed-dense");
        jw.key("context_length").value(found->context_length);
        jw.key("max_model_len").value(found->context_length);
        jw.key("family").value(found->family);
        if (!found->quant.empty()) jw.key("quantization").value(found->quant);
        jw.key("loaded").value(found->loaded);
        jw.key("capabilities").begin_object();
        jw.key("vision").value(found->has_vision);
        jw.key("tools").value(found->has_tools);
        jw.key("thinking").value(found->has_thinking);
        jw.key("structured_outputs").value(true);
        jw.key("dflash").value(found->has_drafter);
        jw.end_object();
        jw.end_object();
        ok_continue = send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                         jw.str(), false, keep_alive, cfg_.cors_origin);
      } else {
        ok_continue = send_json_error(csock, 404, "Not Found", "Model not found: " + std::string(req_mid),
                                      keep_alive, cfg_.cors_origin);
      }
    } else if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
      ok_continue = handle_tokenize(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
      ok_continue = handle_detokenize(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/embeddings" || req.path == "/embeddings")) {
      ok_continue = handle_embeddings(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
      ok_continue = handle_chat_completions(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
      ok_continue = handle_text_completions(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/messages") {
      ok_continue = handle_anthropic_messages(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
      ok_continue = handle_anthropic_count_tokens(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && (req.path == "/v1/responses" || req.path == "/responses")) {
      ok_continue = handle_openai_responses_post(sock_handle, req.body, keep_alive);
    } else if (req.method == "GET" && req.path.starts_with("/v1/responses/")) {
      ok_continue = handle_openai_responses_get(sock_handle, std::string_view(req.path).substr(14), keep_alive);
    } else if (req.method == "DELETE" && req.path.starts_with("/v1/responses/")) {
      ok_continue = handle_openai_responses_delete(sock_handle, std::string_view(req.path).substr(14), keep_alive);
    } else if (req.method == "GET" && req.path == "/api/version") {
      ok_continue = send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                       R"({"version":"0.8.1"})", false, keep_alive, cfg_.cors_origin);
    } else if (req.method == "GET" && req.path == "/api/tags") {
      ok_continue = handle_ollama_tags(sock_handle, keep_alive);
    } else if (req.method == "GET" && req.path == "/api/ps") {
      ok_continue = handle_ollama_ps(sock_handle, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/show") {
      ok_continue = handle_ollama_show(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/chat") {
      ok_continue = handle_ollama_chat(sock_handle, req.body, keep_alive);
    } else if (req.method == "POST" && req.path == "/api/generate") {
      ok_continue = handle_ollama_generate(sock_handle, req.body, keep_alive);
    } else {
      ok_continue = send_json_error(csock, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path,
                                    keep_alive, cfg_.cors_origin);
    }

    if (!ok_continue || !keep_alive) return;
  }
}

bool OpenAIServer::handle_props(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("build_info").value("AmpereXceed-Dense v0.8.1");
  jw.key("model_alias").value(active_ ? active_->rt.model_id : cfg_.model_id);
  jw.key("total_slots").value((active_ && active_->rt.target) ? active_->rt.target->max_slots() : 1);
  jw.key("n_ctx").value(active_ ? active_->rt.max_context : cfg_.max_context);
  jw.key("router_mode").value(cfg_.router_mode);
  jw.key("modalities").begin_object();
  jw.key("vision").value(active_ && active_->rt.vision_encoder != nullptr);
  jw.key("audio").value(false);
  jw.end_object();
  jw.key("default_generation_settings").begin_object();
  jw.key("n_ctx").value(active_ ? active_->rt.max_context : cfg_.max_context);
  jw.key("max_tokens").value(resolve_default_max_tokens());
  jw.key("spec_window").value((active_ && active_->rt.default_spec_window > 0)
                                  ? active_->rt.default_spec_window
                                  : cfg_.default_spec_window);
  jw.end_object();
  jw.end_object();
  rlk.unlock();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_router_load(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::string resolved;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    resolved = resolve_catalog_model_id_unlocked(req_m, /*strict_match=*/true);
  }
  if (resolved.empty()) {
    return send_json_error(csock, 404, "Not Found", "Model not found in catalog: " + req_m,
                           keep_alive, cfg_.cors_origin);
  }
  std::string err;
  int http_code = 500;
  if (!ensure_model_loaded_locked_swap(resolved, err, &http_code)) {
    return send_json_error(csock, http_code,
                           http_code == 404 ? "Not Found" : (http_code == 400 ? "Bad Request" : "Internal Server Error"),
                           err, keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("status").value("loaded");
  jw.key("model").value(resolved);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_router_unload(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  bool has_loader = false;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    has_loader = static_cast<bool>(router_loader_);
  }
  // P1-9: Allow unload whenever a reload callback is registered (both Router Mode and reloadable single-model
  // servers), and refuse when `router_loader_` is null so unload can never brick a non-reloadable server!
  if (!has_loader) {
    return send_json_error(csock, 400, "Bad Request",
                           "Model unload is not available because no dynamic model reloader is configured",
                           keep_alive, cfg_.cors_origin);
  }
  unload_runtime();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            R"({"status":"unloaded"})", false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_tags(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::vector<ModelCatalogInfo> cat;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            format_ollama_tags_json(cat), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_ps(uintptr_t sock_handle, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::vector<ModelCatalogInfo> cat;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            format_ollama_ps_json(cat), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_ollama_show(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  std::string req_name;
  if (body.is_object()) {
    if (const JsonValue* nv = body.find("model"); nv && nv->is_string()) req_name = nv->str;
    else if (const JsonValue* nm = body.find("name"); nm && nm->is_string()) req_name = nm->str;
  }
  std::vector<ModelCatalogInfo> cat;
  std::string resolved;
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    cat = snapshot_catalog_unlocked();
    resolved = resolve_catalog_model_id_unlocked(req_name, /*strict_match=*/true, /*allow_ollama_tag_strip=*/true);
  }
  if (!resolved.empty()) {
    for (const auto& m : cat) {
      if (m.id == resolved) {
        return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                                  format_ollama_show_json(m), false, keep_alive, cfg_.cors_origin);
      }
    }
  }
  return send_json_error(csock, 404, "Not Found", "Model not found: " + req_name, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_get(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  StoredResponseRecord rec;
  if (!response_store_ || !response_store_->get(std::string(resp_id), rec)) {
    return send_json_error(csock, 404, "Not Found", "Response not found: " + std::string(resp_id),
                           keep_alive, cfg_.cors_origin);
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            rec.response_json, false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_delete(uintptr_t sock_handle, std::string_view resp_id, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  if (!response_store_ || !response_store_->erase(std::string(resp_id))) {
    return send_json_error(csock, 404, "Not Found", "Response not found: " + std::string(resp_id),
                           keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(resp_id);
  jw.key("object").value("response.deleted");
  jw.key("deleted").value(true);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_tokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;

  const JsonValue* cv = body.find("content");
  if (!cv) cv = body.find("prompt");
  if (!cv) cv = body.find("text");
  if (!cv || !cv->is_string()) {
    return send_json_error(csock, 400, "Bad Request", "'content' (or 'prompt'/'text') string is required",
                           keep_alive, cfg_.cors_origin);
  }
  const bool add_special = body.find("add_special") ? body.find("add_special")->as_bool(tok.add_bos_default())
                                                    : tok.add_bos_default();
  const bool parse_special = body.find("parse_special") ? body.find("parse_special")->as_bool(true) : true;
  const bool with_pieces = body.find("with_pieces") ? body.find("with_pieces")->as_bool(false) : false;

  const std::vector<int32_t> ids = tok.encode(cv->str, add_special, parse_special);
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("tokens").begin_array();
  for (int32_t id : ids) jw.value(id);
  jw.end_array();
  if (with_pieces) {
    jw.key("pieces").begin_array();
    for (int32_t id : ids) jw.value(tok.token_to_bytes(id));
    jw.end_array();
  }
  jw.key("count").value(static_cast<int64_t>(ids.size()));
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_detokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;

  const JsonValue* tv = body.find("tokens");
  if (!tv || !tv->is_array()) {
    return send_json_error(csock, 400, "Bad Request", "'tokens' integer array is required",
                           keep_alive, cfg_.cors_origin);
  }
  std::vector<int32_t> ids;
  ids.reserve(tv->arr.size());
  for (const auto& elem : tv->arr) {
    if (!elem.is_number()) {
      return send_json_error(csock, 400, "Bad Request", "All elements in 'tokens' must be integers",
                             keep_alive, cfg_.cors_origin);
    }
    const int64_t id = elem.as_int64(-1);
    if (id < 0 || id >= tok.vocab_size()) {
      return send_json_error(csock, 400, "Bad Request", "Token ID out of vocabulary range",
                             keep_alive, cfg_.cors_origin);
    }
    ids.push_back(static_cast<int32_t>(id));
  }
  const bool skip_special = body.find("skip_special") ? body.find("skip_special")->as_bool(false) : false;
  const std::string text = tok.decode(ids, skip_special);

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("content").value(text);
  jw.key("text").value(text);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_slots(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  vx::JsonWriter jw;
  jw.begin_object();
  if (!active_) {
    jw.key("model").value(cfg_.model_id);
    jw.key("loaded").value(false);
    jw.key("max_slots").value(0);
    jw.key("slots").begin_array().end_array();
    jw.key("telemetry").begin_object();
    jw.key("active_slots").value(0);
    jw.end_object();
    jw.key("kv_pool").begin_object();
    jw.key("total_pages").value(0);
    jw.key("active_pinned_pages").value(0);
    jw.key("cached_evictable_pages").value(0);
    jw.end_object();
    jw.end_object();
    rlk.unlock();
    return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                              jw.str(), head_only, keep_alive, cfg_.cors_origin);
  }
  const auto slots = active_->scheduler->snapshot_slots();
  const auto m = active_->scheduler->snapshot_metrics();
  jw.key("model").value(active_->rt.model_id);
  jw.key("loaded").value(true);
  jw.key("paged_kv").value(m.uses_paged_kv);
  jw.key("kv_mode").value(m.uses_fp4_kv ? "fp4" : (m.uses_int8_kv ? "int8" : "fp16"));
  jw.key("max_slots").value(m.max_slots);
  jw.key("slots").begin_array();
  for (const auto& s : slots) {
    jw.begin_object();
    jw.key("id").value(s.slot_id);
    jw.key("is_processing").value(s.active);
    jw.key("busy").value(s.active);
    jw.key("state").value(s.state);
    jw.key("request_id").value(s.request_id);
    jw.key("n_ctx").value(active_->rt.max_context);
    jw.key("prompt_tokens").value(s.prompt_tokens);
    jw.key("prefilled_tokens").value(s.prefilled_tokens);
    jw.key("reused_prefix_tokens").value(s.reused_prefix_tokens);
    jw.key("generated_tokens").value(s.generated_tokens);
    jw.key("max_new_tokens").value(s.max_new_tokens);
    jw.key("kv_len").value(s.kv_len);
    jw.end_object();
  }
  jw.end_array();
  jw.key("telemetry").begin_object();
  jw.key("active_slots").value(m.active_slots);
  jw.key("prefilling_slots").value(m.prefilling_slots);
  jw.key("decoding_slots").value(m.decoding_slots);
  jw.key("queued_requests").value(m.queued_requests);
  jw.key("completed_requests").value(m.requests_completed);
  jw.key("cancelled_requests").value(m.requests_cancelled);
  jw.key("total_prompt_tokens").value(m.prompt_tokens_total);
  jw.key("total_cached_prefix_tokens").value(m.cached_prefix_tokens_total);
  jw.key("total_generated_tokens").value(m.generated_tokens_total);
  jw.end_object();
  jw.key("kv_pool").begin_object();
  jw.key("total_pages").value(m.paged_kv.blocks_total);
  jw.key("free_unallocated_pages").value(m.paged_kv.blocks_free);
  jw.key("active_pinned_pages").value(m.paged_kv.blocks_active);
  jw.key("cached_evictable_pages").value(m.paged_kv.blocks_cached);
  jw.key("prefix_hit_tokens").value(m.paged_kv.prefix_hit_tokens);
  jw.key("radix_evictions").value(m.paged_kv.block_evictions);
  jw.end_object();
  jw.end_object();
  rlk.unlock();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_metrics(uintptr_t sock_handle, bool head_only, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  spec::SchedulerMetrics m{};
  engine::EngineStats estats{};
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_) {
      m = active_->scheduler->snapshot_metrics();
      estats = active_->rt.target->stats();
    }
  }
  std::string out;
  out.reserve(2048);
  auto gauge = [&](const char* name, const char* help, double val) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%.6g", val);
    out += "# HELP "; out += name; out += " "; out += help; out += "\n";
    out += "# TYPE "; out += name; out += " gauge\n";
    out += name; out += " "; out += buf; out += "\n";
  };
  auto counter = [&](const char* name, const char* help, uint64_t val) {
    out += "# HELP "; out += name; out += " "; out += help; out += "\n";
    out += "# TYPE "; out += name; out += " counter\n";
    out += name; out += " "; out += std::to_string(val); out += "\n";
  };

  gauge("axd_slots_max", "Maximum concurrent batch slots", m.max_slots);
  gauge("axd_slots_active", "Currently active batch slots", m.active_slots);
  gauge("axd_slots_prefilling", "Slots currently running chunked prefill", m.prefilling_slots);
  gauge("axd_slots_decoding", "Slots currently in batched decode", m.decoding_slots);
  gauge("axd_requests_queued", "Requests waiting in admission queue", m.queued_requests);
  gauge("axd_embeddings_queued", "Embedding requests waiting in queue", m.queued_embeddings);
  counter("axd_requests_total", "Total generation requests submitted", m.requests_total);
  counter("axd_requests_completed_total", "Total generation requests completed", m.requests_completed);
  counter("axd_requests_cancelled_total", "Total generation requests cancelled by client disconnect", m.requests_cancelled);
  counter("axd_requests_failed_total", "Total generation requests failed", m.requests_failed);
  counter("axd_prompt_tokens_total", "Total prompt tokens processed", m.prompt_tokens_total);
  counter("axd_cached_prefix_tokens_total", "Total prompt prefix tokens served zero-copy from KV cache", m.cached_prefix_tokens_total);
  counter("axd_generated_tokens_total", "Total output tokens generated", m.generated_tokens_total);
  counter("axd_decode_steps_total", "Total batched decode steps executed", m.decode_steps_total);
  gauge("axd_batch_avg_size", "Average active slots per batched decode step", m.avg_batch_size());
  gauge("axd_spec_accept_length", "Mean accepted tokens E[tau] per speculative verify round", m.avg_accept_len());
  gauge("axd_engine_prefill_tokens_per_second", "Cumulative engine prefill throughput",
        estats.prefill_ms > 0.0 ? (static_cast<double>(estats.prefill_tokens) * 1000.0 / estats.prefill_ms) : 0.0);
  counter("axd_embeddings_total", "Total embedding vectors extracted", m.embeddings_total);
  if (m.uses_paged_kv) {
    gauge("axd_paged_kv_blocks_total", "Total Paged KV physical blocks", m.paged_kv.blocks_total);
    gauge("axd_paged_kv_blocks_used", "Currently referenced Paged KV blocks", m.paged_kv.blocks_active);
    gauge("axd_paged_kv_blocks_cached", "Idle Radix-cached Paged KV blocks", m.paged_kv.blocks_cached);
    gauge("axd_paged_kv_prefix_hit_ratio", "Radix Prefix Cache block hit ratio", m.paged_kv.hit_rate());
  }
  return send_http_response(csock, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                            out, head_only, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_embeddings(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;
  const int max_ctx = rt->rt.max_context;
  const std::string& active_model_id = rt->rt.model_id;

  const JsonValue* inp = body.find("input");
  if (!inp) {
    return send_json_error(csock, 400, "Bad Request", "'input' is required", keep_alive, cfg_.cors_origin);
  }

  std::vector<std::vector<int32_t>> token_inputs;
  auto parse_tok_arr = [&](const JsonValue& arr, std::vector<int32_t>& out_ids) -> bool {
    out_ids.clear();
    out_ids.reserve(arr.arr.size());
    for (const auto& x : arr.arr) {
      if (!x.is_number()) return false;
      const int64_t tid = x.as_int64(-1);
      if (tid < 0 || tid >= tok.vocab_size()) return false;
      out_ids.push_back(static_cast<int32_t>(tid));
    }
    return !out_ids.empty();
  };

  if (inp->is_string()) {
    auto ids = tok.encode(inp->str);
    if (ids.empty()) return send_json_error(csock, 400, "Bad Request", "Encoded input is empty", keep_alive, cfg_.cors_origin);
    token_inputs.push_back(std::move(ids));
  } else if (inp->is_array() && !inp->arr.empty()) {
    if (inp->arr[0].is_string()) {
      for (const auto& elem : inp->arr) {
        if (!elem.is_string()) return send_json_error(csock, 400, "Bad Request", "Mixed types in 'input' array", keep_alive, cfg_.cors_origin);
        auto ids = tok.encode(elem.str);
        if (ids.empty()) return send_json_error(csock, 400, "Bad Request", "Encoded input entry is empty", keep_alive, cfg_.cors_origin);
        token_inputs.push_back(std::move(ids));
      }
    } else if (inp->arr[0].is_number()) {
      std::vector<int32_t> ids;
      if (!parse_tok_arr(*inp, ids)) {
        return send_json_error(csock, 400, "Bad Request", "Invalid token ID array in 'input'", keep_alive, cfg_.cors_origin);
      }
      token_inputs.push_back(std::move(ids));
    } else if (inp->arr[0].is_array()) {
      for (const auto& sub : inp->arr) {
        std::vector<int32_t> ids;
        if (!sub.is_array() || !parse_tok_arr(sub, ids)) {
          return send_json_error(csock, 400, "Bad Request", "Invalid nested token ID array in 'input'", keep_alive, cfg_.cors_origin);
        }
        token_inputs.push_back(std::move(ids));
      }
    } else {
      return send_json_error(csock, 400, "Bad Request", "Unsupported 'input' array element type", keep_alive, cfg_.cors_origin);
    }
  } else {
    return send_json_error(csock, 400, "Bad Request", "'input' must be a string, string array, or token-ID array", keep_alive, cfg_.cors_origin);
  }

  for (const auto& ids : token_inputs) {
    if (static_cast<int>(ids.size()) > max_ctx) {
      return send_json_error(csock, 400, "Bad Request",
                             "Embedding input length (" + std::to_string(ids.size()) +
                                 ") exceeds server --ctx " + std::to_string(max_ctx),
                             keep_alive, cfg_.cors_origin);
    }
  }

  const std::string enc_fmt = body.find("encoding_format") ? body.find("encoding_format")->as_string("float") : "float";
  if (enc_fmt != "float" && enc_fmt != "base64") {
    return send_json_error(csock, 400, "Bad Request", "'encoding_format' must be 'float' or 'base64'", keep_alive, cfg_.cors_origin);
  }
  const std::string pooling = body.find("pooling") ? ascii_lower(body.find("pooling")->as_string("last")) : "last";
  const bool mean_pool = (pooling == "mean" || pooling == "avg");
  const bool l2_norm = body.find("normalize") ? body.find("normalize")->as_bool(true) : true;

  std::vector<std::shared_ptr<spec::EmbeddingJobHandle>> handles;
  handles.reserve(token_inputs.size());
  for (auto& ids : token_inputs) {
    spec::EmbeddingRequest er{};
    er.tokens = std::move(ids);
    er.mean_pool = mean_pool;
    er.l2_normalize = l2_norm;
    er.is_cancelled = [this, csock]() { return stop_requested_.load() || is_socket_disconnected(csock); };
    handles.push_back(rt->scheduler->submit_embedding(std::move(er)));
  }

  int total_prompt_tokens = 0;
  std::vector<spec::EmbeddingResult> results;
  results.reserve(handles.size());
  for (auto& h : handles) {
    auto r = h->wait();
    if (r.cancelled) return false;
    if (!r.error.empty()) {
      return send_json_error(csock, 500, "Internal Server Error", "Embedding extraction failed: " + r.error,
                             keep_alive, cfg_.cors_origin);
    }
    total_prompt_tokens += r.prompt_tokens;
    results.push_back(std::move(r));
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("object").value("list");
  jw.key("data").begin_array();
  for (size_t i = 0; i < results.size(); ++i) {
    jw.begin_object();
    jw.key("object").value("embedding");
    jw.key("index").value(static_cast<int64_t>(i));
    if (enc_fmt == "base64") {
      const auto* raw = reinterpret_cast<const uint8_t*>(results[i].embedding.data());
      jw.key("embedding").value(base64_encode_bytes(raw, results[i].embedding.size() * sizeof(float)));
    } else {
      jw.key("embedding").begin_array();
      for (float v : results[i].embedding) jw.value(static_cast<double>(v));
      jw.end_array();
    }
    jw.end_object();
  }
  jw.end_array();
  jw.key("model").value(active_model_id);
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(total_prompt_tokens);
  jw.key("total_tokens").value(total_prompt_tokens);
  jw.end_object();
  jw.end_object();

  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_chat_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;

  auto& target = *rt->rt.target;
  auto* vision_encoder = rt->rt.vision_encoder;
  const auto& tok = *rt->rt.tokenizer;
  const std::string& active_model_id = rt->rt.model_id;
  const int max_ctx = rt->rt.max_context;

  const JsonValue* msgs_val = body.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
    return send_json_error(csock, 400, "Bad Request", "'messages' must be a non-empty array",
                           keep_alive, cfg_.cors_origin);
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->arr.size());
  for (const auto& item : msgs_val->arr) {
    if (!item.is_object()) {
      return send_json_error(csock, 400, "Bad Request", "Each entry in 'messages' must be an object",
                             keep_alive, cfg_.cors_origin);
    }
    const JsonValue* role_v = item.find("role");
    if (!role_v || !role_v->is_string()) {
      return send_json_error(csock, 400, "Bad Request", "Each message requires a string 'role'",
                             keep_alive, cfg_.cors_origin);
    }
    ChatMessage cm;
    cm.role = role_v->str;
    extract_message_content(item.find("content"), cm.content, cm.images);
    if (const JsonValue* rc = item.find("reasoning_content"); rc && rc->is_string()) {
      cm.reasoning_content = rc->str;
    } else if (const JsonValue* rs = item.find("reasoning"); rs && rs->is_string()) {
      cm.reasoning_content = rs->str;
    }
    if (const JsonValue* nm = item.find("name"); nm && nm->is_string()) {
      cm.name = nm->str;
    }
    if (const JsonValue* tcid = item.find("tool_call_id"); tcid && tcid->is_string()) {
      cm.tool_call_id = tcid->str;
    }
    if (const JsonValue* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
      for (const auto& tc_item : tcs->arr) {
        if (!tc_item.is_object()) continue;
        ToolCall tc;
        if (const JsonValue* idv = tc_item.find("id"); idv && idv->is_string()) tc.id = idv->str;
        const JsonValue* fn = tc_item.find("function");
        const JsonValue* src_fn = (fn && fn->is_object()) ? fn : &tc_item;
        if (const JsonValue* fn_name = src_fn->find("name"); fn_name && fn_name->is_string()) {
          tc.name = fn_name->str;
        }
        if (const JsonValue* fn_args = src_fn->find("arguments")) {
          if (fn_args->is_string()) tc.arguments = fn_args->str;
          else if (fn_args->is_object()) tc.arguments = fn_args->dump();
        }
        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
      }
    }
    messages.push_back(std::move(cm));
  }

  // Parse OpenAI `tools`, `tool_choice`, and `parallel_tool_calls`.
  ChatFormatOptions fmt_opts;
  if (const JsonValue* tools_v = body.find("tools"); tools_v && !tools_v->is_null()) {
    if (!tools_v->is_array()) {
      return send_json_error(csock, 400, "Bad Request", "'tools' must be an array", keep_alive, cfg_.cors_origin);
    }
    for (const auto& tv : tools_v->arr) {
      if (!tv.is_object()) {
        return send_json_error(csock, 400, "Bad Request", "Each entry in 'tools' must be an object",
                               keep_alive, cfg_.cors_origin);
      }
      const std::string ttype = tv.find("type") ? tv.find("type")->as_string("function") : "function";
      if (ttype == "namespace") {
        const std::string ns_name = tv.find("name") ? tv.find("name")->as_string("") : "";
        const bool ns_def = tv.find("defer_loading") ? tv.find("defer_loading")->as_bool(false) : false;
        if (const JsonValue* members = tv.find("tools"); members && members->is_array()) {
          for (const auto& mv : members->arr) {
            if (!mv.is_object()) continue;
            const JsonValue* mfn = mv.find("function");
            const JsonValue* fobj = (mfn && mfn->is_object()) ? mfn : &mv;
            ToolDef td;
            td.namespace_name = ns_name;
            td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
            td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
            if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
            td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(ns_def) : ns_def;
            if (!td.name.empty()) fmt_opts.tools.push_back(std::move(td));
          }
        }
        continue;
      }
      const JsonValue* fn = tv.find("function");
      const JsonValue* fobj = (fn && fn->is_object()) ? fn : &tv;
      ToolDef td;
      td.name = fobj->find("name") ? fobj->find("name")->as_string("") : "";
      if (td.name.empty()) {
        return send_json_error(csock, 400, "Bad Request", "Each tool function requires a non-empty string 'name'",
                               keep_alive, cfg_.cors_origin);
      }
      td.description = fobj->find("description") ? fobj->find("description")->as_string("") : "";
      if (const JsonValue* pv = fobj->find("parameters"); pv && pv->is_object()) td.parameters = *pv;
      td.defer_loading = fobj->find("defer_loading") ? fobj->find("defer_loading")->as_bool(false) : false;
      fmt_opts.tools.push_back(std::move(td));
    }
  }

  if (const JsonValue* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
    fmt_opts.parallel_tool_calls = ptc->b;
  }

  if (const JsonValue* tc_val = body.find("tool_choice"); tc_val && !tc_val->is_null()) {
    if (tc_val->is_string()) {
      if (tc_val->str == "auto") fmt_opts.tool_choice = ToolChoiceMode::Auto;
      else if (tc_val->str == "none") fmt_opts.tool_choice = ToolChoiceMode::None;
      else if (tc_val->str == "required") fmt_opts.tool_choice = ToolChoiceMode::Required;
      else {
        return send_json_error(csock, 400, "Bad Request",
                               "Invalid 'tool_choice': expected 'auto', 'none', 'required', or function object",
                               keep_alive, cfg_.cors_origin);
      }
    } else if (tc_val->is_object()) {
      const JsonValue* fn = tc_val->find("function");
      const JsonValue* name_v = (fn && fn->is_object()) ? fn->find("name") : tc_val->find("name");
      if (!name_v || !name_v->is_string() || name_v->str.empty()) {
        return send_json_error(csock, 400, "Bad Request", "Object 'tool_choice' requires function.name",
                               keep_alive, cfg_.cors_origin);
      }
      fmt_opts.tool_choice = ToolChoiceMode::Named;
      fmt_opts.forced_tool_name = name_v->str;
    } else {
      return send_json_error(csock, 400, "Bad Request", "Invalid 'tool_choice' type", keep_alive, cfg_.cors_origin);
    }
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Required && fmt_opts.tools.empty()) {
    return send_json_error(csock, 400, "Bad Request", "tool_choice='required' requires a non-empty 'tools' array",
                           keep_alive, cfg_.cors_origin);
  }
  if (fmt_opts.tool_choice == ToolChoiceMode::Named &&
      find_tool_def(fmt_opts.tools, fmt_opts.forced_tool_name) == nullptr) {
    return send_json_error(csock, 400, "Bad Request",
                           "tool_choice function '" + fmt_opts.forced_tool_name + "' is not declared in 'tools'",
                           keep_alive, cfg_.cors_origin);
  }

  int n_choices = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error(csock, 400, "Bad Request", "'n' must be an integer in [1, 16]", keep_alive, cfg_.cors_origin);
    const int64_t ni = nv->as_int64(-1);
    if (ni < 1 || ni > 16) return send_json_error(csock, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive, cfg_.cors_origin);
    n_choices = static_cast<int>(ni);
  }

  bool want_logprobs = false;
  int top_logprobs = 0;
  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (!lpv->is_bool()) return send_json_error(csock, 400, "Bad Request", "'logprobs' must be a boolean", keep_alive, cfg_.cors_origin);
    want_logprobs = lpv->b;
  }
  if (const JsonValue* tlp = body.find("top_logprobs"); tlp && !tlp->is_null()) {
    if (!tlp->is_number()) return send_json_error(csock, 400, "Bad Request", "'top_logprobs' must be an integer in [0, 20]", keep_alive, cfg_.cors_origin);
    const int64_t ti = tlp->as_int64(-1);
    if (ti < 0 || ti > 20) return send_json_error(csock, 400, "Bad Request", "'top_logprobs' must be in [0, 20]", keep_alive, cfg_.cors_origin);
    top_logprobs = static_cast<int>(ti);
    if (top_logprobs > 0 && body.find("logprobs") == nullptr) want_logprobs = true;
  }
  if (!want_logprobs) top_logprobs = 0;

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }

  spec::SpecConfig base_scfg;
  int max_tokens = resolve_default_max_tokens();
  std::string samp_err;
  if (!parse_sampling_params(body, base_scfg, max_tokens, samp_err)) {
    return send_json_error(csock, 400, "Bad Request", samp_err, keep_alive, cfg_.cors_origin);
  }

  const bool is_muse = (target.spec().family == model::Family::MuseGlimmer);
  const bool is_gemma4 = (target.spec().family == model::Family::Gemma4);
  bool enable_thinking = false;
  bool explicit_thinking = false;
  std::string reasoning_effort = is_muse ? "auto" : "";
  if (const JsonValue* re = body.find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
    reasoning_effort = re->str;
    if (reasoning_effort != "auto") {
      enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
      explicit_thinking = true;
    }
  }
  if (const JsonValue* reas = body.find("enable_thinking"); reas && reas->is_bool()) {
    enable_thinking = reas->b;
    explicit_thinking = true;
  }
  if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
    if (const JsonValue* re = ctk->find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
      reasoning_effort = re->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
    if (const JsonValue* et = ctk->find("enable_thinking"); et && et->is_bool()) {
      enable_thinking = et->b;
      explicit_thinking = true;
    }
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) {
      stop_seqs.push_back(st->str);
    } else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  std::string schema_json;
  if (const JsonValue* rf = body.find("response_format"); rf && rf->is_object()) {
    const std::string rf_type = rf->find("type") ? rf->find("type")->as_string("text") : "text";
    if (rf_type == "json_schema") {
      const JsonValue* schema_obj = nullptr;
      if (const JsonValue* js = rf->find("json_schema"); js && js->is_object()) {
        schema_obj = js->find("schema");
      }
      if (!schema_obj) schema_obj = rf->find("schema");
      if (!schema_obj || !schema_obj->is_object()) {
        return send_json_error(csock, 400, "Bad Request",
                               "response_format.type='json_schema' requires a 'json_schema.schema' object",
                               keep_alive, cfg_.cors_origin);
      }
      schema_json = schema_obj->dump();
      fmt_opts.response_schema_json = schema_json;
    } else if (rf_type == "json_object") {
      if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
        schema_json = schema_obj->dump();
      } else {
        schema_json = R"({"type":"object"})";
      }
      fmt_opts.response_schema_json = schema_json;
    } else if (rf_type != "text") {
      return send_json_error(csock, 400, "Bad Request", "Unsupported response_format.type: " + rf_type,
                             keep_alive, cfg_.cors_origin);
    }
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder) {
    return send_json_error(csock, 400, "Bad Request",
                           "Image inputs require starting axd serve with --mmproj <vision.gguf>",
                           keep_alive, cfg_.cors_origin);
  }

  // `tools` + `response_format` coexistence + Constrained Tool Arguments (Muse & non-Muse!):
  const bool tools_active = (!fmt_opts.tools.empty() && fmt_opts.tool_choice != ToolChoiceMode::None);
  const bool forced_tool = tools_active &&
                           (fmt_opts.tool_choice == ToolChoiceMode::Required || fmt_opts.tool_choice == ToolChoiceMode::Named);
  if (!tools_active && !schema_json.empty()) {
    enable_thinking = false;
    explicit_thinking = true;
  } else if (forced_tool && !is_muse && !is_gemma4) {
    enable_thinking = false;
    explicit_thinking = true;
  } else if (is_muse && !explicit_thinking) {
    enable_thinking = tools_active ? true : should_use_muse_thinking_auto(messages, !schema_json.empty());
  }

  std::string grammar_schema_to_compile;
  bool constrained_tool_grammar = false;
  if (forced_tool && !is_gemma4 && (!is_muse || (fmt_opts.tool_choice == ToolChoiceMode::Named && !enable_thinking))) {
    grammar_schema_to_compile = build_constrained_tool_schema(fmt_opts.tools, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
    constrained_tool_grammar = !grammar_schema_to_compile.empty();
  } else if (!tools_active && !schema_json.empty()) {
    grammar_schema_to_compile = schema_json;
  }

  fmt_opts.enable_thinking = enable_thinking;
  fmt_opts.reasoning_effort = reasoning_effort;
  fmt_opts.template_hint = target.spec().chat_template_hint;

  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  const std::string formatted_prompt =
      format_chat_messages(target.spec().family, messages, fmt_opts, &muse_init_chan);
  const std::vector<int32_t> raw_prompt_ids = tok.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    return send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", keep_alive, cfg_.cors_origin);
  }

  const uint64_t req_num = req_seq_.fetch_add(1) + 1;
  const std::string cmpl_id = "chatcmpl-axd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  std::vector<int32_t> prompt_ids;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  if (!all_image_sources.empty()) {
    req_img_results.reserve(all_image_sources.size());
    try {
      {
        std::lock_guard<std::mutex> vlk(rt->vision_mu);
        for (const auto& src : all_image_sources) {
          const uint64_t h = hash_image_source_key(src, cfg_.allow_local_images);
          std::shared_ptr<const vision::VisionEncodeResult> hit;
          for (auto it = rt->vision_lru.begin(); it != rt->vision_lru.end(); ++it) {
            if (it->first == h) {
              hit = it->second;
              auto entry = std::move(*it);
              rt->vision_lru.erase(it);
              rt->vision_lru.push_back(std::move(entry));
              break;
            }
          }
          if (!hit) {
            hit = std::make_shared<vision::VisionEncodeResult>(
                vision_encoder->encode_source(src, cfg_.allow_local_images, cfg_.allow_remote_images));
            if (rt->vision_lru.size() >= 16) rt->vision_lru.erase(rt->vision_lru.begin());
            rt->vision_lru.emplace_back(h, hit);
          }
          req_img_results.push_back(std::move(hit));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, req_img_results, vision_encoder->spec(), prompt_ids, mm_spans);
    } catch (const std::exception& e) {
      return send_json_error(csock, 400, "Bad Request", std::string("Vision encoding failed: ") + e.what(),
                             keep_alive, cfg_.cors_origin);
    }
  } else {
    prompt_ids = raw_prompt_ids;
  }

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = max_ctx - prompt_len - 16;
  if (avail_gen < 1) {
    return send_json_error(csock, 400, "Bad Request",
                           "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                               std::to_string(max_ctx),
                           keep_alive, cfg_.cors_origin);
  }
  max_tokens = std::min(max_tokens, avail_gen);

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (!grammar_schema_to_compile.empty()) {
    try {
      std::shared_ptr<const spec::VocabByteTrie> trie;
      {
        std::lock_guard<std::mutex> tlk(rt->trie_mu);
        if (!rt->vocab_trie) rt->vocab_trie = spec::VocabByteTrie::build(tok);
        trie = rt->vocab_trie;
      }
      grammar = std::make_unique<spec::JsonSchemaGrammar>(grammar_schema_to_compile, std::move(trie), rt->all_end_toks);
    } catch (const std::exception& e) {
      return send_json_error(csock, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what(),
                             keep_alive, cfg_.cors_origin);
    }
  }

  const bool sse_chunked = stream && keep_alive;
  std::mutex sse_mu;
  bool sse_headers_sent = false;
  std::atomic<bool> client_disconnected{false};

  auto ensure_sse_headers_locked = [&]() -> bool {
    if (client_disconnected.load()) return false;
    if (sse_headers_sent) return true;
    sse_headers_sent = true;
    const std::string hdr = build_stream_http_headers("text/event-stream; charset=utf-8", sse_chunked, cfg_.cors_origin);
    if (!send_all(csock, hdr)) {
      client_disconnected.store(true);
      return false;
    }
    for (int ci = 0; ci < n_choices; ++ci) {
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(active_model_id);
      jw.key("choices").begin_array();
      jw.begin_object();
      jw.key("index").value(ci);
      jw.key("delta").begin_object();
      jw.key("role").value("assistant");
      if (!tools_active) jw.key("content").value("");
      jw.end_object();
      jw.key("finish_reason").null();
      jw.end_object();
      jw.end_array();
      jw.end_object();
      if (!send_sse_chunk(csock, "data: " + jw.str() + "\n\n", sse_chunked)) {
        client_disconnected.store(true);
        return false;
      }
    }
    return true;
  };

  auto send_sse_delta = [&](int choice_idx, std::string_view field_name, std::string_view text,
                            const spec::TokenLogprobInfo* lp) -> bool {
    if (text.empty()) return true;
    std::lock_guard<std::mutex> slk(sse_mu);
    if (!ensure_sse_headers_locked()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(active_model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(choice_idx);
    jw.key("delta").begin_object();
    jw.key(field_name).value(text);
    jw.end_object();
    if (want_logprobs && lp != nullptr) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      write_chat_token_logprob_item(jw, tok, *lp);
      jw.end_array();
      jw.end_object();
    }
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    if (!send_sse_chunk(csock, "data: " + jw.str() + "\n\n", sse_chunked)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  struct ChoiceState {
    int index = 0;
    std::string acc_content;
    std::string acc_reasoning;
    std::vector<ToolCall> acc_tool_calls;
    std::vector<spec::TokenLogprobInfo> acc_logprobs;
    bool in_thinking = false;
    bool use_think_parser = false;
    bool stopped_on_single_tool = false;
    ThinkTagStreamParser think_parser{false};
    tok::StreamDecoder content_dec;
    tok::StreamDecoder reasoning_dec;
    StopSequenceFilter stop_filter;
    std::unique_ptr<MuseOutputStreamParser> muse_parser;
    std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;

    ChoiceState(const tok::Tokenizer& tok, const std::vector<std::string>& stops)
        : content_dec(tok), reasoning_dec(tok), stop_filter(stops) {}
  };

  auto emit_choice_tool_calls = [&](ChoiceState& cs, std::vector<ToolCall>& parsed_tcs) -> bool {
    const std::string id_prefix = "call_axd_" + std::to_string(req_num) + "_" + std::to_string(cs.index) + "_";
    auto accepted = accept_chunk_tool_calls(
        parsed_tcs, cs.acc_tool_calls.size(), fmt_opts.parallel_tool_calls, id_prefix,
        [&](const std::string& name) {
          return is_tool_call_permitted(name, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
        });
    for (auto& tc : accepted) {
      const size_t tc_idx = cs.acc_tool_calls.size();
      cs.acc_tool_calls.push_back(tc);
      if (stream) {
        std::lock_guard<std::mutex> slk(sse_mu);
        if (!ensure_sse_headers_locked()) return false;
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(cmpl_id);
        jw.key("object").value("chat.completion.chunk");
        jw.key("created").value(created_ts);
        jw.key("model").value(active_model_id);
        jw.key("choices").begin_array();
        jw.begin_object();
        jw.key("index").value(cs.index);
        jw.key("delta").begin_object();
        jw.key("tool_calls").begin_array();
        jw.begin_object();
        jw.key("index").value(static_cast<int64_t>(tc_idx));
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        jw.key("finish_reason").null();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        if (!send_sse_chunk(csock, "data: " + jw.str() + "\n\n", sse_chunked)) {
          client_disconnected.store(true);
          return false;
        }
      }
    }
    return true;
  };

  std::vector<std::unique_ptr<ChoiceState>> choices;
  std::vector<std::shared_ptr<spec::BatchJobHandle>> handles;
  choices.reserve(static_cast<size_t>(n_choices));
  handles.reserve(static_cast<size_t>(n_choices));

  for (int ci = 0; ci < n_choices; ++ci) {
    auto cs = std::make_unique<ChoiceState>(tok, stop_seqs);
    cs->index = ci;
    cs->in_thinking = (!is_muse && !is_gemma4) && enable_thinking && (rt->thought_end_tok_id >= 0);
    cs->use_think_parser = (!is_muse && !is_gemma4) && (rt->thought_end_tok_id < 0) && (!grammar);
    if (is_muse) {
      cs->muse_parser = std::make_unique<MuseOutputStreamParser>(
          tok, rt->start_tok_id, rt->thought_end_tok_id, rt->content_start_tok_id,
          muse_init_chan,
          (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
          fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
          fmt_opts.parallel_tool_calls);
    } else if (is_gemma4 && (schema_json.empty() || tools_active)) {
      cs->gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
          &tok,
          rt->gemma4_ctrl,
          /*parse_channels=*/true,
          /*initial_in_thought=*/false,
          fmt_opts.tools,
          tools_active,
          fmt_opts.tool_choice,
          fmt_opts.forced_tool_name,
          fmt_opts.parallel_tool_calls);
    }
    ChoiceState* csp = cs.get();
    choices.push_back(std::move(cs));

    spec::BatchRequest breq{};
    breq.prompt_tokens = prompt_ids;
    breq.max_new_tokens = max_tokens;
    breq.eos_id = tok.eos_id();
    breq.cfg = base_scfg;
    breq.cfg.seed = base_scfg.seed + static_cast<uint64_t>(ci);
    breq.cfg.window_size = (rt->rt.default_spec_window > 0) ? rt->rt.default_spec_window : cfg_.default_spec_window;
    breq.cfg.relax_r = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r : 0.0f;
    breq.cfg.relax_r_prose = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r_prose : 0.0f;
    breq.cfg.adaptive_relax = true;
    breq.cfg.extra_eos_ids = rt->extra_eos_ids;
    breq.cfg.grammar = grammar.get();
    breq.cfg.tokenizer = &tok;
    breq.cfg.mm_spans = mm_spans;
    breq.want_logprobs = want_logprobs;
    breq.top_logprobs = top_logprobs;
    breq.allow_prefix_cache = mm_spans.empty();
    breq.is_cancelled = [this, csock, &client_disconnected]() -> bool {
      if (client_disconnected.load() || stop_requested_.load()) return true;
      if (is_socket_disconnected(csock)) {
        client_disconnected.store(true);
        return true;
      }
      return false;
    };
    const bool buffer_non_muse_forced_tool = (!is_muse && constrained_tool_grammar);
    breq.on_token = [rt, csp, stream, buffer_non_muse_forced_tool, &fmt_opts,
                     &send_sse_delta, &emit_choice_tool_calls](int32_t tok_id, const spec::TokenLogprobInfo* lp) -> bool {
      if (lp) csp->acc_logprobs.push_back(*lp);
      if (csp->muse_parser) {
        MuseParsedChunk chunk;
        csp->muse_parser->push_token(tok_id, chunk);
        if (!chunk.reasoning_delta.empty()) {
          csp->acc_reasoning += chunk.reasoning_delta;
          if (stream && !send_sse_delta(csp->index, "reasoning_content", chunk.reasoning_delta, lp)) return false;
        }
        if (!chunk.content_delta.empty()) {
          std::string emit_chunk;
          const bool matched_stop = csp->stop_filter.push(chunk.content_delta, emit_chunk);
          if (!emit_chunk.empty()) {
            csp->acc_content += emit_chunk;
            if (stream && !send_sse_delta(csp->index, "content", emit_chunk, lp)) return false;
          }
          if (matched_stop) return false;
        }
        if (!chunk.tool_calls.empty()) {
          if (!emit_choice_tool_calls(*csp, chunk.tool_calls)) return false;
          if (!fmt_opts.parallel_tool_calls && !csp->acc_tool_calls.empty()) {
            csp->stopped_on_single_tool = true;
            return false;
          }
        }
        return true;
      }

      if (csp->gemma4_parser) {
        MuseParsedChunk chunk;
        csp->gemma4_parser->push_token(tok_id, chunk);
        if (!chunk.reasoning_delta.empty()) {
          csp->acc_reasoning += chunk.reasoning_delta;
          if (stream && !send_sse_delta(csp->index, "reasoning_content", chunk.reasoning_delta, lp)) return false;
        }
        if (!chunk.content_delta.empty()) {
          std::string emit_chunk;
          const bool matched_stop = csp->stop_filter.push(chunk.content_delta, emit_chunk);
          if (!emit_chunk.empty()) {
            csp->acc_content += emit_chunk;
            if (stream && !send_sse_delta(csp->index, "content", emit_chunk, lp)) return false;
          }
          if (matched_stop) return false;
        }
        if (!chunk.tool_calls.empty()) {
          if (!emit_choice_tool_calls(*csp, chunk.tool_calls)) return false;
          if (!fmt_opts.parallel_tool_calls && !csp->acc_tool_calls.empty()) {
            csp->stopped_on_single_tool = true;
            return false;
          }
        }
        return true;
      }

      if (csp->in_thinking) {
        if (tok_id == rt->thought_end_tok_id) {
          const std::string tail = csp->reasoning_dec.flush();
          if (!tail.empty()) {
            csp->acc_reasoning += tail;
            if (stream && !send_sse_delta(csp->index, "reasoning_content", tail, lp)) return false;
          }
          csp->in_thinking = false;
          return true;
        }
        const std::string piece = csp->reasoning_dec.push(tok_id, /*skip_special=*/true);
        if (!piece.empty()) {
          csp->acc_reasoning += piece;
          if (stream && !send_sse_delta(csp->index, "reasoning_content", piece, lp)) return false;
        }
        return true;
      }

      if (csp->use_think_parser) {
        std::string r_delta, c_delta;
        csp->think_parser.push_token(tok_id, rt->think_ids, csp->content_dec, r_delta, c_delta);
        if (!r_delta.empty()) {
          csp->acc_reasoning += r_delta;
          if (stream && !send_sse_delta(csp->index, "reasoning_content", r_delta, lp)) return false;
        }
        if (!c_delta.empty()) {
          std::string emit_chunk;
          const bool matched_stop = csp->stop_filter.push(c_delta, emit_chunk);
          if (!emit_chunk.empty()) {
            csp->acc_content += emit_chunk;
            if (stream && !send_sse_delta(csp->index, "content", emit_chunk, lp)) return false;
          }
          if (matched_stop) return false;
        }
        return true;
      }

      const std::string piece = csp->content_dec.push(tok_id, /*skip_special=*/true);
      if (piece.empty()) return true;
      std::string emit_chunk;
      const bool matched_stop = csp->stop_filter.push(piece, emit_chunk);
      if (!emit_chunk.empty()) {
        csp->acc_content += emit_chunk;
        if (stream && !buffer_non_muse_forced_tool && !send_sse_delta(csp->index, "content", emit_chunk, lp)) {
          return false;
        }
      }
      return !matched_stop;
    };
    handles.push_back(rt->scheduler->submit(std::move(breq)));
  }

  std::vector<spec::BatchJobResult> results;
  results.reserve(static_cast<size_t>(n_choices));
  for (int ci = 0; ci < n_choices; ++ci) {
    results.push_back(handles[static_cast<size_t>(ci)]->wait());
  }

  for (int ci = 0; ci < n_choices; ++ci) {
    if (!results[static_cast<size_t>(ci)].error.empty()) {
      if (!sse_headers_sent) {
        return send_json_error(csock, 500, "Internal Server Error",
                               "Inference failed: " + results[static_cast<size_t>(ci)].error,
                               keep_alive, cfg_.cors_origin);
      }
      return false;
    }
  }
  if (client_disconnected.load()) return false;

  // Flush trailing decoders & parse non-Muse tool calls
  int total_completion_tokens = 0;
  std::vector<std::string_view> finish_reasons(static_cast<size_t>(n_choices), "stop");
  for (int ci = 0; ci < n_choices; ++ci) {
    auto& cs = *choices[static_cast<size_t>(ci)];
    const auto& res = results[static_cast<size_t>(ci)].spec;
    const bool buffer_non_muse_forced_tool = (!is_muse && constrained_tool_grammar);

    if (cs.muse_parser) {
      MuseParsedChunk tail;
      cs.muse_parser->finish(tail);
      if (!tail.reasoning_delta.empty()) {
        cs.acc_reasoning += tail.reasoning_delta;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", tail.reasoning_delta, nullptr);
      }
      if (!tail.content_delta.empty()) {
        std::string emit_tail;
        (void)cs.stop_filter.push(tail.content_delta, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
        }
      }
      const std::string held_tail = cs.stop_filter.flush();
      if (!held_tail.empty()) {
        cs.acc_content += held_tail;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", held_tail, nullptr);
      }
      if (!tail.tool_calls.empty() && !client_disconnected.load()) {
        (void)emit_choice_tool_calls(cs, tail.tool_calls);
      }
    } else if (cs.gemma4_parser) {
      MuseParsedChunk tail;
      cs.gemma4_parser->finish(tail);
      if (!tail.reasoning_delta.empty()) {
        cs.acc_reasoning += tail.reasoning_delta;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", tail.reasoning_delta, nullptr);
      }
      if (!tail.content_delta.empty()) {
        std::string emit_tail;
        (void)cs.stop_filter.push(tail.content_delta, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
        }
      }
      const std::string held_tail = cs.stop_filter.flush();
      if (!held_tail.empty()) {
        cs.acc_content += held_tail;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", held_tail, nullptr);
      }
      if (!tail.tool_calls.empty() && !client_disconnected.load()) {
        (void)emit_choice_tool_calls(cs, tail.tool_calls);
      }
    } else if (cs.in_thinking) {
      const std::string rtail = cs.reasoning_dec.flush();
      if (!rtail.empty()) {
        cs.acc_reasoning += rtail;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", rtail, nullptr);
      }
    } else if (cs.use_think_parser) {
      const std::string ctail = cs.content_dec.flush();
      if (!ctail.empty()) {
        std::string r_delta, c_delta;
        cs.think_parser.push(ctail, r_delta, c_delta);
        if (!r_delta.empty()) {
          cs.acc_reasoning += r_delta;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", r_delta, nullptr);
        }
        if (!c_delta.empty()) {
          std::string emit_tail;
          (void)cs.stop_filter.push(c_delta, emit_tail);
          if (!emit_tail.empty()) {
            cs.acc_content += emit_tail;
            if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
          }
        }
      }
      std::string r_fin, c_fin;
      cs.think_parser.finish(r_fin, c_fin);
      if (!r_fin.empty()) {
        cs.acc_reasoning += r_fin;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "reasoning_content", r_fin, nullptr);
      }
      if (!c_fin.empty()) {
        std::string emit_tail;
        (void)cs.stop_filter.push(c_fin, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", emit_tail, nullptr);
        }
      }
      const std::string held_tail = cs.stop_filter.flush();
      if (!held_tail.empty()) {
        cs.acc_content += held_tail;
        if (stream && !client_disconnected.load()) (void)send_sse_delta(ci, "content", held_tail, nullptr);
      }
    } else {
      const std::string ctail = cs.content_dec.flush();
      if (!ctail.empty()) {
        std::string emit_tail;
        (void)cs.stop_filter.push(ctail, emit_tail);
        if (!emit_tail.empty()) {
          cs.acc_content += emit_tail;
          if (stream && !buffer_non_muse_forced_tool && !client_disconnected.load()) {
            (void)send_sse_delta(ci, "content", emit_tail, nullptr);
          }
        }
      }
      const std::string held_tail = cs.stop_filter.flush();
      if (!held_tail.empty()) {
        cs.acc_content += held_tail;
        if (stream && !buffer_non_muse_forced_tool && !client_disconnected.load()) {
          (void)send_sse_delta(ci, "content", held_tail, nullptr);
        }
      }
    }

    if (!is_muse && !is_gemma4 && tools_active && cs.acc_tool_calls.empty()) {
      auto generic_tcs = parse_generic_tool_calls(cs.acc_content, fmt_opts.tools, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
      if (!generic_tcs.empty()) {
        if (buffer_non_muse_forced_tool || fmt_opts.tool_choice != ToolChoiceMode::Auto) {
          cs.acc_content.clear();
        }
        (void)emit_choice_tool_calls(cs, generic_tcs);
      }
    }

    const int comp_toks = std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
    total_completion_tokens += comp_toks;
    const FinishReasonDerivation c_fr = derive_canonical_finish_reason(
        !cs.acc_tool_calls.empty(), cs.stop_filter.hit_stop(), res.hit_stop_token, cs.stopped_on_single_tool);
    finish_reasons[static_cast<size_t>(ci)] =
        (c_fr.stop_reason == "stop_sequence") ? "stop" : c_fr.stop_reason;
  }

  const auto& res0 = results[0].spec;
  if (forced_tool && n_choices == 1 && (res0.hit_stop_token || choices[0]->stop_filter.hit_stop()) &&
      choices[0]->acc_tool_calls.empty()) {
    const std::string err_msg =
        (fmt_opts.tool_choice == ToolChoiceMode::Named)
            ? ("Model finished without invoking required tool '" + fmt_opts.forced_tool_name + "'")
            : "Model finished without invoking any required tool";
    if (!stream || !sse_headers_sent) {
      return send_json_error(csock, 502, "Bad Gateway", err_msg, keep_alive, cfg_.cors_origin);
    }
    if (!client_disconnected.load()) {
      vx::JsonWriter ejw;
      ejw.begin_object();
      ejw.key("error").begin_object();
      ejw.key("message").value(err_msg);
      ejw.key("type").value("server_error");
      ejw.key("code").value("required_tool_not_called");
      ejw.end_object();
      ejw.end_object();
      (void)send_sse_chunk(csock, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n", sse_chunked);
      (void)finish_sse_chunked(csock, sse_chunked);
    }
    return !client_disconnected.load();
  }

  std::printf("[REQ #%llu] n=%d prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s%s\n",
              static_cast<unsigned long long>(req_num),
              n_choices,
              prompt_len,
              res0.reused_prefix_tokens,
              res0.prefilled_tokens,
              res0.prefill_ms,
              total_completion_tokens,
              res0.gen_ms,
              res0.tok_per_sec(),
              res0.mean_tau(),
              stream ? "yes" : "no",
              grammar ? " | grammar" : "",
              !choices[0]->acc_tool_calls.empty() ? " | tool_calls" : "");

  if (stream) {
    if (client_disconnected.load()) return false;
    {
      std::lock_guard<std::mutex> slk(sse_mu);
      if (!ensure_sse_headers_locked()) return false;
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("chat.completion.chunk");
      jw.key("created").value(created_ts);
      jw.key("model").value(active_model_id);
      jw.key("choices").begin_array();
      for (int ci = 0; ci < n_choices; ++ci) {
        jw.begin_object();
        jw.key("index").value(ci);
        jw.key("delta").begin_object().end_object();
        jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
        jw.end_object();
      }
      jw.end_array();
      if (!include_usage_chunk) {
        write_usage_and_telemetry(jw, prompt_len, total_completion_tokens, res0);
      }
      jw.end_object();

      std::string tail_frames = "data: " + jw.str() + "\n\n";
      if (include_usage_chunk) {
        vx::JsonWriter ujw;
        ujw.begin_object();
        ujw.key("id").value(cmpl_id);
        ujw.key("object").value("chat.completion.chunk");
        ujw.key("created").value(created_ts);
        ujw.key("model").value(active_model_id);
        ujw.key("choices").begin_array().end_array();
        write_usage_and_telemetry(ujw, prompt_len, total_completion_tokens, res0);
        ujw.end_object();
        tail_frames += "data: " + ujw.str() + "\n\n";
      }
      tail_frames += "data: [DONE]\n\n";
      if (!send_sse_chunk(csock, tail_frames, sse_chunked) || !finish_sse_chunked(csock, sse_chunked)) {
        return false;
      }
    }
    return sse_chunked;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("chat.completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(active_model_id);
  jw.key("choices").begin_array();
  for (int ci = 0; ci < n_choices; ++ci) {
    const auto& cs = *choices[static_cast<size_t>(ci)];
    jw.begin_object();
    jw.key("index").value(ci);
    jw.key("message").begin_object();
    jw.key("role").value("assistant");
    if (!cs.acc_tool_calls.empty() && cs.acc_content.empty()) {
      jw.key("content").null();
    } else {
      jw.key("content").value(cs.acc_content);
    }
    if (!cs.acc_reasoning.empty()) {
      jw.key("reasoning_content").value(cs.acc_reasoning);
    }
    if (!cs.acc_tool_calls.empty()) {
      jw.key("tool_calls").begin_array();
      for (const auto& tc : cs.acc_tool_calls) {
        jw.begin_object();
        jw.key("id").value(tc.id);
        jw.key("type").value("function");
        jw.key("function").begin_object();
        jw.key("name").value(tc.name);
        jw.key("arguments").value(tc.arguments);
        jw.end_object();
        jw.end_object();
      }
      jw.end_array();
    }
    jw.end_object();
    if (want_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("content").begin_array();
      for (const auto& lpi : cs.acc_logprobs) {
        write_chat_token_logprob_item(jw, tok, lpi);
      }
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(ci)]);
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, prompt_len, total_completion_tokens, res0);
  jw.end_object();

  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_text_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);

  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  if (!body.is_object()) {
    return send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object",
                           keep_alive, cfg_.cors_origin);
  }
  const std::string req_m = body.find("model") ? body.find("model")->as_string("") : "";
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, req_m, keep_alive, rlk, rt)) return false;
  const auto& tok = *rt->rt.tokenizer;
  const std::string& active_model_id = rt->rt.model_id;
  const int max_ctx = rt->rt.max_context;

  const JsonValue* pv = body.find("prompt");
  if (!pv) {
    return send_json_error(csock, 400, "Bad Request", "'prompt' is required", keep_alive, cfg_.cors_origin);
  }

  std::vector<std::vector<int32_t>> prompt_list;
  auto parse_tok_arr = [&](const JsonValue& arr, std::vector<int32_t>& out_ids) -> bool {
    out_ids.clear();
    out_ids.reserve(arr.arr.size());
    for (const auto& x : arr.arr) {
      if (!x.is_number()) return false;
      const int64_t tid = x.as_int64(-1);
      if (tid < 0 || tid >= tok.vocab_size()) return false;
      out_ids.push_back(static_cast<int32_t>(tid));
    }
    return !out_ids.empty();
  };

  if (pv->is_string()) {
    auto ids = tok.encode(pv->str);
    if (ids.empty()) return send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", keep_alive, cfg_.cors_origin);
    prompt_list.push_back(std::move(ids));
  } else if (pv->is_array() && !pv->arr.empty()) {
    if (pv->arr[0].is_string()) {
      for (const auto& elem : pv->arr) {
        if (!elem.is_string()) return send_json_error(csock, 400, "Bad Request", "Mixed types in 'prompt' array", keep_alive, cfg_.cors_origin);
        auto ids = tok.encode(elem.str);
        if (ids.empty()) return send_json_error(csock, 400, "Bad Request", "Encoded prompt entry is empty", keep_alive, cfg_.cors_origin);
        prompt_list.push_back(std::move(ids));
      }
    } else if (pv->arr[0].is_number()) {
      std::vector<int32_t> ids;
      if (!parse_tok_arr(*pv, ids)) return send_json_error(csock, 400, "Bad Request", "Invalid token ID array in 'prompt'", keep_alive, cfg_.cors_origin);
      prompt_list.push_back(std::move(ids));
    } else if (pv->arr[0].is_array()) {
      for (const auto& sub : pv->arr) {
        std::vector<int32_t> ids;
        if (!sub.is_array() || !parse_tok_arr(sub, ids)) {
          return send_json_error(csock, 400, "Bad Request", "Invalid nested token ID array in 'prompt'", keep_alive, cfg_.cors_origin);
        }
        prompt_list.push_back(std::move(ids));
      }
    } else {
      return send_json_error(csock, 400, "Bad Request", "Unsupported 'prompt' array element type", keep_alive, cfg_.cors_origin);
    }
  } else {
    return send_json_error(csock, 400, "Bad Request", "'prompt' must be a string, string array, or token-ID array", keep_alive, cfg_.cors_origin);
  }

  int n_per_prompt = 1;
  if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
    if (!nv->is_number()) return send_json_error(csock, 400, "Bad Request", "'n' must be an integer in [1, 16]", keep_alive, cfg_.cors_origin);
    const int64_t ni = nv->as_int64(-1);
    if (ni < 1 || ni > 16) return send_json_error(csock, 400, "Bad Request", "'n' must be in [1, 16]", keep_alive, cfg_.cors_origin);
    n_per_prompt = static_cast<int>(ni);
  }
  const int total_choices = static_cast<int>(prompt_list.size()) * n_per_prompt;
  if (total_choices > 64) {
    return send_json_error(csock, 400, "Bad Request", "Total batched completions (prompts * n) exceeds 64", keep_alive, cfg_.cors_origin);
  }

  bool want_logprobs = false;
  int top_logprobs = 0;
  if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
    if (lpv->is_bool()) {
      want_logprobs = lpv->b;
      top_logprobs = lpv->b ? 1 : 0;
    } else if (lpv->is_number()) {
      const int64_t k = lpv->as_int64(-1);
      if (k < 0 || k > 20) return send_json_error(csock, 400, "Bad Request", "'logprobs' must be in [0, 20]", keep_alive, cfg_.cors_origin);
      want_logprobs = true;
      top_logprobs = static_cast<int>(k);
    } else {
      return send_json_error(csock, 400, "Bad Request", "'logprobs' must be an integer or boolean", keep_alive, cfg_.cors_origin);
    }
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  spec::SpecConfig base_scfg;
  int max_tokens = resolve_default_max_tokens();
  std::string samp_err;
  if (!parse_sampling_params(body, base_scfg, max_tokens, samp_err)) {
    return send_json_error(csock, 400, "Bad Request", samp_err, keep_alive, cfg_.cors_origin);
  }

  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) stop_seqs.push_back(st->str);
    else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }

  int total_prompt_tokens = 0;
  for (const auto& pids : prompt_list) {
    const int plen = static_cast<int>(pids.size());
    if (max_ctx - plen - 16 < 1) {
      return send_json_error(csock, 400, "Bad Request",
                             "Prompt length (" + std::to_string(plen) + " tokens) exceeds server --ctx " +
                                 std::to_string(max_ctx),
                             keep_alive, cfg_.cors_origin);
    }
    total_prompt_tokens += plen;
  }

  const uint64_t req_num = req_seq_.fetch_add(1) + 1;
  const std::string cmpl_id = "cmpl-axd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  const bool sse_chunked = stream && keep_alive;
  std::mutex sse_mu;
  bool sse_headers_sent = false;
  std::atomic<bool> client_disconnected{false};

  auto send_text_sse = [&](int choice_idx, std::string_view text, std::string_view finish_r) -> bool {
    std::lock_guard<std::mutex> slk(sse_mu);
    if (client_disconnected.load()) return false;
    if (!sse_headers_sent) {
      sse_headers_sent = true;
      const std::string hdr = build_stream_http_headers("text/event-stream; charset=utf-8", sse_chunked, cfg_.cors_origin);
      if (!send_all(csock, hdr)) {
        client_disconnected.store(true);
        return false;
      }
    }
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("text_completion");
    jw.key("created").value(created_ts);
    jw.key("model").value(active_model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(choice_idx);
    jw.key("text").value(text);
    if (finish_r.empty()) jw.key("finish_reason").null();
    else jw.key("finish_reason").value(finish_r);
    jw.end_object();
    jw.end_array();
    jw.end_object();
    if (!send_sse_chunk(csock, "data: " + jw.str() + "\n\n", sse_chunked)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  struct TextChoiceCtx {
    int index = 0;
    std::string acc_text;
    std::vector<spec::TokenLogprobInfo> acc_logprobs;
    std::vector<int> text_offsets;
    tok::StreamDecoder dec;
    StopSequenceFilter stop_filter;
    TextChoiceCtx(const tok::Tokenizer& tok_ref, const std::vector<std::string>& stops)
        : dec(tok_ref), stop_filter(stops) {}
  };

  std::vector<std::unique_ptr<TextChoiceCtx>> ctxs;
  std::vector<std::shared_ptr<spec::BatchJobHandle>> handles;
  ctxs.reserve(static_cast<size_t>(total_choices));
  handles.reserve(static_cast<size_t>(total_choices));

  int g_idx = 0;
  for (size_t pi = 0; pi < prompt_list.size(); ++pi) {
    const auto& pids = prompt_list[pi];
    const int avail = max_ctx - static_cast<int>(pids.size()) - 16;
    const int req_max = std::min(max_tokens, avail);
    for (int ni = 0; ni < n_per_prompt; ++ni, ++g_idx) {
      auto ctx = std::make_unique<TextChoiceCtx>(tok, stop_seqs);
      ctx->index = g_idx;
      TextChoiceCtx* ctxp = ctx.get();
      ctxs.push_back(std::move(ctx));

      spec::BatchRequest breq{};
      breq.prompt_tokens = pids;
      breq.max_new_tokens = req_max;
      breq.eos_id = tok.eos_id();
      breq.cfg = base_scfg;
      breq.cfg.seed = base_scfg.seed + static_cast<uint64_t>(g_idx);
      breq.cfg.window_size = (rt->rt.default_spec_window > 0) ? rt->rt.default_spec_window : cfg_.default_spec_window;
      breq.cfg.relax_r = (breq.cfg.temperature <= 0.0f) ? cfg_.default_relax_r : 0.0f;
      breq.cfg.relax_r_prose = (breq.cfg.temperature <= 0.0f) ? cfg_.default_relax_r_prose : 0.0f;
      breq.cfg.adaptive_relax = true;
      breq.cfg.extra_eos_ids = rt->extra_eos_ids;
      breq.cfg.tokenizer = &tok;
      breq.want_logprobs = want_logprobs;
      breq.top_logprobs = top_logprobs;
      breq.allow_prefix_cache = true;
      breq.is_cancelled = [this, csock, &client_disconnected]() -> bool {
        if (client_disconnected.load() || stop_requested_.load()) return true;
        if (is_socket_disconnected(csock)) {
          client_disconnected.store(true);
          return true;
        }
        return false;
      };
      breq.on_token = [ctxp, stream, &send_text_sse](int32_t tok_id, const spec::TokenLogprobInfo* lp) -> bool {
        if (lp) {
          ctxp->text_offsets.push_back(static_cast<int>(ctxp->acc_text.size()));
          ctxp->acc_logprobs.push_back(*lp);
        }
        const std::string piece = ctxp->dec.push(tok_id, /*skip_special=*/true);
        if (piece.empty()) return true;
        std::string emit_chunk;
        const bool matched_stop = ctxp->stop_filter.push(piece, emit_chunk);
        if (!emit_chunk.empty()) {
          ctxp->acc_text += emit_chunk;
          if (stream && !send_text_sse(ctxp->index, emit_chunk, "")) return false;
        }
        return !matched_stop;
      };
      handles.push_back(rt->scheduler->submit(std::move(breq)));
    }
  }

  std::vector<spec::BatchJobResult> results;
  results.reserve(static_cast<size_t>(total_choices));
  for (int i = 0; i < total_choices; ++i) {
    results.push_back(handles[static_cast<size_t>(i)]->wait());
  }
  for (int i = 0; i < total_choices; ++i) {
    if (!results[static_cast<size_t>(i)].error.empty()) {
      if (!sse_headers_sent) {
        return send_json_error(csock, 500, "Internal Server Error",
                               "Inference failed: " + results[static_cast<size_t>(i)].error,
                               keep_alive, cfg_.cors_origin);
      }
      return false;
    }
  }
  if (client_disconnected.load()) return false;

  int total_completion_tokens = 0;
  std::vector<std::string_view> finish_reasons(static_cast<size_t>(total_choices), "stop");
  for (int i = 0; i < total_choices; ++i) {
    auto& ctx = *ctxs[static_cast<size_t>(i)];
    const auto& res = results[static_cast<size_t>(i)].spec;
    const std::string ctail = ctx.dec.flush();
    if (!ctail.empty()) {
      std::string emit_tail;
      (void)ctx.stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        ctx.acc_text += emit_tail;
        if (stream && !client_disconnected.load()) (void)send_text_sse(i, emit_tail, "");
      }
    }
    const std::string held_tail = ctx.stop_filter.flush();
    if (!held_tail.empty()) {
      ctx.acc_text += held_tail;
      if (stream && !client_disconnected.load()) (void)send_text_sse(i, held_tail, "");
    }
    total_completion_tokens += std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
    finish_reasons[static_cast<size_t>(i)] = (res.hit_stop_token || ctx.stop_filter.hit_stop()) ? "stop" : "length";
  }

  if (stream) {
    if (client_disconnected.load()) return false;
    for (int i = 0; i < total_choices; ++i) {
      if (!send_text_sse(i, "", finish_reasons[static_cast<size_t>(i)])) return false;
    }
    if (!send_sse_chunk(csock, "data: [DONE]\n\n", sse_chunked) || !finish_sse_chunked(csock, sse_chunked)) {
      return false;
    }
    return sse_chunked;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("text_completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(active_model_id);
  jw.key("choices").begin_array();
  for (int i = 0; i < total_choices; ++i) {
    const auto& ctx = *ctxs[static_cast<size_t>(i)];
    jw.begin_object();
    jw.key("index").value(i);
    jw.key("text").value(ctx.acc_text);
    if (want_logprobs) {
      jw.key("logprobs").begin_object();
      jw.key("tokens").begin_array();
      for (const auto& lpi : ctx.acc_logprobs) jw.value(tok.token_to_bytes(lpi.token_id));
      jw.end_array();
      jw.key("token_logprobs").begin_array();
      for (const auto& lpi : ctx.acc_logprobs) jw.value(static_cast<double>(lpi.logprob));
      jw.end_array();
      jw.key("top_logprobs").begin_array();
      for (const auto& lpi : ctx.acc_logprobs) {
        jw.begin_object();
        for (const auto& t : lpi.top_logprobs) {
          jw.key(tok.token_to_bytes(t.id)).value(static_cast<double>(t.logprob));
        }
        jw.end_object();
      }
      jw.end_array();
      jw.key("text_offset").begin_array();
      for (int off : ctx.text_offsets) jw.value(off);
      jw.end_array();
      jw.end_object();
    } else {
      jw.key("logprobs").null();
    }
    jw.key("finish_reason").value(finish_reasons[static_cast<size_t>(i)]);
    jw.end_object();
  }
  jw.end_array();
  write_usage_and_telemetry(jw, total_prompt_tokens, total_completion_tokens, results[0].spec);
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

struct OpenAIServer::PreparedCanonicalPrompt {
  ChatFormatOptions fmt_opts;
  MuseInitialChannel muse_init_chan = MuseInitialChannel::User;
  bool tools_active = false;
  bool forced_tool = false;
  bool enable_thinking = false;
  std::string grammar_schema;
  bool constrained_tool_grammar = false;
  std::vector<int32_t> prompt_ids;
  std::vector<std::shared_ptr<const vision::VisionEncodeResult>> img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
};

bool OpenAIServer::prepare_canonical_prompt(ActiveRuntime& rt,
                                            const CanonicalChatInput& cin,
                                            PreparedCanonicalPrompt& out,
                                            std::string& err_out) {
  out = PreparedCanonicalPrompt{};
  auto& target = *rt.rt.target;
  auto* vision_encoder = rt.rt.vision_encoder;
  const auto& tok = *rt.rt.tokenizer;

  out.fmt_opts.tools = cin.tools;
  out.fmt_opts.tool_choice = cin.tool_choice;
  out.fmt_opts.forced_tool_name = cin.forced_tool_name;
  out.fmt_opts.parallel_tool_calls = cin.parallel_tool_calls;
  out.fmt_opts.response_schema_json = cin.response_schema_json;
  out.fmt_opts.template_hint = target.spec().chat_template_hint;

  const bool is_muse = (target.spec().family == model::Family::MuseGlimmer);
  const bool is_gemma4 = (target.spec().family == model::Family::Gemma4);
  out.tools_active = (!out.fmt_opts.tools.empty() && out.fmt_opts.tool_choice != ToolChoiceMode::None);
  out.forced_tool = out.tools_active &&
                    (out.fmt_opts.tool_choice == ToolChoiceMode::Required ||
                     out.fmt_opts.tool_choice == ToolChoiceMode::Named);

  bool enable_thinking = cin.has_explicit_thinking ? cin.explicit_thinking : false;
  std::string reasoning_effort = cin.reasoning_effort;
  if (reasoning_effort.empty() && is_muse) reasoning_effort = "auto";
  if (!cin.has_explicit_thinking) {
    if (!cin.response_schema_json.empty() && !out.tools_active) {
      enable_thinking = false;
    } else if (out.forced_tool && !is_muse && !is_gemma4) {
      enable_thinking = false;
    } else if (is_muse) {
      enable_thinking = out.tools_active
                            ? true
                            : should_use_muse_thinking_auto(cin.messages, !cin.response_schema_json.empty());
    }
  }
  out.enable_thinking = enable_thinking;
  out.fmt_opts.enable_thinking = enable_thinking;
  out.fmt_opts.reasoning_effort = reasoning_effort;

  std::vector<std::string> all_image_sources;
  for (const auto& m : cin.messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder) {
    err_out = "Image inputs require starting axd serve with --mmproj <vision.gguf>";
    return false;
  }

  if (out.forced_tool && !is_gemma4 &&
      (!is_muse || (out.fmt_opts.tool_choice == ToolChoiceMode::Named && !enable_thinking))) {
    out.grammar_schema = build_constrained_tool_schema(
        out.fmt_opts.tools, out.fmt_opts.tool_choice, out.fmt_opts.forced_tool_name);
    out.constrained_tool_grammar = !out.grammar_schema.empty();
  } else if (!out.tools_active && !cin.response_schema_json.empty()) {
    out.grammar_schema = cin.response_schema_json;
  }

  const std::string formatted_prompt =
      format_chat_messages(target.spec().family, cin.messages, out.fmt_opts, &out.muse_init_chan);
  const std::vector<int32_t> raw_prompt_ids = tok.encode(formatted_prompt);
  if (raw_prompt_ids.empty()) {
    err_out = "Encoded prompt is empty";
    return false;
  }

  if (!all_image_sources.empty()) {
    out.img_results.reserve(all_image_sources.size());
    try {
      {
        std::lock_guard<std::mutex> vlk(rt.vision_mu);
        for (const auto& src : all_image_sources) {
          const uint64_t h = hash_image_source_key(src, cfg_.allow_local_images);
          std::shared_ptr<const vision::VisionEncodeResult> hit;
          for (auto it = rt.vision_lru.begin(); it != rt.vision_lru.end(); ++it) {
            if (it->first == h) {
              hit = it->second;
              auto entry = std::move(*it);
              rt.vision_lru.erase(it);
              rt.vision_lru.push_back(std::move(entry));
              break;
            }
          }
          if (!hit) {
            hit = std::make_shared<vision::VisionEncodeResult>(
                vision_encoder->encode_source(src, cfg_.allow_local_images, cfg_.allow_remote_images));
            if (rt.vision_lru.size() >= 16) rt.vision_lru.erase(rt.vision_lru.begin());
            rt.vision_lru.emplace_back(h, hit);
          }
          out.img_results.push_back(std::move(hit));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, out.img_results, vision_encoder->spec(), out.prompt_ids, out.mm_spans);
    } catch (const std::exception& e) {
      err_out = std::string("Vision encoding failed: ") + e.what();
      return false;
    }
  } else {
    out.prompt_ids = raw_prompt_ids;
  }
  return true;
}

bool OpenAIServer::run_canonical_chat(ActiveRuntime& rt,
                                      uintptr_t sock_handle,
                                      const CanonicalChatInput& cin,
                                      CanonicalWire wire,
                                      bool keep_alive,
                                      CanonicalChatOutcome* out_outcome) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  auto send_err = [&](int code, std::string_view text, std::string_view msg) -> bool {
    if (wire == CanonicalWire::Anthropic) {
      return send_anthropic_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
    }
    return send_json_error(csock, code, text, msg, keep_alive, cfg_.cors_origin);
  };

  auto& target = *rt.rt.target;
  const auto& tok = *rt.rt.tokenizer;
  const std::string& active_model_id = rt.rt.model_id;
  const int max_ctx = rt.rt.max_context;

  const bool is_muse = (target.spec().family == model::Family::MuseGlimmer);
  const bool is_gemma4 = (target.spec().family == model::Family::Gemma4);

  PreparedCanonicalPrompt prep;
  std::string prep_err;
  if (!prepare_canonical_prompt(rt, cin, prep, prep_err)) {
    return send_err(400, "Bad Request", prep_err);
  }
  const auto& fmt_opts = prep.fmt_opts;
  const bool tools_active = prep.tools_active;
  const bool enable_thinking = prep.enable_thinking;
  const bool constrained_tool_grammar = prep.constrained_tool_grammar;
  const MuseInitialChannel muse_init_chan = prep.muse_init_chan;
  const std::string& grammar_schema_to_compile = prep.grammar_schema;
  auto& prompt_ids = prep.prompt_ids;
  auto& mm_spans = prep.mm_spans;

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = max_ctx - prompt_len - 16;
  if (avail_gen < 1) {
    return send_err(400, "Bad Request",
                    "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                        std::to_string(max_ctx));
  }
  const int max_tokens = std::min(cin.max_tokens > 0 ? cin.max_tokens : resolve_default_max_tokens(), avail_gen);

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (!grammar_schema_to_compile.empty()) {
    try {
      std::shared_ptr<const spec::VocabByteTrie> trie;
      {
        std::lock_guard<std::mutex> tlk(rt.trie_mu);
        if (!rt.vocab_trie) rt.vocab_trie = spec::VocabByteTrie::build(tok);
        trie = rt.vocab_trie;
      }
      grammar = std::make_unique<spec::JsonSchemaGrammar>(grammar_schema_to_compile, std::move(trie), rt.all_end_toks);
    } catch (const std::exception& e) {
      return send_err(400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what());
    }
  }

  const uint64_t req_num = req_seq_.fetch_add(1) + 1;
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
  const std::string req_id = (wire == CanonicalWire::Anthropic)
                                 ? ("msg_axd_" + std::to_string(req_num))
                                 : (wire == CanonicalWire::Responses ? ("resp_axd_" + std::to_string(req_num))
                                                                     : ("axd_" + std::to_string(req_num)));

  tok::StreamDecoder content_dec(tok);
  tok::StreamDecoder reasoning_dec(tok);
  StopSequenceFilter stop_filter(cin.stop_sequences);
  std::unique_ptr<MuseOutputStreamParser> muse_parser;
  std::unique_ptr<Gemma4OutputStreamParser> gemma4_parser;
  bool in_thinking = (!is_muse && !is_gemma4) && enable_thinking && (rt.thought_end_tok_id >= 0);
  const bool use_think_parser = (!is_muse && !is_gemma4) && (rt.thought_end_tok_id < 0) && (!grammar);
  ThinkTagStreamParser think_parser(false);

  if (is_muse) {
    muse_parser = std::make_unique<MuseOutputStreamParser>(
        tok, rt.start_tok_id, rt.thought_end_tok_id, rt.content_start_tok_id,
        muse_init_chan,
        (muse_init_chan == MuseInitialChannel::Tool) ? fmt_opts.forced_tool_name : "",
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
        fmt_opts.parallel_tool_calls);
  } else if (is_gemma4 && (cin.response_schema_json.empty() || tools_active)) {
    gemma4_parser = std::make_unique<Gemma4OutputStreamParser>(
        &tok, rt.gemma4_ctrl, /*parse_channels=*/true, /*initial_in_thought=*/false,
        fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name,
        fmt_opts.parallel_tool_calls);
  }

  std::string acc_content;
  std::string acc_reasoning;
  std::vector<ToolCall> acc_tool_calls;
  std::vector<ResponseOutputItem> ordered_resp_items;
  int resp_rs_seq = 0;
  int resp_msg_seq = 0;
  int resp_fc_seq = 0;
  auto record_resp_reasoning = [&](std::string_view delta) {
    if (delta.empty()) return;
    if (ordered_resp_items.empty() || ordered_resp_items.back().kind != ResponseOutputItem::Kind::Reasoning) {
      ResponseOutputItem it;
      it.kind = ResponseOutputItem::Kind::Reasoning;
      it.id = (resp_rs_seq == 0) ? ("rs_" + req_id) : ("rs_" + req_id + "_" + std::to_string(resp_rs_seq));
      ++resp_rs_seq;
      ordered_resp_items.push_back(std::move(it));
    }
    ordered_resp_items.back().text.append(delta.data(), delta.size());
  };
  auto record_resp_text = [&](std::string_view delta) {
    if (delta.empty()) return;
    if (ordered_resp_items.empty() || ordered_resp_items.back().kind != ResponseOutputItem::Kind::Message) {
      ResponseOutputItem it;
      it.kind = ResponseOutputItem::Kind::Message;
      it.id = (resp_msg_seq == 0) ? ("msg_" + req_id) : ("msg_" + req_id + "_" + std::to_string(resp_msg_seq));
      ++resp_msg_seq;
      ordered_resp_items.push_back(std::move(it));
    }
    ordered_resp_items.back().text.append(delta.data(), delta.size());
  };
  auto record_resp_tool = [&](const ToolCall& tc) {
    ResponseOutputItem it;
    it.kind = ResponseOutputItem::Kind::FunctionCall;
    it.id = "fc_" + req_id + "_" + std::to_string(resp_fc_seq++);
    it.tool_call = tc;
    ordered_resp_items.push_back(std::move(it));
  };

  const bool stream = cin.stream;
  const bool chunked_ka = stream && keep_alive;
  std::mutex stream_mu;
  bool stream_headers_sent = false;
  std::atomic<bool> client_disconnected{false};

  std::unique_ptr<AnthropicSseFormatter> anth_sse;
  std::unique_ptr<ResponsesSseFormatter> resp_sse;
  if (stream && wire == CanonicalWire::Anthropic) {
    anth_sse = std::make_unique<AnthropicSseFormatter>(
        req_id, active_model_id, prompt_len, 0, fmt_opts.parallel_tool_calls);
  } else if (stream && wire == CanonicalWire::Responses) {
    resp_sse = std::make_unique<ResponsesSseFormatter>(
        req_id, active_model_id, created_ts, fmt_opts.parallel_tool_calls);
  }

  auto emit_frame = [&](const std::string& frame) -> bool {
    if (frame.empty()) return true;
    if (!send_sse_chunk(csock, frame, chunked_ka)) {
      client_disconnected.store(true);
      return false;
    }
    return true;
  };

  auto ensure_stream_started_locked = [&]() -> bool {
    if (client_disconnected.load()) return false;
    if (stream_headers_sent) return true;
    stream_headers_sent = true;
    const std::string_view ctype =
        (wire == CanonicalWire::OllamaChat || wire == CanonicalWire::OllamaGenerate)
            ? std::string_view("application/x-ndjson; charset=utf-8")
            : std::string_view("text/event-stream; charset=utf-8");
    const std::string hdr = build_stream_http_headers(ctype, chunked_ka, cfg_.cors_origin);
    if (!send_all(csock, hdr)) {
      client_disconnected.store(true);
      return false;
    }
    if (anth_sse) {
      if (!emit_frame(anth_sse->emit_start())) return false;
    } else if (resp_sse) {
      if (!emit_frame(resp_sse->emit_start())) return false;
    }
    return true;
  };

  auto emit_delta_locked = [&](std::string_view think_delta,
                               std::string_view text_delta,
                               const std::vector<ToolCall>& tcs) -> bool {
    if (!stream) return true;
    if (!ensure_stream_started_locked()) return false;
    if (wire == CanonicalWire::Anthropic) {
      if (!think_delta.empty() && !emit_frame(anth_sse->emit_thinking_delta(think_delta))) return false;
      if (!text_delta.empty() && !emit_frame(anth_sse->emit_text_delta(text_delta))) return false;
      for (const auto& tc : tcs) {
        if (!emit_frame(anth_sse->emit_tool_call(tc))) return false;
      }
      return true;
    }
    if (wire == CanonicalWire::Responses) {
      if (!think_delta.empty() && !emit_frame(resp_sse->emit_reasoning_delta(think_delta))) return false;
      if (!text_delta.empty() && !emit_frame(resp_sse->emit_text_delta(text_delta))) return false;
      for (const auto& tc : tcs) {
        if (!emit_frame(resp_sse->emit_tool_call(tc))) return false;
      }
      return true;
    }
    if (wire == CanonicalWire::OllamaChat) {
      if (!think_delta.empty() || !text_delta.empty() || !tcs.empty()) {
        return emit_frame(format_ollama_chat_chunk_ndjson(active_model_id, text_delta, think_delta, tcs, false));
      }
      return true;
    }
    if (!think_delta.empty() || !text_delta.empty()) {
      return emit_frame(format_ollama_generate_chunk_ndjson(active_model_id, text_delta, think_delta, false));
    }
    return true;
  };

  const bool buffer_non_muse_forced_tool = (!is_muse && constrained_tool_grammar);
  bool stopped_on_single_tool = false;

  auto dispatch_chunk = [&](MuseParsedChunk& chunk, bool from_live_generation) -> bool {
    std::string emit_text;
    bool matched_stop = false;
    if (!chunk.content_delta.empty()) {
      matched_stop = stop_filter.push(chunk.content_delta, emit_text);
      if (!emit_text.empty()) acc_content += emit_text;
    }

    // P1 #4: Cap and assign unique sequential IDs using `acc_tool_calls.size() + accepted.size()` so
    // multi-tool chunks NEVER get duplicate IDs or exceed the single-tool cap across any protocol!
    const std::string id_prefix = "toolu_axd_" + std::to_string(req_num) + "_";
    std::vector<ToolCall> accepted_tcs = accept_chunk_tool_calls(
        chunk.tool_calls, acc_tool_calls.size(), fmt_opts.parallel_tool_calls, id_prefix,
        [&](const std::string& name) {
          return is_tool_call_permitted(name, fmt_opts.tools, tools_active, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
        });

    // Flush any pending partial stop-sequence suffix of Text A BEFORE emitting an inline tool call so
    // bytes belonging to Message 0 never drift across the tool call boundary into Message 2!
    if (!accepted_tcs.empty() && !matched_stop) {
      const std::string pre_tc_held = stop_filter.flush();
      if (!pre_tc_held.empty()) {
        acc_content += pre_tc_held;
        emit_text += pre_tc_held;
      }
    }

    if (!chunk.reasoning_delta.empty()) {
      acc_reasoning += chunk.reasoning_delta;
      record_resp_reasoning(chunk.reasoning_delta);
    }
    if (!emit_text.empty() && !buffer_non_muse_forced_tool) {
      record_resp_text(emit_text);
    }
    for (const auto& tc : accepted_tcs) {
      record_resp_tool(tc);
      acc_tool_calls.push_back(tc);
    }

    const std::string_view text_to_stream = buffer_non_muse_forced_tool ? std::string_view() : std::string_view(emit_text);
    if (stream && (!chunk.reasoning_delta.empty() || !text_to_stream.empty() || !accepted_tcs.empty())) {
      std::lock_guard<std::mutex> slk(stream_mu);
      if (!emit_delta_locked(chunk.reasoning_delta, text_to_stream, accepted_tcs)) return false;
    }
    if (matched_stop) return false;
    // P1 #3: Record `stopped_on_single_tool` ONLY during live generation callbacks (NEVER during post-gen fallback parsing!).
    if (from_live_generation && !fmt_opts.parallel_tool_calls && !acc_tool_calls.empty()) {
      stopped_on_single_tool = true;
      return false;
    }
    return true;
  };

  spec::BatchRequest breq{};
  breq.prompt_tokens = prompt_ids;
  breq.max_new_tokens = max_tokens;
  breq.eos_id = tok.eos_id();
  breq.cfg.temperature = cin.temperature;
  breq.cfg.top_p = cin.top_p;
  breq.cfg.top_k = cin.top_k;
  breq.cfg.min_p = cin.min_p;
  breq.cfg.repetition_penalty = cin.repetition_penalty;
  breq.cfg.presence_penalty = cin.presence_penalty;
  breq.cfg.frequency_penalty = cin.frequency_penalty;
  if (cin.has_seed) {
    breq.cfg.seed = cin.seed;
  } else if (breq.cfg.temperature > 0.0f) {
    breq.cfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    breq.cfg.seed = 42;
  }
  breq.cfg.window_size = (rt.rt.default_spec_window > 0) ? rt.rt.default_spec_window : cfg_.default_spec_window;
  breq.cfg.relax_r = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r : 0.0f;
  breq.cfg.relax_r_prose = (breq.cfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r_prose : 0.0f;
  breq.cfg.adaptive_relax = true;
  breq.cfg.extra_eos_ids = rt.extra_eos_ids;
  breq.cfg.grammar = grammar.get();
  breq.cfg.tokenizer = &tok;
  breq.cfg.mm_spans = std::move(mm_spans);
  breq.allow_prefix_cache = breq.cfg.mm_spans.empty();
  breq.is_cancelled = [this, csock, &client_disconnected]() -> bool {
    if (client_disconnected.load() || stop_requested_.load()) return true;
    if (is_socket_disconnected(csock)) {
      client_disconnected.store(true);
      return true;
    }
    return false;
  };
  breq.on_token = [&](int32_t tok_id, const spec::TokenLogprobInfo*) -> bool {
    if (muse_parser) {
      MuseParsedChunk chunk;
      muse_parser->push_token(tok_id, chunk);
      return dispatch_chunk(chunk, /*from_live_generation=*/true);
    }
    if (gemma4_parser) {
      MuseParsedChunk chunk;
      gemma4_parser->push_token(tok_id, chunk);
      return dispatch_chunk(chunk, /*from_live_generation=*/true);
    }
    if (in_thinking) {
      if (tok_id == rt.thought_end_tok_id) {
        const std::string tail = reasoning_dec.flush();
        in_thinking = false;
        if (!tail.empty()) {
          MuseParsedChunk chunk;
          chunk.reasoning_delta = tail;
          return dispatch_chunk(chunk, /*from_live_generation=*/true);
        }
        return true;
      }
      const std::string piece = reasoning_dec.push(tok_id, /*skip_special=*/true);
      if (!piece.empty()) {
        MuseParsedChunk chunk;
        chunk.reasoning_delta = piece;
        return dispatch_chunk(chunk, /*from_live_generation=*/true);
      }
      return true;
    }
    if (use_think_parser) {
      MuseParsedChunk chunk;
      think_parser.push_token(tok_id, rt.think_ids, content_dec, chunk.reasoning_delta, chunk.content_delta);
      if (!chunk.reasoning_delta.empty() || !chunk.content_delta.empty()) {
        return dispatch_chunk(chunk, /*from_live_generation=*/true);
      }
      return true;
    }
    const std::string piece = content_dec.push(tok_id, /*skip_special=*/true);
    if (piece.empty()) return true;
    MuseParsedChunk chunk;
    chunk.content_delta = piece;
    return dispatch_chunk(chunk, /*from_live_generation=*/true);
  };

  if (stream) {
    std::lock_guard<std::mutex> slk(stream_mu);
    if (!ensure_stream_started_locked()) return false;
  }

  auto handle = rt.scheduler->submit(std::move(breq));
  const auto job_res = handle->wait();
  if (!job_res.error.empty()) {
    if (!stream || !stream_headers_sent) {
      return send_err(500, "Internal Server Error", "Inference failed: " + job_res.error);
    }
    (void)finish_sse_chunked(csock, chunked_ka);
    return false;
  }
  if (client_disconnected.load() || job_res.cancelled) return false;

  // Flush parser & stop filter tails (post-generation: `from_live_generation = false`)
  if (muse_parser) {
    MuseParsedChunk tail;
    muse_parser->finish(tail);
    (void)dispatch_chunk(tail, /*from_live_generation=*/false);
  } else if (gemma4_parser) {
    MuseParsedChunk tail;
    gemma4_parser->finish(tail);
    (void)dispatch_chunk(tail, /*from_live_generation=*/false);
  } else if (in_thinking) {
    const std::string rtail = reasoning_dec.flush();
    if (!rtail.empty()) {
      MuseParsedChunk ch;
      ch.reasoning_delta = rtail;
      (void)dispatch_chunk(ch, /*from_live_generation=*/false);
    }
  } else if (use_think_parser) {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty() && !stop_filter.hit_stop()) {
      MuseParsedChunk ch;
      think_parser.push(ctail, ch.reasoning_delta, ch.content_delta);
      (void)dispatch_chunk(ch, /*from_live_generation=*/false);
    }
    MuseParsedChunk fin;
    think_parser.finish(fin.reasoning_delta, fin.content_delta);
    (void)dispatch_chunk(fin, /*from_live_generation=*/false);
  } else {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty() && !stop_filter.hit_stop()) {
      MuseParsedChunk ch;
      ch.content_delta = ctail;
      (void)dispatch_chunk(ch, /*from_live_generation=*/false);
    }
  }
  const std::string held = stop_filter.flush();
  if (!held.empty()) {
    acc_content += held;
    if (!buffer_non_muse_forced_tool) record_resp_text(held);
    if (stream && !buffer_non_muse_forced_tool && !client_disconnected.load()) {
      std::lock_guard<std::mutex> slk(stream_mu);
      (void)emit_delta_locked("", held, {});
    }
  }

  if (!is_muse && !is_gemma4 && tools_active && acc_tool_calls.empty()) {
    auto generic_tcs = parse_generic_tool_calls(acc_content, fmt_opts.tools, fmt_opts.tool_choice, fmt_opts.forced_tool_name);
    if (!generic_tcs.empty()) {
      if (buffer_non_muse_forced_tool || fmt_opts.tool_choice != ToolChoiceMode::Auto) {
        acc_content.clear();
        ordered_resp_items.erase(
            std::remove_if(ordered_resp_items.begin(), ordered_resp_items.end(),
                           [](const ResponseOutputItem& it) { return it.kind == ResponseOutputItem::Kind::Message; }),
            ordered_resp_items.end());
      }
      MuseParsedChunk tc_ch;
      tc_ch.tool_calls = std::move(generic_tcs);
      (void)dispatch_chunk(tc_ch, /*from_live_generation=*/false);
    }
  }

  const auto& res = job_res.spec;
  const int comp_toks = std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
  CanonicalChatOutcome outcome;
  outcome.id = req_id;
  outcome.model = active_model_id;
  outcome.created_unix = created_ts;
  outcome.content = std::move(acc_content);
  outcome.reasoning = std::move(acc_reasoning);
  outcome.tool_calls = std::move(acc_tool_calls);
  outcome.parallel_tool_calls = fmt_opts.parallel_tool_calls;
  if (resp_sse && !resp_sse->items().empty()) {
    outcome.response_items = resp_sse->items();
  } else if (!ordered_resp_items.empty()) {
    outcome.response_items = std::move(ordered_resp_items);
  }
  const FinishReasonDerivation frd = derive_canonical_finish_reason(
      !outcome.tool_calls.empty(), stop_filter.hit_stop(), res.hit_stop_token, stopped_on_single_tool);
  outcome.stop_reason = frd.stop_reason;
  outcome.hit_max_tokens = frd.hit_max_tokens;
  if (stop_filter.hit_stop()) {
    outcome.matched_stop_seq = stop_filter.matched_stop();
  }
  outcome.prompt_tokens = prompt_len;
  outcome.cached_prompt_tokens = res.reused_prefix_tokens;
  outcome.completion_tokens = comp_toks;
  outcome.prefill_ms = res.prefill_ms;
  outcome.gen_ms = res.gen_ms;
  if (out_outcome) *out_outcome = outcome;

  // Persist Responses API state BEFORE emitting the final SSE `response.completed` frame or HTTP 200 body
  // so immediate client follow-ups (`GET /v1/responses/{id}` or `previous_response_id`) never race and 404!
  std::string prebuilt_responses_json;
  if (wire == CanonicalWire::Responses) {
    prebuilt_responses_json = format_openai_response_object(outcome);
    if (cin.store_response && !outcome.id.empty() && response_store_) {
      StoredResponseRecord rec;
      rec.response_id = outcome.id;
      rec.model = outcome.model;
      rec.conversation = cin.messages;
      ChatMessage am;
      am.role = "assistant";
      am.content = outcome.content;
      am.reasoning_content = outcome.reasoning;
      am.tool_calls = outcome.tool_calls;
      rec.conversation.push_back(std::move(am));
      rec.response_json = prebuilt_responses_json;
      response_store_->put(std::move(rec));
    }
  }

  if (stream) {
    if (client_disconnected.load()) return false;
    std::lock_guard<std::mutex> slk(stream_mu);
    std::string final_frame;
    if (wire == CanonicalWire::Anthropic) {
      final_frame = anth_sse->emit_finish(outcome.stop_reason, comp_toks, outcome.matched_stop_seq);
    } else if (wire == CanonicalWire::Responses) {
      final_frame = resp_sse->emit_completed(outcome);
    } else if (wire == CanonicalWire::OllamaChat) {
      final_frame = format_ollama_chat_chunk_ndjson(active_model_id, "", "", {}, true, &outcome);
    } else {
      final_frame = format_ollama_generate_chunk_ndjson(active_model_id, "", "", true, &outcome);
    }
    if (!send_sse_chunk(csock, final_frame, chunked_ka) || !finish_sse_chunked(csock, chunked_ka)) {
      return false;
    }
    return chunked_ka;
  }

  std::string body_out;
  if (wire == CanonicalWire::Anthropic) {
    body_out = format_anthropic_message_response(outcome);
  } else if (wire == CanonicalWire::Responses) {
    body_out = std::move(prebuilt_responses_json);
  } else if (wire == CanonicalWire::OllamaChat) {
    body_out = format_ollama_chat_chunk_ndjson(active_model_id, outcome.content, outcome.reasoning,
                                               outcome.tool_calls, true, &outcome);
  } else {
    body_out = format_ollama_generate_chunk_ndjson(active_model_id, outcome.content, outcome.reasoning, true, &outcome);
  }
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            body_out, false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_anthropic_messages(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_anthropic_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                                keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_anthropic_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt, /*anthropic_error_format=*/true)) {
    return false;
  }
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::Anthropic, keep_alive, nullptr);
}

bool OpenAIServer::handle_anthropic_count_tokens(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_anthropic_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                                keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_anthropic_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt, /*anthropic_error_format=*/true)) {
    return false;
  }
  PreparedCanonicalPrompt prep;
  std::string prep_err;
  if (!prepare_canonical_prompt(*rt, cin, prep, prep_err)) {
    return send_anthropic_error(csock, 400, "Bad Request", prep_err, keep_alive, cfg_.cors_origin);
  }
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("input_tokens").value(static_cast<int64_t>(prep.prompt_ids.size()));
  jw.end_object();
  return send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                            jw.str(), false, keep_alive, cfg_.cors_origin);
}

bool OpenAIServer::handle_openai_responses_post(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  int err_code = 400;
  std::string err;
  if (!parse_openai_responses_request(body, *response_store_, resolve_default_max_tokens(), cin, err_code, err)) {
    return send_json_error(csock, err_code, err_code == 404 ? "Not Found" : "Bad Request", err,
                           keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt)) return false;
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::Responses, keep_alive, nullptr);
}

bool OpenAIServer::handle_ollama_chat(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_ollama_chat_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_json_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt,
                                /*anthropic_error_format=*/false, /*allow_ollama_tag_strip=*/true)) {
    return false;
  }
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::OllamaChat, keep_alive, nullptr);
}

bool OpenAIServer::handle_ollama_generate(uintptr_t sock_handle, const std::string& body_str, bool keep_alive) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  JsonValue body;
  try {
    body = JsonValue::parse(body_str);
  } catch (const std::exception& e) {
    return send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(),
                           keep_alive, cfg_.cors_origin);
  }
  CanonicalChatInput cin;
  std::string err;
  if (!parse_ollama_generate_request(body, resolve_default_max_tokens(), cin, err)) {
    return send_json_error(csock, 400, "Bad Request", err, keep_alive, cfg_.cors_origin);
  }
  std::shared_lock<std::shared_mutex> rlk;
  ActiveRuntime* rt = nullptr;
  if (!ensure_model_for_request(sock_handle, cin.requested_model, keep_alive, rlk, rt,
                                /*anthropic_error_format=*/false, /*allow_ollama_tag_strip=*/true)) {
    return false;
  }
  return run_canonical_chat(*rt, sock_handle, cin, CanonicalWire::OllamaGenerate, keep_alive, nullptr);
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
