#include "cli/bundle_hub.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>

#include "core/error.h"
#include "core/sha256.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "server/openai_server.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace axd::cli {

namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string trim_ws(std::string_view s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

std::string getenv_str(const char* name) {
  if (const char* v = std::getenv(name); v && *v) return std::string(v);
  return {};
}

bool is_safe_hf_component(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  if (s == "." || s == ".." || s.front() == '-' || s.front() == '.') return false;
  if (s.find("..") != std::string_view::npos) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    if (!ok) return false;
  }
  return true;
}

bool is_safe_hf_revision(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  if (s == "." || s == ".." || s.front() == '-' || s.front() == '.' || s.front() == '/' || s.back() == '/') {
    return false;
  }
  if (s.find("..") != std::string_view::npos || s.find("//") != std::string_view::npos) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '/';
    if (!ok) return false;
  }
  return true;
}

std::string url_encode_hf_revision(std::string_view rev) {
  std::string out;
  out.reserve(rev.size() + 8);
  for (char c : rev) {
    if (c == '/') out += "%2F";
    else out.push_back(c);
  }
  return out;
}

bool is_safe_remote_filename(std::string_view s) {
  if (s.empty() || s.size() > 260) return false;
  if (s.front() == '/' || s.front() == '\\' || s.front() == '-') return false;
  if (s.find("..") != std::string_view::npos) return false;
  if (s.find('\\') != std::string_view::npos) return false;
  if (s.find(':') != std::string_view::npos) return false;
  for (unsigned char c : s) {
    if (c < 0x20 || c == 0x7f) return false;
  }
  return true;
}

std::string infer_quant_hint_from_name(std::string_view fname_lower) {
  if (fname_lower.ends_with(".fitq")) return "FITQ";
  static constexpr std::array<std::pair<const char*, const char*>, 25> kHints = {{
      {"fitq_t5", "FITQ_T5"},
      {"fitq-t5", "FITQ_T5"},
      {"fitq_t4", "FITQ_T4"},
      {"fitq-t4", "FITQ_T4"},
      {"fitq_t3", "FITQ_T3"},
      {"fitq-t3", "FITQ_T3"},
      {"fitq", "FITQ"},
      {"win16g-dflash", "Win16G-DFlash"},
      {"win12g-dflash", "Win12G-DFlash"},
      {"win32g", "Win32G-VTQ"},
      {"win16g", "Win16G-VTQ"},
      {"win12g", "Win12G-VTQ"},
      {"nvfp4", "NVFP4"},
      {"mxfp4", "MXFP4"},
      {"mxfp8", "MXFP8"},
      {"vtq_t4", "VTQ_T4"},
      {"vtq-t4", "VTQ_T4"},
      {"vtq_t3", "VTQ_T3"},
      {"vtq-t3", "VTQ_T3"},
      {"vtq", "VTQ"},
      {"q8_0", "Q8_0"},
      {"q6_k", "Q6_K"},
      {"q5_k_m", "Q5_K_M"},
      {"q4_k_m", "Q4_K_M"},
      {"iq4_xs", "IQ4_XS"},
  }};
  for (const auto& [needle, label] : kHints) {
    if (fname_lower.find(needle) != std::string_view::npos) return label;
  }
  if (fname_lower.find("bf16") != std::string_view::npos) return "BF16";
  if (fname_lower.find("f16") != std::string_view::npos) return "F16";
  if (fname_lower.find("f32") != std::string_view::npos) return "F32";
  return "GGUF";
}

// Peeks the lightweight FITQ 1.0 16-byte prefix (`"FITQ"` + u32 ver=1 + u64 hlen) + JSON header
// to extract `model_type`, `hidden_size`, and `num_hidden_layers` without requiring full tensor payload scan.
bool peek_fitq_metadata(const fs::path& path, std::string* out_arch, int* out_n_embd, int* out_n_layer) {
  try {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint8_t hdr16[16]{};
    in.read(reinterpret_cast<char*>(hdr16), 16);
    if (in.gcount() != 16) return false;
    if (std::memcmp(hdr16, "FITQ", 4) != 0) return false;
    uint32_t ver = 0;
    uint64_t hlen = 0;
    std::memcpy(&ver, hdr16 + 4, 4);
    std::memcpy(&hlen, hdr16 + 8, 8);
    if (ver != 1u || hlen < 2 || hlen > (64ull << 20)) return false;
    std::string htext(static_cast<size_t>(hlen), '\0');
    in.read(htext.data(), static_cast<std::streamsize>(hlen));
    if (static_cast<uint64_t>(in.gcount()) != hlen) return false;
    const auto jv = axd::server::JsonValue::parse(htext);
    if (!jv.is_object()) return false;
    auto inspect_cfg = [&](const axd::server::JsonValue& obj) {
      if (out_arch && out_arch->empty()) {
        if (const auto* mt = obj.find("model_type"); mt && mt->is_string() && !mt->str.empty()) {
          *out_arch = mt->str;
        }
      }
      if (out_n_embd && *out_n_embd <= 0) {
        if (const auto* hs = obj.find("hidden_size"); hs && hs->is_number()) {
          *out_n_embd = static_cast<int>(hs->as_int64(0));
        }
      }
      if (out_n_layer && *out_n_layer <= 0) {
        if (const auto* nl = obj.find("num_hidden_layers"); nl && nl->is_number()) {
          *out_n_layer = static_cast<int>(nl->as_int64(0));
        }
      }
    };
    if (const auto* meta = jv.find("meta"); meta && meta->is_object()) {
      if (const auto* mdl = meta->find("model"); mdl && mdl->is_object()) {
        inspect_cfg(*mdl);
        if (const auto* cfg = mdl->find("config"); cfg && cfg->is_object()) {
          inspect_cfg(*cfg);
          if (const auto* tc = cfg->find("text_config"); tc && tc->is_object()) {
            inspect_cfg(*tc);
          }
        }
      }
    }
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool is_fitq_companion_filename(std::string_view fname_lower) {
  return fname_lower == "tokenizer.json" || fname_lower == "tokenizer_config.json" ||
         fname_lower == "config.json" || fname_lower == "generation_config.json" ||
         fname_lower == "special_tokens_map.json" || fname_lower == "chat_template.jinja";
}

// Detects split GGUF naming `stem-00001-of-00003.gguf`; returns `{true, stem, shard_idx(1-based), total}`.
struct SplitNameInfo {
  bool is_split = false;
  std::string base_stem;
  int shard_no = 1;
  int shard_total = 1;
};

SplitNameInfo parse_split_gguf_name(const std::string& filename) {
  static const std::regex kSplitRe(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
  std::smatch m;
  if (std::regex_match(filename, m, kSplitRe)) {
    SplitNameInfo info;
    info.is_split = true;
    info.base_stem = m[1].str();
    info.shard_no = std::atoi(m[2].str().c_str());
    info.shard_total = std::max(1, std::atoi(m[3].str().c_str()));
    return info;
  }
  return {};
}

// Argv-safe curl execution (no shell invocation; optional stdin config `-K -` keeps HF_TOKEN out of argv/ps!).
int run_curl_process(const std::vector<std::string>& args,
                     std::string_view stdin_config,
                     std::string* stdout_capture,
                     bool inherit_stderr,
                     size_t max_capture_bytes = 0) {
#if defined(_WIN32)
  auto quote_win_arg = [](const std::string& a) -> std::string {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    size_t bs = 0;
    for (char c : a) {
      if (c == '\\') {
        ++bs;
      } else if (c == '"') {
        out.append(bs * 2 + 1, '\\');
        out.push_back('"');
        bs = 0;
      } else {
        out.append(bs, '\\');
        out.push_back(c);
        bs = 0;
      }
    }
    out.append(bs * 2, '\\');
    out.push_back('"');
    return out;
  };
  std::string cmd = "curl.exe";
  for (const auto& a : args) {
    cmd += ' ';
    cmd += quote_win_arg(a);
  }
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, nullptr, 0);
  if (wlen <= 0) return -1;
  std::wstring wcmd(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, wcmd.data(), wlen);

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE in_rd = nullptr, in_wr = nullptr;
  HANDLE out_rd = nullptr, out_wr = nullptr;
  HANDLE err_nul = INVALID_HANDLE_VALUE;
  if (!stdin_config.empty()) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) return -1;
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (stdout_capture) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      if (in_rd) CloseHandle(in_rd);
      if (in_wr) CloseHandle(in_wr);
      return -1;
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }
  if (!inherit_stderr) {
    err_nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = in_rd ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = out_wr ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = inherit_stderr
                     ? GetStdHandle(STD_ERROR_HANDLE)
                     : ((err_nul != INVALID_HANDLE_VALUE) ? err_nul : GetStdHandle(STD_ERROR_HANDLE));

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd);
  if (out_wr) CloseHandle(out_wr);
  if (err_nul != INVALID_HANDLE_VALUE) CloseHandle(err_nul);
  if (!ok) {
    if (in_wr) CloseHandle(in_wr);
    if (out_rd) CloseHandle(out_rd);
    return -1;
  }
  if (in_wr) {
    DWORD written = 0;
    size_t off = 0;
    while (off < stdin_config.size()) {
      const DWORD chunk = static_cast<DWORD>(std::min<size_t>(stdin_config.size() - off, 65536));
      if (!WriteFile(in_wr, stdin_config.data() + off, chunk, &written, nullptr) || written == 0) break;
      off += written;
    }
    CloseHandle(in_wr);
  }
  if (out_rd) {
    char buf[8192];
    DWORD nread = 0;
    while (ReadFile(out_rd, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
      if (max_capture_bytes > 0) {
        if (stdout_capture->size() >= max_capture_bytes) break;
        const size_t take = std::min<size_t>(static_cast<size_t>(nread), max_capture_bytes - stdout_capture->size());
        stdout_capture->append(buf, take);
        if (stdout_capture->size() >= max_capture_bytes) break;
      } else {
        stdout_capture->append(buf, nread);
      }
    }
    CloseHandle(out_rd);
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (!stdin_config.empty() && ::pipe(in_pipe) != 0) return -1;
  if (stdout_capture && ::pipe(out_pipe) != 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    return -1;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
    return -1;
  }
  if (pid == 0) {
    if (in_pipe[0] >= 0) {
      ::dup2(in_pipe[0], STDIN_FILENO);
      ::close(in_pipe[0]);
      ::close(in_pipe[1]);
    }
    if (out_pipe[1] >= 0) {
      ::dup2(out_pipe[1], STDOUT_FILENO);
      ::close(out_pipe[0]);
      ::close(out_pipe[1]);
    }
    if (!inherit_stderr) {
      int devnull = ::open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDERR_FILENO);
        ::close(devnull);
      }
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    std::string prog = "curl";
    argv.push_back(prog.data());
    std::vector<std::string> copy_args = args;
    for (auto& a : copy_args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execvp("curl", argv.data());
    ::_exit(127);
  }
  if (in_pipe[0] >= 0) ::close(in_pipe[0]);
  if (out_pipe[1] >= 0) ::close(out_pipe[1]);
  if (in_pipe[1] >= 0) {
    size_t off = 0;
    while (off < stdin_config.size()) {
      const ssize_t w = ::write(in_pipe[1], stdin_config.data() + off, stdin_config.size() - off);
      if (w <= 0) break;
      off += static_cast<size_t>(w);
    }
    ::close(in_pipe[1]);
  }
  if (out_pipe[0] >= 0) {
    char buf[8192];
    while (true) {
      const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
      if (n <= 0) break;
      if (max_capture_bytes > 0) {
        if (stdout_capture->size() >= max_capture_bytes) break;
        const size_t take = std::min<size_t>(static_cast<size_t>(n), max_capture_bytes - stdout_capture->size());
        stdout_capture->append(buf, take);
        if (stdout_capture->size() >= max_capture_bytes) break;
      } else {
        stdout_capture->append(buf, static_cast<size_t>(n));
      }
    }
    ::close(out_pipe[0]);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 1;
#endif
}

std::string build_curl_auth_stdin(std::string_view token) {
  if (token.empty()) return {};
  // Strip any CR/LF/quotes to keep `-K -` syntax airtight.
  std::string clean;
  clean.reserve(token.size());
  for (char c : token) {
    if (c != '\r' && c != '\n' && c != '"') clean.push_back(c);
  }
  if (clean.empty()) return {};
  return "header = \"Authorization: Bearer " + clean + "\"\n";
}

fs::path strip_trailing_separators(const fs::path& p) {
  // Strip ONLY trailing empty filename components from trailing `/` or `\` while preserving
  // filesystem roots (`/` or `C:\`) — NEVER collapses `..` lexically before OS symlink resolution!
  fs::path out = p;
  while (!out.has_filename() && out.has_parent_path() && out.parent_path() != out) {
    out = out.parent_path();
  }
  return out;
}

fs::path resolve_existing_dir_canonical(const fs::path& raw, bool fail_on_error, std::string_view op_label) {
  std::error_code ec;
  if (!fs::is_directory(raw, ec)) return {};
  const fs::path canon = fs::canonical(raw, ec);
  if (ec || canon.empty()) {
    if (fail_on_error) {
      vx::fail("{}: cannot resolve canonical directory '{}': {}",
               op_label, vx::platform::path_to_utf8(raw), ec.message());
    }
    return strip_trailing_separators(raw);
  }
  return strip_trailing_separators(canon);
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

bool is_symlink_or_reparse(const fs::path& p) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  if (!ec && st.type() == fs::file_type::symlink) {
    return true;
  }
#if defined(_WIN32)
  const DWORD attr = GetFileAttributesW(p.c_str());
  if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    return true;
  }
#endif
  return false;
}

std::string norm_path_component(const fs::path& comp) {
  std::string s = vx::platform::path_to_utf8(comp);
#if defined(_WIN32)
  return to_lower_ascii(s);
#else
  return s;
#endif
}

bool is_canonical_path_inside_root(const fs::path& raw_canon_path,
                                   const fs::path& raw_canon_root,
                                   bool allow_equal) {
  const fs::path cp = strip_trailing_separators(raw_canon_path);
  const fs::path cr = strip_trailing_separators(raw_canon_root);
  if (cp.empty() || cr.empty()) return false;
  auto it_p = cp.begin();
  auto it_r = cr.begin();
  for (; it_r != cr.end(); ++it_r, ++it_p) {
    if (it_p == cp.end()) return false;
    if (norm_path_component(*it_p) != norm_path_component(*it_r)) return false;
  }
  if (it_p == cp.end()) return allow_equal;
  return true;
}

bool is_safe_inside_canonical_root(const fs::path& raw_target,
                                   const fs::path& raw_canon_root,
                                   bool check_self_symlink,
                                   bool allow_equal_to_root) {
  const fs::path target = strip_trailing_separators(raw_target);
  const fs::path canon_root = strip_trailing_separators(raw_canon_root);
  if (target.empty() || canon_root.empty()) return false;

  // Walk every ancestor component from `target` (or `target.parent_path()`) up to `canon_root`,
  // rejecting ANY symlink or Windows directory junction along the path!
  fs::path walk = check_self_symlink ? target : target.parent_path();
  walk = strip_trailing_separators(walk);
  if (walk.empty()) return false;

  bool reached_root = false;
  fs::path cur = walk;
  for (int depth = 0; depth < 256; ++depth) {
    if (norm_path_component(cur) == norm_path_component(canon_root) && cur == canon_root) {
      reached_root = true;
      break;
    }
    if (is_symlink_or_reparse(cur)) return false;
    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
    cur = strip_trailing_separators(cur.parent_path());
  }
  if (!reached_root) {
    // Also allow case-equivalent canonical root match when every intermediate component was non-symlink.
    std::error_code eec;
    cur = walk;
    for (int depth = 0; depth < 256; ++depth) {
      if (!is_symlink_or_reparse(cur) && fs::equivalent(cur, canon_root, eec) && !eec) {
        reached_root = true;
        break;
      }
      if (is_symlink_or_reparse(cur)) return false;
      if (!cur.has_parent_path() || cur.parent_path() == cur) break;
      cur = strip_trailing_separators(cur.parent_path());
    }
  }
  if (!reached_root) return false;

  // Canonicalize the parent directory (or target itself when checking a directory) and verify
  // strict path-component containment inside `canon_root` (NEVER naive string prefix matching!).
  std::error_code ec;
  fs::path dir_to_check = target.parent_path();
  if (check_self_symlink) {
    const fs::file_status st = fs::symlink_status(target, ec);
    if (!ec && st.type() == fs::file_type::directory) {
      dir_to_check = target;
    }
  }
  const fs::path canon_dir = fs::canonical(dir_to_check, ec);
  if (ec || canon_dir.empty()) return false;
  return is_canonical_path_inside_root(canon_dir, canon_root, allow_equal_to_root);
}

bool dir_tree_contains_symlink_or_reparse(const fs::path& dir, int max_depth = 16) {
  if (max_depth < 0 || is_symlink_or_reparse(dir)) return true;
  std::error_code ec;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (ec) return true;
    const fs::path p = ent.path();
    if (is_symlink_or_reparse(p)) return true;
    std::error_code st_ec;
    const fs::file_status st = fs::symlink_status(p, st_ec);
    if (st_ec) return true;
    if (st.type() == fs::file_type::directory) {
      if (dir_tree_contains_symlink_or_reparse(p, max_depth - 1)) return true;
    }
  }
  return false;
}

bool is_direct_child_of_canonical_root(const fs::path& child, const fs::path& canon_root) {
  const fs::path c = strip_trailing_separators(child);
  const fs::path r = strip_trailing_separators(canon_root);
  if (c.empty() || r.empty()) return false;
  if (is_symlink_or_reparse(c)) return false;
  std::error_code ec;
  if (fs::equivalent(c, r, ec) && !ec) return false;
  if (!c.has_parent_path()) return false;
  ec.clear();
  if (fs::equivalent(c.parent_path(), r, ec) && !ec) {
    const fs::path canon_c = fs::canonical(c, ec);
    return !ec && is_canonical_path_inside_root(canon_c, r, /*allow_equal=*/false);
  }
  return false;
}

std::string fitq_display_id(const fs::path& p) {
  std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(p.filename()));
  if (fn_low.ends_with(".axd_dl")) fn_low.resize(fn_low.size() - 7);
  if (fn_low == "model.fitq" && p.has_parent_path()) {
    const std::string parent_name = dir_label_for_model_id(p.parent_path());
    if (!parent_name.empty()) return parent_name;
  }
  return vx::platform::path_to_utf8(p.stem());
}

struct ScannedModelEntry {
  fs::path path;  // Primary shard path (shard 1 for split GGUF) or `.fitq` path
  std::vector<fs::path> shard_paths;  // Exact verified shard paths `1..num_shards` (or `{path}`)
  std::string base_name;
  GgufRole role = GgufRole::Unknown;
  std::string arch;
  std::string quant_hint;
  std::string norm_family;      // Canonical family token (e.g. "gemma4", "muse_glimmer", "qwen", "llama")
  int n_embd = 0;               // LLM or DFlash hidden size
  int n_layer = 0;              // LLM block count
  int max_target_layer = -1;    // DFlash max(dflash.target_layer_ids)
  int text_hidden_size = 0;     // Vision mmproj projected text hidden size
  uint64_t total_bytes = 0;
  int num_shards = 1;
  bool is_split = false;
  bool is_fitq = false;
};

std::string normalize_family_token(std::string_view arch, std::string_view name_or_stem) {
  auto check = [](const std::string& s) -> std::string {
    if (s.find("muse_glimmer") != std::string::npos || s.find("muse-glimmer") != std::string::npos ||
        s.find("muse_") != std::string::npos || s.find("muse-") != std::string::npos || s == "muse") {
      return "muse_glimmer";
    }
    if (s.find("gemma4") != std::string::npos || s.find("gemma-4") != std::string::npos ||
        s.find("gemma_4") != std::string::npos) {
      return "gemma4";
    }
    if (s.find("gemma3") != std::string::npos || s.find("gemma-3") != std::string::npos) return "gemma3";
    if (s.find("gemma2") != std::string::npos || s.find("gemma-2") != std::string::npos) return "gemma2";
    if (s.find("qwen3") != std::string::npos || s.find("qwen-3") != std::string::npos) return "qwen3";
    if (s.find("qwen2") != std::string::npos || s.find("qwen-2") != std::string::npos) return "qwen2";
    if (s.find("qwen") != std::string::npos) return "qwen";
    if (s.find("llama") != std::string::npos) return "llama";
    if (s.find("mistral") != std::string::npos || s.find("ministral") != std::string::npos ||
        s.find("devstral") != std::string::npos || s.find("codestral") != std::string::npos) {
      return "mistral";
    }
    if (s.find("phi") != std::string::npos) return "phi";
    if (s.find("exaone") != std::string::npos) return "exaone";
    return {};
  };
  const std::string al = to_lower_ascii(arch);
  if (auto f = check(al); !f.empty()) return f;
  const std::string nl = to_lower_ascii(name_or_stem);
  return check(nl);
}

void populate_model_compat_metadata(ScannedModelEntry& e) {
  if (e.is_fitq) {
    (void)peek_fitq_metadata(e.path, &e.arch, &e.n_embd, &e.n_layer);
    e.norm_family = normalize_family_token(e.arch, e.base_name);
    return;
  }
  std::string gen_name;
  try {
    const auto sh = vx::gguf::read_shard(e.path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    auto kv_int = [&](std::string_view k) -> int {
      const auto* v = find_kv(k);
      return (v && v->is_int()) ? static_cast<int>(v->as_int()) : 0;
    };
    if (const auto* nv = find_kv("general.name"); nv && nv->type == vx::gguf::ValueType::STRING) {
      gen_name = nv->s;
    }
    if (e.role == GgufRole::MainModel && !e.arch.empty()) {
      e.n_embd = kv_int(e.arch + ".embedding_length");
      e.n_layer = kv_int(e.arch + ".block_count");
    } else if (e.role == GgufRole::DFlashDrafter) {
      e.n_embd = kv_int("dflash.embedding_length");
      if (const auto* tids = find_kv("dflash.target_layer_ids"); tids && !tids->ints.empty()) {
        int mx = -1;
        for (int64_t tid : tids->ints) mx = std::max(mx, static_cast<int>(tid));
        e.max_target_layer = mx;
      }
    } else if (e.role == GgufRole::VisionMmproj) {
      const std::string al = to_lower_ascii(e.arch);
      if (!e.arch.empty()) {
        e.text_hidden_size = kv_int(e.arch + ".text_hidden_size");
      }
      if (e.text_hidden_size <= 0) e.text_hidden_size = kv_int("clip.vision.projection_dim");
      if (e.text_hidden_size <= 0) {
        if (al == "gemma4_vision") e.text_hidden_size = 5376;
        else if (al == "muse_glimmer_vision") e.text_hidden_size = 6656;
      }
    }
  } catch (const std::exception&) {
  }
  e.norm_family = normalize_family_token(e.arch, gen_name + " " + e.base_name);
}

std::vector<ScannedModelEntry> scan_model_entries_from_paths(const std::vector<fs::path>& paths) {
  std::vector<ScannedModelEntry> out;
  std::error_code ec;

  struct SplitGroup {
    std::map<int, std::vector<fs::path>> shards_by_index;
    bool has_duplicate_shard = false;
    bool inconsistent = false;
  };
  // Key split groups by `(base_stem, shard_total)` so coexisting V1 (e.g. 2 shards) and V2 (e.g. 3 shards)
  // sharing a stem remain independent valid groups instead of poisoning each other!
  std::map<std::pair<std::string, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_ggufs;
  std::vector<fs::path> fitq_files;

  for (const auto& p : paths) {
    if (!fs::is_regular_file(p, ec)) continue;
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    const std::string low = to_lower_ascii(fn);
    if (low.size() >= 6 && low.ends_with(".fitq")) {
      fitq_files.push_back(p);
      continue;
    }
    if (low.size() < 6 || !low.ends_with(".gguf")) continue;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) {
      auto& g = split_groups[{si.base_stem, si.shard_total}];
      if (si.shard_no < 1 || si.shard_no > si.shard_total) {
        g.inconsistent = true;
      } else {
        auto& vec = g.shards_by_index[si.shard_no];
        vec.push_back(p);
        if (vec.size() > 1) {
          g.has_duplicate_shard = true;
          g.inconsistent = true;
        }
      }
    } else {
      single_ggufs.push_back(p);
    }
  }

  std::sort(fitq_files.begin(), fitq_files.end());
  for (const auto& p : fitq_files) {
    ScannedModelEntry e;
    e.path = p;
    e.shard_paths = {p};
    e.base_name = fitq_display_id(p);
    e.total_bytes = fs::file_size(p, ec);
    e.num_shards = 1;
    e.is_split = false;
    e.is_fitq = true;
    e.role = classify_gguf_role(p, &e.arch, &e.quant_hint);
    populate_model_compat_metadata(e);
    out.push_back(std::move(e));
  }

  std::sort(single_ggufs.begin(), single_ggufs.end());
  for (const auto& p : single_ggufs) {
    ScannedModelEntry e;
    e.path = p;
    e.shard_paths = {p};
    e.base_name = vx::platform::path_to_utf8(p.stem());
    e.total_bytes = fs::file_size(p, ec);
    e.num_shards = 1;
    e.is_split = false;
    e.is_fitq = false;
    e.role = classify_gguf_role(p, &e.arch, &e.quant_hint);
    populate_model_compat_metadata(e);
    out.push_back(std::move(e));
  }

  for (const auto& [key, g] : split_groups) {
    const auto& [stem, shard_total] = key;
    // Reject incomplete, inconsistent, or duplicate-shard split GGUF groups
    // (must have EXACTLY 1 file per index `1..shard_total` on disk!).
    if (g.inconsistent || g.has_duplicate_shard || shard_total < 1) continue;
    if (static_cast<int>(g.shards_by_index.size()) != shard_total ||
        g.shards_by_index.begin()->first != 1 || g.shards_by_index.rbegin()->first != shard_total) {
      continue;
    }
    ScannedModelEntry e;
    e.shard_paths.reserve(static_cast<size_t>(shard_total));
    uint64_t sum_bytes = 0;
    for (int s = 1; s <= shard_total; ++s) {
      const fs::path& sp = g.shards_by_index.at(s).front();
      e.shard_paths.push_back(sp);
      sum_bytes += fs::file_size(sp, ec);
    }
    e.path = e.shard_paths.front();
    e.base_name = stem;
    e.total_bytes = sum_bytes;
    e.num_shards = shard_total;
    e.is_split = true;
    e.is_fitq = false;
    e.role = classify_gguf_role(e.path, &e.arch, &e.quant_hint);
    populate_model_compat_metadata(e);
    out.push_back(std::move(e));
  }
  return out;
}

std::vector<ScannedModelEntry> scan_model_entries_in_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return {};
  std::vector<fs::path> paths;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (ent.is_regular_file(ec)) paths.push_back(ent.path());
  }
  return scan_model_entries_from_paths(paths);
}

bool dir_has_mixed_main_models(const std::vector<ScannedModelEntry>& entries) {
  std::set<std::string> families;
  std::set<int> embds;
  for (const auto& e : entries) {
    if (e.role != GgufRole::MainModel) continue;
    if (!e.norm_family.empty()) families.insert(e.norm_family);
    if (e.n_embd > 0) embds.insert(e.n_embd);
  }
  return families.size() > 1 || embds.size() > 1;
}

bool is_companion_compatible(const ScannedModelEntry& comp,
                             const ScannedModelEntry& main_e,
                             bool mixed_dir,
                             int* out_affinity_score = nullptr) {
  int score = 0;
  if (!comp.norm_family.empty() && !main_e.norm_family.empty()) {
    if (comp.norm_family != main_e.norm_family) return false;
    score += 50;
  }
  if (comp.role == GgufRole::VisionMmproj) {
    // Strictly align with VisionEncoder supported architectures (`gemma4_vision` and `muse_glimmer_vision`).
    // Never auto-attach generic `clip` or other unsupported vision projectors (would fail at load time).
    const std::string comp_arch = to_lower_ascii(comp.arch);
    if (comp_arch != "gemma4_vision" && comp_arch != "muse_glimmer_vision") {
      return false;
    }
    const std::string expected_main = (comp_arch == "gemma4_vision") ? "gemma4" : "muse_glimmer";
    if (!main_e.norm_family.empty() && main_e.norm_family != expected_main) {
      return false;
    }
    score += 50;
    if (comp.text_hidden_size > 0 && main_e.n_embd > 0) {
      if (comp.text_hidden_size != main_e.n_embd) return false;
      score += 100;
    }
  } else if (comp.role == GgufRole::DFlashDrafter) {
    if (comp.n_embd > 0 && main_e.n_embd > 0) {
      if (comp.n_embd != main_e.n_embd) return false;
      score += 100;
    }
    if (comp.max_target_layer >= 0 && main_e.n_layer > 0) {
      if (comp.max_target_layer >= main_e.n_layer) return false;
      score += 20;
    }
  }
  // In a shared directory holding multiple distinct models (e.g. `./out` with both Gemma 4 and Muse),
  // require at least one positive compatibility signal (family or hidden-dim match) instead of guessing!
  if (mixed_dir && score == 0) return false;
  if (out_affinity_score) *out_affinity_score = score;
  return true;
}

const ScannedModelEntry* pick_best_drafter(const std::vector<ScannedModelEntry>& entries,
                                           const ScannedModelEntry& main_e,
                                           uint64_t avail_vram_bytes) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  std::vector<std::pair<const ScannedModelEntry*, int>> cands;
  for (const auto& e : entries) {
    if (e.role != GgufRole::DFlashDrafter || e.path == main_e.path) continue;
    int aff = 0;
    if (is_companion_compatible(e, main_e, mixed_dir, &aff)) {
      cands.emplace_back(&e, aff);
    }
  }
  if (cands.empty()) return nullptr;
  if (cands.size() == 1) return cands[0].first;

  const uint64_t kv_floor = 1536ull << 20;
  auto score_drafter = [&](const std::pair<const ScannedModelEntry*, int>& p) -> int {
    const ScannedModelEntry* e = p.first;
    const std::string low = to_lower_ascii(e->base_name);
    const bool is_fitq = (low.find("fitq") != std::string::npos);
    const bool fits = (avail_vram_bytes == 0) || (main_e.total_bytes + e->total_bytes + kv_floor <= avail_vram_bytes);
    const int fit_score = fits ? (is_fitq ? 100 : 80) : (is_fitq ? 30 : 20);
    return p.second * 4 + fit_score;
  };
  std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
    const int sa = score_drafter(a);
    const int sb = score_drafter(b);
    if (sa != sb) return sa > sb;
    return a.first->total_bytes < b.first->total_bytes;
  });
  return cands[0].first;
}

const ScannedModelEntry* pick_best_vision(const std::vector<ScannedModelEntry>& entries,
                                          const ScannedModelEntry& main_e) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  const ScannedModelEntry* best = nullptr;
  int best_aff = -1;
  for (const auto& e : entries) {
    if (e.role != GgufRole::VisionMmproj || e.path == main_e.path) continue;
    int aff = 0;
    if (!is_companion_compatible(e, main_e, mixed_dir, &aff)) continue;
    if (!best || aff > best_aff) {
      best = &e;
      best_aff = aff;
      continue;
    }
    if (aff == best_aff) {
      const std::string lb = to_lower_ascii(best->base_name);
      const std::string lc = to_lower_ascii(e.base_name);
      if (lc.find("f16") != std::string::npos && lb.find("f16") == std::string::npos) {
        best = &e;
      }
    }
  }
  return best;
}

const ScannedModelEntry* pick_best_main_model(const std::vector<ScannedModelEntry>& entries,
                                              uint64_t avail_vram_bytes,
                                              std::string_view preferred_filter) {
  std::vector<const ScannedModelEntry*> mains;
  for (const auto& e : entries) {
    if (e.role == GgufRole::MainModel) mains.push_back(&e);
  }
  if (mains.empty()) return nullptr;

  if (!preferred_filter.empty()) {
    const SplitNameInfo fsi = parse_split_gguf_name(std::string(preferred_filter));
    std::vector<const ScannedModelEntry*> matched;
    if (fsi.is_split) {
      // Explicit split filename filter (`m-Q4-00001-of-00002.gguf`): match EXACT `(base_stem, shard_total)`
      // so it can NEVER accidentally match a larger unrelated model like `m-Q4_K_M.gguf`!
      const std::string stem_low = to_lower_ascii(fsi.base_stem);
      for (const auto* e : mains) {
        if (e->is_split && to_lower_ascii(e->base_name) == stem_low && e->num_shards == fsi.shard_total) {
          matched.push_back(e);
        }
      }
    } else {
      const std::string fl = to_lower_ascii(preferred_filter);
      // Prefer exact filename / base_name match before substring fallback:
      for (const auto* e : mains) {
        const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
        if (to_lower_ascii(e->base_name) == fl || fn_low == fl) {
          matched.push_back(e);
        }
      }
      if (matched.empty()) {
        for (const auto* e : mains) {
          const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
          if (to_lower_ascii(e->base_name).find(fl) != std::string::npos || fn_low.find(fl) != std::string::npos) {
            matched.push_back(e);
          }
        }
      }
    }
    if (matched.empty()) {
      return nullptr;  // Never silently pick an unrelated MainModel when user gave an explicit :filter!
    }
    mains = std::move(matched);
  }
  if (mains.size() == 1) return mains[0];

  if (avail_vram_bytes > 0) {
    const uint64_t headroom = 2048ull << 20;
    const ScannedModelEntry* best_fit = nullptr;
    const ScannedModelEntry* smallest = mains[0];
    for (const auto* e : mains) {
      if (e->total_bytes < smallest->total_bytes) smallest = e;
      if (e->total_bytes + headroom <= avail_vram_bytes) {
        if (!best_fit || e->total_bytes > best_fit->total_bytes) best_fit = e;
      }
    }
    return best_fit ? best_fit : smallest;
  }

  std::sort(mains.begin(), mains.end(), [](const ScannedModelEntry* a, const ScannedModelEntry* b) {
    return a->total_bytes > b->total_bytes;
  });
  return mains[0];
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t n = a.size(), m = b.size();
  std::vector<size_t> prev(m + 1), cur(m + 1);
  for (size_t j = 0; j <= m; ++j) prev[j] = j;
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[m];
}

}  // namespace

std::filesystem::path default_axd_cache_dir() {
  if (const std::string env = getenv_str("AXD_CACHE_DIR"); !env.empty()) {
    return vx::platform::utf8_path(env);
  }
#if defined(_WIN32)
  if (const std::string la = getenv_str("LOCALAPPDATA"); !la.empty()) {
    return vx::platform::utf8_path(la) / "axd" / "models";
  }
  if (const std::string up = getenv_str("USERPROFILE"); !up.empty()) {
    return vx::platform::utf8_path(up) / ".cache" / "axd" / "models";
  }
  return fs::temp_directory_path() / "axd" / "models";
#else
  if (const std::string xdg = getenv_str("XDG_CACHE_HOME"); !xdg.empty()) {
    return vx::platform::utf8_path(xdg) / "axd" / "models";
  }
  if (const std::string home = getenv_str("HOME"); !home.empty()) {
    return vx::platform::utf8_path(home) / ".cache" / "axd" / "models";
  }
  return fs::temp_directory_path() / "axd" / "models";
#endif
}

HfRepoSpec parse_hf_spec(std::string_view raw, bool allow_bare) {
  HfRepoSpec out{};
  std::string s = trim_ws(raw);
  if (s.empty()) return out;

  bool explicit_hf = false;
  if (s.starts_with("hf://")) {
    s = s.substr(5);
    explicit_hf = true;
  } else if (s.starts_with("hf:")) {
    s = s.substr(3);
    explicit_hf = true;
  } else if (s.starts_with("https://huggingface.co/")) {
    s = s.substr(std::strlen("https://huggingface.co/"));
    explicit_hf = true;
  } else if (s.starts_with("http://huggingface.co/")) {
    s = s.substr(std::strlen("http://huggingface.co/"));
    explicit_hf = true;
  }

  if (!explicit_hf && !allow_bare) return out;
  if (!explicit_hf) {
    // Reject local paths (drive letters, leading dot/slash, backslashes, .gguf/.fitq suffix, or existing local paths).
    const std::string low = to_lower_ascii(s);
    if (s.find('\\') != std::string::npos || s.starts_with(".") || s.starts_with("/") ||
        low.ends_with(".gguf") || low.ends_with(".fitq")) {
      return out;
    }
    std::error_code ec;
    if (fs::exists(vx::platform::utf8_path(s), ec)) return out;
  }

  // Strip trailing slash / query; capture `/tree/<revision>` if pasted from browser URL.
  while (!s.empty() && s.back() == '/') s.pop_back();
  if (const size_t q = s.find('?'); q != std::string::npos) s.resize(q);
  std::string url_revision;
  if (const size_t t = s.find("/tree/"); t != std::string::npos) {
    url_revision = s.substr(t + 6);
    while (!url_revision.empty() && url_revision.back() == '/') url_revision.pop_back();
    s.resize(t);
    if (!url_revision.empty() && !is_safe_hf_revision(url_revision)) return out;
  }

  std::string filter;
  if (const size_t colon = s.find(':'); colon != std::string::npos) {
    filter = s.substr(colon + 1);
    s.resize(colon);
  }
  std::string revision = url_revision;
  if (const size_t at = s.find('@'); at != std::string::npos) {
    if (!revision.empty()) return out;  // Ambiguous `/tree/<rev>` + `@<rev>`
    revision = s.substr(at + 1);
    s.resize(at);
    if (!is_safe_hf_revision(revision)) return out;
  }
  const size_t slash = s.find('/');
  if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
    return out;
  }
  const std::string org = s.substr(0, slash);
  const std::string repo = s.substr(slash + 1);
  if (!is_safe_hf_component(org) || !is_safe_hf_component(repo)) return out;
  if (!filter.empty() && !is_safe_remote_filename(filter)) return out;

  out.valid = true;
  out.org = org;
  out.repo = repo;
  out.revision = revision;
  out.filter = filter;
  return out;
}

GgufRole classify_gguf_role_from_header_bytes(const uint8_t* data,
                                              size_t len,
                                              std::string_view filename,
                                              std::string* out_arch) {
  if (!data || len < 24) return GgufRole::Unknown;
  auto read_u32 = [&](size_t& off, uint32_t& out) -> bool {
    if (off + 4 > len) return false;
    std::memcpy(&out, data + off, 4);
    off += 4;
    return true;
  };
  auto read_u64 = [&](size_t& off, uint64_t& out) -> bool {
    if (off + 8 > len) return false;
    std::memcpy(&out, data + off, 8);
    off += 8;
    return true;
  };
  auto read_str = [&](size_t& off, std::string& out, size_t max_len) -> bool {
    uint64_t slen = 0;
    if (!read_u64(off, slen) || slen > max_len || slen > len - off) return false;
    out.assign(reinterpret_cast<const char*>(data + off), static_cast<size_t>(slen));
    off += static_cast<size_t>(slen);
    return true;
  };
  auto scalar_width = [](uint32_t t) -> size_t {
    switch (t) {
      case 0: case 1: case 7: return 1;        // U8, I8, BOOL
      case 2: case 3: return 2;                // U16, I16
      case 4: case 5: case 6: return 4;        // U32, I32, F32
      case 10: case 11: case 12: return 8;     // U64, I64, F64
      default: return 0;
    }
  };
  std::function<bool(size_t&, uint32_t, int)> skip_val = [&](size_t& off, uint32_t t, int depth) -> bool {
    if (depth > 4) return false;
    const size_t sw = scalar_width(t);
    if (sw > 0) {
      if (sw > len - off) return false;
      off += sw;
      return true;
    }
    if (t == 8) {  // STRING
      uint64_t slen = 0;
      if (!read_u64(off, slen) || slen > len - off) return false;
      off += static_cast<size_t>(slen);
      return true;
    }
    if (t == 9) {  // ARRAY
      uint32_t elem_t = 0;
      uint64_t count = 0;
      if (!read_u32(off, elem_t) || !read_u64(off, count)) return false;
      const size_t ew = scalar_width(elem_t);
      if (ew > 0) {
        if (count > (len - off) / ew) return false;
        off += static_cast<size_t>(count) * ew;
        return true;
      }
      if (count > (1ull << 24)) return false;
      for (uint64_t k = 0; k < count; ++k) {
        if (!skip_val(off, elem_t, depth + 1)) return false;
      }
      return true;
    }
    return false;
  };

  size_t off = 0;
  uint32_t magic = 0, version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!read_u32(off, magic) || magic != 0x46554747u) return GgufRole::Unknown;  // "GGUF"
  if (!read_u32(off, version) || (version != 2u && version != 3u)) return GgufRole::Unknown;
  if (!read_u64(off, n_tensors) || !read_u64(off, n_kv) || n_kv > (1ull << 20)) return GgufRole::Unknown;
  (void)n_tensors;

  std::string arch;
  std::string gen_type;
  bool is_adapter = false;
  bool has_vision_marker = false;
  bool has_dflash_marker = false;
  bool has_tokenizer_tokens = false;
  std::set<std::string> block_count_keys;
  bool truncated = false;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vtype = 0;
    if (!read_str(off, key, 65536) || !read_u32(off, vtype)) {
      truncated = true;
      break;
    }
    if (key == "adapter.type" || key == "adapter.lora.alpha") {
      is_adapter = true;
    } else if (key == "clip.has_vision_encoder" || key == "vision.block_count" ||
               key == "clip.vision.block_count" || key == "gemma4.vision.block_count" ||
               key == "muse.vision.block_count") {
      has_vision_marker = true;
    } else if (key == "dflash.block_count" || key == "dflash.target_layer_ids" ||
               key == "dflash.target_layers" || key == "dflash.mask_token_id") {
      has_dflash_marker = true;
    } else if (key == "tokenizer.ggml.tokens") {
      has_tokenizer_tokens = true;
    } else if (key.ends_with(".block_count")) {
      block_count_keys.insert(key);
    }

    if (key == "general.architecture" && vtype == 8u) {
      if (!read_str(off, arch, 4096)) {
        truncated = true;
        break;
      }
      continue;
    }
    if (key == "general.type" && vtype == 8u) {
      if (!read_str(off, gen_type, 4096)) {
        truncated = true;
        break;
      }
      continue;
    }
    if (!skip_val(off, vtype, 0)) {
      truncated = true;
      break;
    }
  }

  if (out_arch && !arch.empty()) *out_arch = arch;
  const std::string arch_low = to_lower_ascii(arch);
  std::string fn_low = to_lower_ascii(filename);
  if (fn_low.ends_with(".axd_dl")) fn_low.resize(fn_low.size() - 7);

  if (is_adapter || to_lower_ascii(gen_type) == "adapter") return GgufRole::LoraAdapter;
  if (arch_low == "clip" || arch_low.find("vision") != std::string::npos || has_vision_marker) {
    return GgufRole::VisionMmproj;
  }
  if (arch_low.find("dflash") != std::string::npos || has_dflash_marker) {
    return GgufRole::DFlashDrafter;
  }
  if (has_tokenizer_tokens) {
    return GgufRole::MainModel;
  }
  if (!arch.empty() && block_count_keys.count(arch + ".block_count") > 0) {
    // Only infer VisionMmproj from absence of `tokenizer.ggml.tokens` when we parsed ALL KV keys without truncation!
    if (!truncated) {
      if (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos) {
        return GgufRole::VisionMmproj;
      }
      return GgufRole::MainModel;
    }
  }
  return GgufRole::Unknown;
}

GgufRole classify_gguf_role_from_file_header(const std::filesystem::path& path, std::string* out_arch) {
  std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(path.filename()));
  if (fn_low.ends_with(".axd_dl")) fn_low.resize(fn_low.size() - 7);
  if (fn_low.ends_with(".fitq")) {
    std::string farch;
    if (peek_fitq_metadata(path, &farch, nullptr, nullptr)) {
      if (out_arch) *out_arch = farch;
    }
    return GgufRole::MainModel;
  }

  constexpr size_t kPeekBytes = 262144;
  std::ifstream in(path, std::ios::binary);
  if (!in) return GgufRole::Unknown;
  std::vector<uint8_t> buf(kPeekBytes);
  in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  const auto got = static_cast<size_t>(in.gcount());
  if (got < 24) return GgufRole::Unknown;
  const GgufRole r = classify_gguf_role_from_header_bytes(buf.data(), got, fn_low, out_arch);
  if (r != GgufRole::Unknown) return r;

  // If leading 256 KiB truncated before role-defining KV entries on a local file, inspect full GGUF KV table
  // via read_shard() WITHOUT falling back to filename guessing!
  try {
    const auto sh = vx::gguf::read_shard(path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    std::string arch;
    if (const auto* av = find_kv("general.architecture"); av && av->type == vx::gguf::ValueType::STRING) {
      arch = av->s;
    }
    if (out_arch && !arch.empty()) *out_arch = arch;
    const std::string arch_low = to_lower_ascii(arch);
    if (const auto* gt = find_kv("general.type"); gt && gt->type == vx::gguf::ValueType::STRING) {
      if (to_lower_ascii(gt->s) == "adapter") return GgufRole::LoraAdapter;
    }
    if (find_kv("adapter.type") != nullptr || find_kv("adapter.lora.alpha") != nullptr) return GgufRole::LoraAdapter;
    if (arch_low == "clip" || arch_low.find("vision") != std::string::npos ||
        find_kv("clip.has_vision_encoder") != nullptr || find_kv("vision.block_count") != nullptr ||
        find_kv("clip.vision.block_count") != nullptr || find_kv("gemma4.vision.block_count") != nullptr ||
        find_kv("muse.vision.block_count") != nullptr) {
      return GgufRole::VisionMmproj;
    }
    if (arch_low.find("dflash") != std::string::npos || find_kv("dflash.block_count") != nullptr ||
        find_kv("dflash.target_layer_ids") != nullptr || find_kv("dflash.target_layers") != nullptr ||
        find_kv("dflash.mask_token_id") != nullptr) {
      return GgufRole::DFlashDrafter;
    }
    if (find_kv("tokenizer.ggml.tokens") != nullptr) return GgufRole::MainModel;
    if (!arch.empty() && find_kv(arch + ".block_count") != nullptr) {
      if (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos) {
        return GgufRole::VisionMmproj;
      }
      return GgufRole::MainModel;
    }
  } catch (const std::exception&) {
  }
  return GgufRole::Unknown;
}

GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch,
                            std::string* out_quant_hint) {
  std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(path.filename()));
  if (fn_low.ends_with(".axd_dl")) fn_low.resize(fn_low.size() - 7);
  if (out_quant_hint) *out_quant_hint = infer_quant_hint_from_name(fn_low);

  if (fn_low.ends_with(".fitq")) {
    std::string farch;
    if (peek_fitq_metadata(path, &farch, nullptr, nullptr)) {
      if (out_arch) *out_arch = farch;
    }
    return GgufRole::MainModel;
  }

  // Peek lightweight GGUF header metadata (read-only mmap; touches header only).
  try {
    const auto sh = vx::gguf::read_shard(path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    std::string arch;
    if (const auto* av = find_kv("general.architecture"); av && av->type == vx::gguf::ValueType::STRING) {
      arch = av->s;
    }
    if (out_arch) *out_arch = arch;
    const std::string arch_low = to_lower_ascii(arch);

    if (const auto* gt = find_kv("general.type"); gt && gt->type == vx::gguf::ValueType::STRING) {
      if (to_lower_ascii(gt->s) == "adapter") return GgufRole::LoraAdapter;
    }
    if (find_kv("adapter.type") != nullptr || find_kv("adapter.lora.alpha") != nullptr) {
      return GgufRole::LoraAdapter;
    }
    if (arch_low == "clip" || arch_low.find("vision") != std::string::npos ||
        find_kv("clip.has_vision_encoder") != nullptr || find_kv("vision.block_count") != nullptr ||
        find_kv("clip.vision.block_count") != nullptr || find_kv("gemma4.vision.block_count") != nullptr ||
        find_kv("muse.vision.block_count") != nullptr) {
      return GgufRole::VisionMmproj;
    }
    if (arch_low.find("dflash") != std::string::npos ||
        find_kv("dflash.block_count") != nullptr || find_kv("dflash.target_layer_ids") != nullptr ||
        find_kv("dflash.target_layers") != nullptr || find_kv("dflash.mask_token_id") != nullptr) {
      return GgufRole::DFlashDrafter;
    }
    // Check if the GGUF header declares a full LLM architecture (`<arch>.block_count` or `tokenizer.ggml.tokens`)
    // without DFlash/Vision/Adapter markers -> definitively a MainModel (even if filename contains `-win16g-dflash`!).
    if (!arch.empty()) {
      const std::string blk_key = arch + ".block_count";
      if (find_kv(blk_key) != nullptr || find_kv("tokenizer.ggml.tokens") != nullptr) {
        // Vision towers sometimes embed base arch name in `general.architecture` without `vision.block_count`;
        // distinguish by checking whether `mmproj` / `vision` appears in filename and no `tokenizer.ggml.tokens`.
        if (find_kv("tokenizer.ggml.tokens") == nullptr &&
            (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos)) {
          return GgufRole::VisionMmproj;
        }
        return GgufRole::MainModel;
      }
    }
    if (find_kv("tokenizer.ggml.tokens") != nullptr) {
      return GgufRole::MainModel;
    }
  } catch (const std::exception&) {
    // Fallback purely to filename heuristics if file isn't readable yet (e.g., synthetic test path).
  }

  if (fn_low.find("lora") != std::string::npos) return GgufRole::LoraAdapter;
  if (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos) {
    return GgufRole::VisionMmproj;
  }
  const bool is_main_dflash_preset =
      (fn_low.find("win16g-dflash") != std::string::npos || fn_low.find("win12g-dflash") != std::string::npos ||
       fn_low.find("win16g_dflash") != std::string::npos || fn_low.find("win12g_dflash") != std::string::npos);
  if (!is_main_dflash_preset &&
      (fn_low.find("dflash") != std::string::npos || fn_low.find("drafter") != std::string::npos)) {
    return GgufRole::DFlashDrafter;
  }
  if (fn_low.ends_with(".gguf")) return GgufRole::MainModel;
  return GgufRole::Unknown;
}

DiscoveredBundle discover_model_bundle(const std::filesystem::path& path_or_dir,
                                       uint64_t avail_vram_bytes,
                                       std::string_view preferred_filter,
                                       bool auto_drafter,
                                       bool auto_vision) {
  std::error_code ec;
  if (!fs::exists(path_or_dir, ec)) {
    vx::fail("Model path '{}' does not exist", vx::platform::path_to_utf8(path_or_dir));
  }

  DiscoveredBundle b{};
  if (fs::is_regular_file(path_or_dir, ec)) {
    const fs::path parent = path_or_dir.has_parent_path() ? path_or_dir.parent_path() : fs::path(".");
    const auto siblings = scan_model_entries_in_dir(parent);
    const std::string fn = vx::platform::path_to_utf8(path_or_dir.filename());
    const bool is_fitq = to_lower_ascii(fn).ends_with(".fitq");
    const SplitNameInfo si = is_fitq ? SplitNameInfo{} : parse_split_gguf_name(fn);
    b.main_path = path_or_dir;
    b.shard_paths = {path_or_dir};
    b.id = is_fitq ? fitq_display_id(path_or_dir)
                   : (si.is_split ? si.base_stem : vx::platform::path_to_utf8(path_or_dir.stem()));
    b.display_name = b.id;
    b.source_dir = vx::platform::path_to_utf8(parent);
    b.main_bytes = fs::file_size(path_or_dir, ec);
    b.num_shards = si.is_split ? si.shard_total : 1;
    (void)classify_gguf_role(path_or_dir, &b.family, &b.quant_hint);
    ScannedModelEntry self_entry{};
    self_entry.path = path_or_dir;
    self_entry.shard_paths = {path_or_dir};
    self_entry.base_name = b.id;
    self_entry.role = GgufRole::MainModel;
    self_entry.arch = b.family;
    self_entry.quant_hint = b.quant_hint;
    self_entry.total_bytes = b.main_bytes;
    self_entry.num_shards = b.num_shards;
    self_entry.is_split = si.is_split;
    self_entry.is_fitq = is_fitq;
    populate_model_compat_metadata(self_entry);
    for (const auto& s : siblings) {
      if (s.base_name == b.id && s.role == GgufRole::MainModel &&
          (!si.is_split || (s.is_split && s.num_shards == si.shard_total))) {
        b.main_bytes = s.total_bytes;
        b.num_shards = s.num_shards;
        if (!s.shard_paths.empty()) b.shard_paths = s.shard_paths;
        self_entry = s;
        break;
      }
    }
    if (auto_drafter) {
      if (const auto* df = pick_best_drafter(siblings, self_entry, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_shard_paths = df->shard_paths.empty() ? std::vector<fs::path>{df->path} : df->shard_paths;
        b.drafter_bytes = df->total_bytes;
      }
    }
    if (auto_vision) {
      if (const auto* vis = pick_best_vision(siblings, self_entry)) {
        b.mmproj_path = vis->path;
        b.mmproj_shard_paths = vis->shard_paths.empty() ? std::vector<fs::path>{vis->path} : vis->shard_paths;
        b.mmproj_bytes = vis->total_bytes;
      }
    }
    return b;
  }

  if (fs::is_directory(path_or_dir, ec)) {
    auto entries = scan_model_entries_in_dir(path_or_dir);
    if (entries.empty()) {
      // Check 1 level deeper if the user pointed at a parent folder containing a single model folder.
      for (const auto& sub : fs::directory_iterator(path_or_dir, ec)) {
        if (sub.is_directory(ec)) {
          auto sub_entries = scan_model_entries_in_dir(sub.path());
          entries.insert(entries.end(), sub_entries.begin(), sub_entries.end());
        }
      }
    }
    const auto* main_ent = pick_best_main_model(entries, avail_vram_bytes, preferred_filter);
    if (!main_ent) {
      if (!preferred_filter.empty()) {
        std::string avail;
        for (const auto& e : entries) {
          if (e.role != GgufRole::MainModel) continue;
          if (!avail.empty()) avail += ", ";
          avail += e.base_name;
        }
        vx::fail("No main GGUF / FITQ model matching ':{}' in '{}' (available: {})",
                 preferred_filter, vx::platform::path_to_utf8(path_or_dir),
                 avail.empty() ? "none" : avail);
      }
      vx::fail("No runnable main GGUF or FITQ 1.0 model found inside directory '{}'",
               vx::platform::path_to_utf8(path_or_dir));
    }
    b.main_path = main_ent->path;
    b.shard_paths = main_ent->shard_paths.empty() ? std::vector<fs::path>{main_ent->path} : main_ent->shard_paths;
    b.id = main_ent->base_name;
    b.display_name = main_ent->base_name;
    b.main_bytes = main_ent->total_bytes;
    b.num_shards = main_ent->num_shards;
    b.family = main_ent->arch;
    b.quant_hint = main_ent->quant_hint;
    const fs::path main_parent =
        (main_ent->path.has_parent_path() && !main_ent->path.parent_path().empty()) ? main_ent->path.parent_path() : fs::path(".");
    b.source_dir = vx::platform::path_to_utf8(main_parent);

    // Search companions within the chosen main model's exact directory so sibling models don't cross-wire!
    const auto same_dir = scan_model_entries_in_dir(main_parent);
    if (auto_drafter) {
      if (const auto* df = pick_best_drafter(same_dir, *main_ent, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_shard_paths = df->shard_paths.empty() ? std::vector<fs::path>{df->path} : df->shard_paths;
        b.drafter_bytes = df->total_bytes;
      }
    }
    if (auto_vision) {
      if (const auto* vis = pick_best_vision(same_dir, *main_ent)) {
        b.mmproj_path = vis->path;
        b.mmproj_shard_paths = vis->shard_paths.empty() ? std::vector<fs::path>{vis->path} : vis->shard_paths;
        b.mmproj_bytes = vis->total_bytes;
      }
    }
    return b;
  }

  vx::fail("Model path '{}' is neither a regular file nor a directory",
           vx::platform::path_to_utf8(path_or_dir));
}

std::vector<DiscoveredBundle> discover_all_models_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          uint64_t avail_vram_bytes) {
  std::vector<DiscoveredBundle> result;
  std::set<std::string> seen_main_paths;
  std::set<std::string> used_ids;
  std::error_code ec;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    const auto entries = scan_model_entries_in_dir(d);
    // Every model's intrinsic ID is its own primary filename stem (`e.path.stem()`):
    // - single file `m.gguf` -> `m`
    // - split group `m-00001-of-00002.gguf` -> `m-00001-of-00002` (NEVER shifts to `m` when siblings are deleted!)
    // - official FITQ 1.0 `dir/model.fitq` -> `dir/model` (for `org__repo` slugs) or `dir` (for local folders)
    // On case-sensitive Linux filesystems where `m.GGUF` and `m.gguf` share the exact same stem in one dir:
    // - in cache root: BOTH receive their full `e.path.filename()` (`m.GGUF`, `m.gguf`)
    // - in child subdirs: BOTH receive `<dir>/<filename>` from the start (`org__repo/m.GGUF`, `org__repo/m.gguf`)
    //   so adding a new file to root can NEVER steal a subdirectory model's existing ID!
    std::unordered_map<std::string, int> single_stem_counts;
    for (const auto& e : entries) {
      if (e.role == GgufRole::MainModel && !e.is_split) {
        single_stem_counts[vx::platform::path_to_utf8(e.path.stem())]++;
      }
    }
    const std::string parent_name = dir_label_for_model_id(d);
    for (const auto& e : entries) {
      if (e.role != GgufRole::MainModel) continue;
      const fs::path canon = fs::weakly_canonical(e.path, ec);
      const std::string key = vx::platform::path_to_utf8(ec ? e.path : canon);
      if (!seen_main_paths.insert(key).second) continue;

      DiscoveredBundle b{};
      b.main_path = e.path;
      b.shard_paths = e.shard_paths.empty() ? std::vector<fs::path>{e.path} : e.shard_paths;
      b.main_bytes = e.total_bytes;
      b.num_shards = e.num_shards;
      b.family = e.arch;
      b.quant_hint = e.quant_hint;
      b.source_dir = vx::platform::path_to_utf8(d);
      b.display_name = e.base_name;

      const std::string raw_stem = vx::platform::path_to_utf8(e.path.stem());
      const std::string raw_filename = vx::platform::path_to_utf8(e.path.filename());
      const bool dup_ext_single = (!e.is_split && single_stem_counts[raw_stem] > 1);
      // Stable canonical ID invariant (P0-2):
      // - Root-level models keep bare `<stem>` (or `<filename>` when dup-ext in root).
      // - Subdirectory models ALWAYS get a stable `<subdir>/<stem>` (or `<subdir>/<filename>` when dup-ext)
      //   even when only 1 subdir model exists, so adding `a__repo/m.gguf` or root `m.gguf` NEVER shifts
      //   or hijacks `b__repo/m`'s canonical ID!
      const std::string base_token = dup_ext_single ? raw_filename : raw_stem;
      std::string intrinsic_name = base_token;
      if (!is_root_dir && !parent_name.empty()) {
        intrinsic_name = parent_name + "/" + base_token;
      }

      std::string id = intrinsic_name;
      if (!used_ids.insert(id).second) {
        int suffix = 2;
        if (!parent_name.empty() && intrinsic_name.find('/') == std::string::npos) {
          id = parent_name + "/" + intrinsic_name;
        } else {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
        while (!used_ids.insert(id).second) {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
      }
      if (!e.is_split) {
        // Always reserve this single file's full filename (root: `m.gguf`, subdir: `<dir>/m.gguf`) so that
        // deleting a same-dir case-ext sibling never lets another directory steal its prior ID!
        if (is_root_dir) {
          used_ids.insert(raw_filename);
        } else if (!parent_name.empty()) {
          used_ids.insert(parent_name + "/" + raw_filename);
        }
        if (dup_ext_single) {
          if (is_root_dir) {
            used_ids.insert(raw_stem);
          } else if (!parent_name.empty()) {
            used_ids.insert(parent_name + "/" + raw_stem);
          }
        }
      }
      b.id = id;

      if (const auto* df = pick_best_drafter(entries, e, avail_vram_bytes)) {
        b.drafter_path = df->path;
        b.drafter_shard_paths = df->shard_paths.empty() ? std::vector<fs::path>{df->path} : df->shard_paths;
        b.drafter_bytes = df->total_bytes;
      }
      if (const auto* vis = pick_best_vision(entries, e)) {
        b.mmproj_path = vis->path;
        b.mmproj_shard_paths = vis->shard_paths.empty() ? std::vector<fs::path>{vis->path} : vis->shard_paths;
        b.mmproj_bytes = vis->total_bytes;
      }
      result.push_back(std::move(b));
    }
  };

  for (const auto& root_raw : dirs) {
    const fs::path root = resolve_existing_dir_canonical(root_raw, /*fail_on_error=*/false, "axd list");
    if (root.empty()) continue;
    collect_dir(root, /*is_root_dir=*/true);
    std::vector<fs::path> subdirs;
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (ent.is_directory(ec)) subdirs.push_back(root / ent.path().filename());
    }
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto& sd : subdirs) collect_dir(sd, /*is_root_dir=*/false);
  }
  return result;
}

std::string sha256_file_hex(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) vx::fail("sha256: cannot open '{}'", vx::platform::path_to_utf8(path));
  vx::core::Sha256 ctx;
  std::vector<uint8_t> buf(1u << 20);
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto got = in.gcount();
    if (got > 0) ctx.update(buf.data(), static_cast<size_t>(got));
  }
  if (in.bad()) vx::fail("sha256: read error on '{}'", vx::platform::path_to_utf8(path));
  return ctx.hex();
}

namespace {

class RepoPullLock {
 public:
  explicit RepoPullLock(const fs::path& repo_dir) {
    const fs::path lock_path = repo_dir / ".axd_pull.lock";
#if defined(_WIN32)
    h_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                     FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_ == INVALID_HANDLE_VALUE) {
      vx::fail("axd pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    OVERLAPPED ov{};
    if (!LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
      CloseHandle(h_);
      h_ = INVALID_HANDLE_VALUE;
      vx::fail("axd pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#else
    fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd_ < 0) {
      vx::fail("axd pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    while (::flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      ::close(fd_);
      fd_ = -1;
      vx::fail("axd pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#endif
  }

  ~RepoPullLock() {
#if defined(_WIN32)
    if (h_ != INVALID_HANDLE_VALUE) {
      OVERLAPPED ov{};
      (void)UnlockFileEx(h_, 0, MAXDWORD, MAXDWORD, &ov);
      CloseHandle(h_);
    }
#else
    if (fd_ >= 0) {
      (void)::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
#endif
  }

  RepoPullLock(const RepoPullLock&) = delete;
  RepoPullLock& operator=(const RepoPullLock&) = delete;

 private:
#if defined(_WIN32)
  HANDLE h_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
};

bool replace_file_no_predelete(const fs::path& src, const fs::path& dst, std::string& err_msg) {
#if defined(_WIN32)
  if (MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
    return true;
  }
  err_msg = "MoveFileExW error " + std::to_string(GetLastError());
  return false;
#else
  if (::rename(src.c_str(), dst.c_str()) == 0) return true;
  err_msg = std::strerror(errno);
  return false;
#endif
}

}  // namespace

void commit_staged_files_atomic(const std::vector<std::pair<fs::path, fs::path>>& swaps,
                                const std::vector<fs::path>& removals) {
  if (swaps.empty() && removals.empty()) return;
  std::error_code ec;
  auto dedup_path_key = [](const fs::path& p) {
    std::error_code kec;
    if (p.has_parent_path()) {
      const fs::path cp = fs::canonical(p.parent_path(), kec);
      if (!kec && !cp.empty()) return vx::platform::path_to_utf8(cp / p.filename());
    }
    return vx::platform::path_to_utf8(p);
  };
  std::set<std::string> swap_dst_keys;
  for (const auto& [tmp_p, dst_p] : swaps) {
    if (!fs::is_regular_file(tmp_p, ec)) {
      vx::fail("axd pull: staged file '{}' missing before atomic commit", vx::platform::path_to_utf8(tmp_p));
    }
    swap_dst_keys.insert(dedup_path_key(dst_p));
  }

  std::vector<fs::path> dedup_removals;
  std::set<std::string> seen_rem_keys;
  for (const auto& rem_p : removals) {
    const std::string rk = dedup_path_key(rem_p);
    if (swap_dst_keys.count(rk) > 0 || !seen_rem_keys.insert(rk).second) continue;
    dedup_removals.push_back(rem_p);
  }

  // Single-file fast path: OS-native atomic replace with zero pre-delete window (only when no removals are bundled).
  if (swaps.size() == 1 && dedup_removals.empty()) {
    std::string err;
    if (!replace_file_no_predelete(swaps[0].first, swaps[0].second, err)) {
      vx::fail("axd pull: failed committing '{}' -> '{}': {}",
               vx::platform::path_to_utf8(swaps[0].first), vx::platform::path_to_utf8(swaps[0].second), err);
    }
    return;
  }

  // Multi-file transactional commit: move every existing target (and every invalidated sidecar in `removals`)
  // to a sibling `.axd_bak` backup first, move every staged file into place, and roll back 100% of both
  // backups & moved files if ANY step fails!
  std::vector<std::pair<fs::path, fs::path>> backups;   // {dst, bak}
  std::vector<std::pair<fs::path, fs::path>> committed; // {tmp, dst}

  auto rollback_all = [&]() {
    std::string ign;
    for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
    for (auto it = backups.rbegin(); it != backups.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
  };

  auto backup_if_exists = [&](const fs::path& dst_p) {
    if (fs::exists(dst_p, ec)) {
      fs::path bak_p = dst_p;
      bak_p += ".axd_bak";
      std::string err;
      if (!replace_file_no_predelete(dst_p, bak_p, err)) {
        rollback_all();
        vx::fail("axd pull: failed backing up '{}' before multi-file commit: {}",
                 vx::platform::path_to_utf8(dst_p), err);
      }
      backups.emplace_back(dst_p, bak_p);
    }
  };

  for (const auto& [tmp_p, dst_p] : swaps) {
    (void)tmp_p;
    backup_if_exists(dst_p);
  }
  for (const auto& rem_p : dedup_removals) {
    backup_if_exists(rem_p);
  }

  for (const auto& [tmp_p, dst_p] : swaps) {
    std::string err;
    if (!replace_file_no_predelete(tmp_p, dst_p, err)) {
      rollback_all();
      vx::fail("axd pull: failed committing '{}' -> '{}' (rolled back previous cached files): {}",
               vx::platform::path_to_utf8(tmp_p), vx::platform::path_to_utf8(dst_p), err);
    }
    committed.emplace_back(tmp_p, dst_p);
  }

  for (const auto& [dst_p, bak_p] : backups) {
    (void)dst_p;
    fs::remove(bak_p, ec);
  }
}

SplitAuditResult audit_split_filenames(const std::vector<std::string>& filenames) {
  SplitAuditResult res{};
  std::map<std::pair<std::string, int>, std::map<int, std::vector<std::string>>> groups;
  std::set<std::pair<std::string, int>> out_of_range_groups;
  for (const auto& fn : filenames) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (!si.is_split) continue;
    const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
    if (si.shard_no < 1 || si.shard_no > si.shard_total) {
      out_of_range_groups.insert(gk);
      continue;
    }
    groups[gk][si.shard_no].push_back(fn);
  }
  for (const auto& [gk, by_idx] : groups) {
    const auto& [stem, total] = gk;
    bool dup = false;
    for (const auto& [idx, vec] : by_idx) {
      (void)idx;
      if (vec.size() > 1) {
        dup = true;
        break;
      }
    }
    if (dup) {
      res.has_duplicate_shard = true;
      res.duplicate_groups.push_back(stem);
    }
    bool inc = (out_of_range_groups.count(gk) > 0) || (static_cast<int>(by_idx.size()) != total);
    if (!inc) {
      for (int s = 1; s <= total; ++s) {
        if (by_idx.count(s) == 0) {
          inc = true;
          break;
        }
      }
    }
    if (inc) {
      res.has_incomplete_group = true;
      res.incomplete_groups.push_back(stem);
    }
  }
  for (const auto& gk : out_of_range_groups) {
    if (groups.count(gk) == 0) {
      res.has_incomplete_group = true;
      res.incomplete_groups.push_back(gk.first);
    }
  }
  return res;
}

std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected) {
  std::set<std::pair<std::string, int>> wanted_groups;
  std::set<std::string> result_set(initial_selected.begin(), initial_selected.end());
  for (const auto& fn : initial_selected) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) wanted_groups.insert({si.base_stem, si.shard_total});
  }
  if (!wanted_groups.empty()) {
    std::map<std::pair<std::string, int>, std::map<int, std::vector<std::string>>> groups;
    for (const auto& fn : all_repo_files) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
      if (!si.is_split || wanted_groups.count(gk) == 0) continue;
      if (si.shard_no < 1 || si.shard_no > si.shard_total) {
        vx::fail("axd pull: split GGUF '{}' has invalid shard index {:05d}-of-{:05d}",
                 si.base_stem, si.shard_no, si.shard_total);
      }
      result_set.insert(fn);
      groups[gk][si.shard_no].push_back(fn);
    }
    for (const auto& gk : wanted_groups) {
      const auto& [stem, shard_total] = gk;
      const auto it = groups.find(gk);
      if (it == groups.end() || shard_total <= 0) {
        vx::fail("axd pull: split GGUF group '{}' ({} shards) has no valid shards", stem, shard_total);
      }
      for (int s = 1; s <= shard_total; ++s) {
        const auto sit = it->second.find(s);
        if (sit == it->second.end() || sit->second.empty()) {
          vx::fail("axd pull: split GGUF '{}' is incomplete in repository (missing shard {:05d}-of-{:05d})",
                   stem, s, shard_total);
        }
        if (sit->second.size() > 1) {
          vx::fail("axd pull: split GGUF '{}' has duplicate shard index {:05d}-of-{:05d} ({} files); refusing ambiguous split group",
                   stem, s, shard_total, sit->second.size());
        }
      }
    }
  }
  std::vector<std::string> out;
  out.reserve(result_set.size());
  for (const auto& fn : all_repo_files) {
    if (result_set.count(fn) > 0) out.push_back(fn);
  }
  return out;
}

std::vector<std::string> select_fitq_required_companions(
    const std::vector<std::string>& all_repo_files,
    bool has_selected_fitq,
    std::string_view repo_id,
    std::string_view revision) {
  if (!has_selected_fitq) return {};
  std::vector<std::string> comps;
  bool has_tokenizer_json = false;
  for (const auto& fn : all_repo_files) {
    const std::string low = to_lower_ascii(fn);
    if (!is_fitq_companion_filename(low)) continue;
    if (low == "tokenizer.json") has_tokenizer_json = true;
    comps.push_back(fn);
  }
  if (!has_tokenizer_json) {
    vx::fail("axd pull: FITQ repository '{}' (revision '{}') is missing required 'tokenizer.json'",
             repo_id, revision.empty() ? "main" : revision);
  }
  return comps;
}

std::string build_hf_metadata_url(const HfRepoSpec& spec) {
  if (!spec.valid) vx::fail("build_hf_metadata_url: invalid HuggingFace repo spec");
  std::string url = "https://huggingface.co/api/models/" + spec.repo_id();
  if (!spec.revision.empty()) {
    url += "/revision/" + url_encode_hf_revision(spec.revision);
  }
  return url;
}

namespace {

std::string extract_sidecar_commit_sha(std::string_view sidecar_line, uint64_t actual_file_size) {
  const std::string s = trim_ws(sidecar_line);
  if (s.empty()) return {};
  std::vector<std::string> parts;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t sep = s.find('|', pos);
    if (sep == std::string::npos) {
      parts.push_back(s.substr(pos));
      break;
    }
    parts.push_back(s.substr(pos, sep - pos));
    pos = sep + 1;
  }
  if (parts.empty() || parts[0].empty()) return {};
  if (parts.size() >= 3 && !parts[2].empty()) {
    try {
      const uint64_t expected_sz = std::stoull(parts[2]);
      if (expected_sz > 0 && actual_file_size != expected_sz) return {};
    } catch (const std::exception&) {
      return {};
    }
  }
  return to_lower_ascii(parts[0]);
}

bool sidecar_matches_requested_rev(std::string_view sidecar_line,
                                   uint64_t actual_file_size,
                                   std::string_view requested_rev) {
  const std::string s = trim_ws(sidecar_line);
  if (s.empty() || requested_rev.empty()) return false;
  std::vector<std::string> parts;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t sep = s.find('|', pos);
    if (sep == std::string::npos) {
      parts.push_back(s.substr(pos));
      break;
    }
    parts.push_back(s.substr(pos, sep - pos));
    pos = sep + 1;
  }
  if (parts.empty() || parts[0].empty()) return false;
  // Verify stored size when field 2 is present and non-zero.
  if (parts.size() >= 3 && !parts[2].empty()) {
    try {
      const uint64_t expected_sz = std::stoull(parts[2]);
      if (expected_sz > 0 && actual_file_size != expected_sz) return false;
    } catch (const std::exception&) {
      return false;
    }
  }
  const std::string req_low = to_lower_ascii(requested_rev);
  const std::string sha_low = to_lower_ascii(parts[0]);
  if (sha_low == req_low) return true;
  if (parts.size() >= 4 && !parts[3].empty()) {
    size_t tpos = 0;
    const std::string& tags = parts[3];
    while (tpos <= tags.size()) {
      const size_t c = tags.find(',', tpos);
      const std::string tok = (c == std::string::npos) ? tags.substr(tpos) : tags.substr(tpos, c - tpos);
      if (tok == requested_rev) return true;
      if (c == std::string::npos) break;
      tpos = c + 1;
    }
  }
  return false;
}

fs::path normalized_parent_dir(const fs::path& p) {
  return (p.has_parent_path() && !p.parent_path().empty()) ? p.parent_path() : fs::path(".");
}

bool same_canonical_file_path(const fs::path& a, const fs::path& b) {
  std::error_code ec;
  if (fs::equivalent(a, b, ec) && !ec) return true;
  const fs::path ca = fs::weakly_canonical(a, ec);
  std::error_code ec2;
  const fs::path cb = fs::weakly_canonical(b, ec2);
  if (!ec && !ec2) return norm_path_component(ca) == norm_path_component(cb);
  return norm_path_component(a) == norm_path_component(b);
}

bool is_hex_str_of_len_local(std::string_view s, size_t expected_len) {
  if (s.size() != expected_len) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
  }
  return true;
}

std::string read_rev_sidecar_first_line(const fs::path& fp) {
  auto read_one = [&](const char* suffix) -> std::string {
    fs::path mp = fp;
    mp += suffix;
    std::error_code rec;
    if (!fs::is_regular_file(mp, rec)) return {};
    std::ifstream f(mp);
    std::string line;
    std::getline(f, line);
    return trim_ws(line);
  };
  const std::string axd_tok = read_one(".axd_rev");
  return !axd_tok.empty() ? axd_tok : read_one(".vx_rev");
}

// Extracts field 1 (`content_id`) from a sidecar token `commit_sha|content_id|size[|tags]`.
std::string extract_sidecar_content_id(std::string_view sidecar_line) {
  const std::string s = trim_ws(sidecar_line);
  const size_t p1 = s.find('|');
  if (p1 == std::string::npos) return {};
  const size_t p2 = s.find('|', p1 + 1);
  if (p2 == std::string::npos) return to_lower_ascii(s.substr(p1 + 1));
  return to_lower_ascii(s.substr(p1 + 1, p2 - p1 - 1));
}

// Extracts field 2 (`size`) from a sidecar token `commit_sha|content_id|size[|tags]`.
// Returns 0 if field 2 is absent, empty, non-numeric, or zero.
uint64_t extract_sidecar_recorded_size(std::string_view sidecar_line) {
  const std::string s = trim_ws(sidecar_line);
  const size_t p1 = s.find('|');
  if (p1 == std::string::npos) return 0;
  const size_t p2 = s.find('|', p1 + 1);
  if (p2 == std::string::npos) return 0;
  const size_t p3 = s.find('|', p2 + 1);
  const std::string sz_str = (p3 == std::string::npos) ? s.substr(p2 + 1) : s.substr(p2 + 1, p3 - p2 - 1);
  if (sz_str.empty()) return 0;
  for (char c : sz_str) {
    if (c < '0' || c > '9') return 0;
  }
  try {
    return std::stoull(sz_str);
  } catch (const std::exception&) {
    return 0;
  }
}

// Computes exact Git blob SHA-1 OID (`SHA1("blob <size>\0<file_bytes>")`) in lowercase 40-hex
// so non-LFS HuggingFace JSON config files stored in Git are cryptographically verified against
// their `.axd_rev` sidecar `git_oid` even on same-byte-length local user edits!
std::string git_blob_sha1_file_hex(const fs::path& fp) {
  std::error_code ec;
  const uint64_t fsz = fs::file_size(fp, ec);
  if (ec) vx::fail("git_blob_sha1_file_hex: cannot stat '{}'", vx::platform::path_to_utf8(fp));
  std::ifstream in(fp, std::ios::binary);
  if (!in) vx::fail("git_blob_sha1_file_hex: cannot open '{}'", vx::platform::path_to_utf8(fp));

  auto rotl32 = [](uint32_t v, unsigned n) noexcept -> uint32_t { return (v << n) | (v >> (32u - n)); };
  uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
  uint8_t block[64];
  size_t blen = 0;
  uint64_t total_bytes = 0;

  auto compress = [&](const uint8_t* b) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(b[i * 4]) << 24) | (uint32_t(b[i * 4 + 1]) << 16) |
             (uint32_t(b[i * 4 + 2]) << 8) | uint32_t(b[i * 4 + 3]);
    }
    for (int i = 16; i < 80; ++i) {
      w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) {
      uint32_t f = 0, k = 0;
      if (i < 20) {
        f = (bb & c) | ((~bb) & d);
        k = 0x5A827999u;
      } else if (i < 40) {
        f = bb ^ c ^ d;
        k = 0x6ED9EBA1u;
      } else if (i < 60) {
        f = (bb & c) | (bb & d) | (c & d);
        k = 0x8F1BBCDCu;
      } else {
        f = bb ^ c ^ d;
        k = 0xCA62C1D6u;
      }
      const uint32_t tmp = rotl32(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rotl32(bb, 30);
      bb = a;
      a = tmp;
    }
    h[0] += a;
    h[1] += bb;
    h[2] += c;
    h[3] += d;
    h[4] += e;
  };

  auto update = [&](const uint8_t* data, size_t n) {
    total_bytes += n;
    size_t off = 0;
    if (blen > 0) {
      const size_t take = std::min(n, size_t{64} - blen);
      std::memcpy(block + blen, data, take);
      blen += take;
      off += take;
      if (blen == 64) {
        compress(block);
        blen = 0;
      }
    }
    while (off + 64 <= n) {
      compress(data + off);
      off += 64;
    }
    if (off < n) {
      blen = n - off;
      std::memcpy(block, data + off, blen);
    }
  };

  const std::string hdr = "blob " + std::to_string(fsz);
  update(reinterpret_cast<const uint8_t*>(hdr.data()), hdr.size());
  const uint8_t nul = 0;
  update(&nul, 1);

  std::vector<uint8_t> buf(65536);
  uint64_t read_total = 0;
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto got = static_cast<size_t>(in.gcount());
    if (got > 0) {
      update(buf.data(), got);
      read_total += got;
    }
  }
  if (read_total != fsz) {
    vx::fail("git_blob_sha1_file_hex: size changed while reading '{}'", vx::platform::path_to_utf8(fp));
  }

  const uint64_t total_bits = total_bytes * 8ull;
  const uint8_t pad_one = 0x80u;
  update(&pad_one, 1);
  uint8_t zeros[64] = {};
  if (blen > 56) {
    update(zeros, size_t{64} - blen);
  }
  if (blen < 56) {
    update(zeros, size_t{56} - blen);
  }
  uint8_t len_be[8];
  for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
  update(len_be, 8);

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(40, '0');
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - j * 4)) & 0xFu];
    }
  }
  return out;
}

}  // namespace

bool sidecar_needs_provenance_refresh(std::string_view existing_sidecar,
                                      uint64_t expected_file_size,
                                      std::string_view resolved_commit_sha,
                                      bool has_immutable_rev,
                                      std::string_view requested_rev) {
  if (!has_immutable_rev || resolved_commit_sha.empty()) return false;
  const std::string cur_sha = extract_sidecar_commit_sha(existing_sidecar, expected_file_size);
  if (cur_sha.empty()) return true;
  // P1 #8: Compare resolved immutable commit SHA directly against sidecar's FIRST field (not just tag match!).
  if (cur_sha != to_lower_ascii(resolved_commit_sha)) return true;
  if (!requested_rev.empty() && !sidecar_matches_requested_rev(existing_sidecar, expected_file_size, requested_rev)) {
    return true;
  }
  return false;
}

std::string effective_offline_revision(std::string_view requested_rev,
                                       std::string_view resolved_commit_sha,
                                       bool has_immutable_rev) {
  if (has_immutable_rev && !resolved_commit_sha.empty()) {
    return std::string(resolved_commit_sha);
  }
  return std::string(requested_rev);
}

namespace {

// Validates provenance consistency across all active files actually loaded for `bundle` inside `repo_dir`:
// - Main weights / split shards
// - For FITQ: `tokenizer.json` (required when `require_fitq_tokenizer` is true) PLUS every present optional
//   loader config JSON (`config.json`, `tokenizer_config.json`, `generation_config.json`) read by `bind_dense_fitq()`
// - Enabled companions (`drafter_path`, `mmproj_path` + split shards); when `only_same_dir_companions` is true,
//   explicit user-provided companions from an unrelated external directory are skipped.
void validate_cache_bundle_provenance_impl(const fs::path& repo_dir,
                                           const DiscoveredBundle& bundle,
                                           std::string_view requested_rev,
                                           bool require_fitq_tokenizer,
                                           bool only_same_dir_companions) {
  std::error_code ec;
  if (bundle.main_path.empty()) return;
  const bool is_fitq = to_lower_ascii(vx::platform::path_to_utf8(bundle.main_path.filename())).ends_with(".fitq");
  const fs::path tok_p = repo_dir / "tokenizer.json";
  if (is_fitq && require_fitq_tokenizer) {
    if (!fs::is_regular_file(tok_p, ec) || fs::file_size(tok_p, ec) == 0) {
      vx::fail("FITQ bundle in '{}' is missing 'tokenizer.json'",
               vx::platform::path_to_utf8(repo_dir));
    }
  }

  std::vector<ScannedModelEntry> dir_entries;
  bool dir_scanned = false;
  auto ensure_dir_scanned = [&]() {
    if (!dir_scanned) {
      dir_entries = scan_model_entries_in_dir(repo_dir);
      dir_scanned = true;
    }
  };

  std::vector<fs::path> required_files;
  auto entry_contains_path = [](const ScannedModelEntry& ent, const fs::path& p) -> bool {
    if (same_canonical_file_path(ent.path, p)) return true;
    for (const auto& sp : ent.shard_paths) {
      if (same_canonical_file_path(sp, p)) return true;
    }
    return false;
  };
  auto append_model_files = [&](const fs::path& primary, const std::vector<fs::path>& shards, bool check_same_dir) {
    // R19 P1-2: Only accept pre-populated `shards` if it already covers the full split group; otherwise
    // fall through to `dir_entries` matching EVERY path in `ent.shard_paths` so shard 2+ expands to 1..N!
    const SplitNameInfo psi = primary.empty()
                                  ? SplitNameInfo{}
                                  : parse_split_gguf_name(vx::platform::path_to_utf8(primary.filename()));
    const bool shards_complete = !shards.empty() && (!psi.is_split || static_cast<int>(shards.size()) >= psi.shard_total);
    if (shards_complete) {
      for (const auto& sp : shards) {
        if (!check_same_dir || same_canonical_file_path(normalized_parent_dir(sp), repo_dir)) {
          required_files.push_back(sp);
        }
      }
      return;
    }
    if (primary.empty()) return;
    if (check_same_dir && !same_canonical_file_path(normalized_parent_dir(primary), repo_dir)) return;
    ensure_dir_scanned();
    for (const auto& ent : dir_entries) {
      if (entry_contains_path(ent, primary) && !ent.shard_paths.empty()) {
        for (const auto& sp : ent.shard_paths) required_files.push_back(sp);
        return;
      }
    }
    required_files.push_back(primary);
  };

  append_model_files(bundle.main_path, bundle.shard_paths, /*check_same_dir=*/false);
  if (is_fitq) {
    if (require_fitq_tokenizer || fs::is_regular_file(tok_p, ec)) {
      required_files.push_back(tok_p);
    }
    // R18 P1-1: Also check EVERY optional FITQ companion config JSON actually read by `bind_dense_fitq()`
    // (`config.json`, `tokenizer_config.json`, `generation_config.json`) when present on disk!
    for (const char* cfg_name : {"config.json", "tokenizer_config.json", "generation_config.json"}) {
      const fs::path cp = repo_dir / cfg_name;
      if (fs::is_regular_file(cp, ec)) {
        required_files.push_back(cp);
      }
    }
  }
  append_model_files(bundle.drafter_path, bundle.drafter_shard_paths, only_same_dir_companions);
  append_model_files(bundle.mmproj_path, bundle.mmproj_shard_paths, only_same_dir_companions);

  std::set<std::string> seen_checked;
  std::string common_commit_sha;
  std::string missing_prov_file;
  for (const auto& fp : required_files) {
    const std::string fp_key = vx::platform::path_to_utf8(fp);
    if (!seen_checked.insert(fp_key).second) continue;
    if (!fs::is_regular_file(fp, ec)) {
      if (!requested_rev.empty()) {
        vx::fail("axd pull: offline cached file '{}' is missing for requested revision '@{}'",
                 vx::platform::path_to_utf8(fp), requested_rev);
      }
      vx::fail("axd pull: cached file '{}' is missing in '{}'; re-pull to restore bundle",
               vx::platform::path_to_utf8(fp), vx::platform::path_to_utf8(repo_dir));
    }
    const uint64_t fsz = fs::file_size(fp, ec);
    auto read_rev_file = [&](const char* suffix) -> std::string {
      fs::path mp = fp;
      mp += suffix;
      std::error_code rec;
      if (!fs::is_regular_file(mp, rec)) return {};
      std::ifstream f(mp);
      std::string line;
      std::getline(f, line);
      return trim_ws(line);
    };
    const std::string axd_tok = read_rev_file(".axd_rev");
    const std::string vx_tok = axd_tok.empty() ? read_rev_file(".vx_rev") : std::string();
    const std::string& tok = !axd_tok.empty() ? axd_tok : vx_tok;
    const std::string f_sha = extract_sidecar_commit_sha(tok, fsz);

    if (!requested_rev.empty()) {
      if (!sidecar_matches_requested_rev(tok, fsz, requested_rev)) {
        vx::fail("axd pull: offline cache in '{}' does not match requested revision '@{}' (file '{}' provenance mismatch or missing)",
                 vx::platform::path_to_utf8(repo_dir), requested_rev, vx::platform::path_to_utf8(fp.filename()));
      }
      if (f_sha.empty()) {
        vx::fail("axd pull: offline cache file '{}' in '{}' lacks valid commit SHA provenance",
                 vx::platform::path_to_utf8(fp.filename()), vx::platform::path_to_utf8(repo_dir));
      }
    } else {
      if (!tok.empty() && f_sha.empty()) {
        vx::fail("axd: cached file '{}' in '{}' has stale or invalid provenance; re-pull to restore a consistent bundle",
                 vx::platform::path_to_utf8(fp.filename()), vx::platform::path_to_utf8(repo_dir));
      }
      if (f_sha.empty()) {
        if (missing_prov_file.empty()) missing_prov_file = vx::platform::path_to_utf8(fp.filename());
        continue;
      }
    }

    if (common_commit_sha.empty()) {
      common_commit_sha = f_sha;
    } else if (f_sha != common_commit_sha) {
      if (!requested_rev.empty()) {
        vx::fail("axd pull: offline cache in '{}' mixes files from different commits '{}' and '{}' for '@{}' (file '{}'); re-pull to restore a consistent bundle",
                 vx::platform::path_to_utf8(repo_dir), common_commit_sha, f_sha, requested_rev,
                 vx::platform::path_to_utf8(fp.filename()));
      }
      vx::fail("axd: managed cache in '{}' mixes files from different commits '{}' and '{}' (file '{}'); re-pull to restore a consistent bundle",
               vx::platform::path_to_utf8(repo_dir), common_commit_sha, f_sha,
               vx::platform::path_to_utf8(fp.filename()));
    }
  }

  if (requested_rev.empty() && !common_commit_sha.empty() && !missing_prov_file.empty()) {
    vx::fail("axd: managed cache file '{}' in '{}' is missing commit provenance while sibling bundle files are pinned to '{}'; re-pull to restore a consistent bundle",
             missing_prov_file, vx::platform::path_to_utf8(repo_dir), common_commit_sha);
  }
}

}  // namespace

void validate_offline_cached_revision(const std::filesystem::path& repo_dir,
                                      const DiscoveredBundle& bundle,
                                      std::string_view requested_rev) {
  validate_cache_bundle_provenance_impl(repo_dir, bundle, requested_rev,
                                        /*require_fitq_tokenizer=*/true,
                                        /*only_same_dir_companions=*/false);
}

DiscoveredBundle discover_and_validate_offline_bundle(const std::filesystem::path& repo_dir,
                                                      std::string_view preferred_filter,
                                                      std::string_view requested_rev,
                                                      bool auto_drafter,
                                                      bool auto_vision) {
  DiscoveredBundle cached = discover_model_bundle(repo_dir, 0, preferred_filter, auto_drafter, auto_vision);
  validate_offline_cached_revision(repo_dir, cached, requested_rev);
  return cached;
}

void validate_managed_cache_bundle_consistency(const DiscoveredBundle& bundle,
                                               bool require_fitq_tokenizer) {
  if (bundle.main_path.empty()) return;
  // R19 P1-1: Normalize bare relative filenames (`model.fitq`) to `.` so `parent_path().empty()` never skips checks!
  const fs::path repo_dir = normalized_parent_dir(bundle.main_path);
  validate_cache_bundle_provenance_impl(repo_dir, bundle, /*requested_rev=*/"",
                                        require_fitq_tokenizer,
                                        /*only_same_dir_companions=*/true);
}

FitqStaleConfigAudit audit_stale_fitq_configs(const std::filesystem::path& repo_dir,
                                              const std::vector<std::string>& selected_remote_names,
                                              std::string_view target_commit_sha) {
  FitqStaleConfigAudit out;
  std::error_code ec;
  if (repo_dir.empty() || !fs::is_directory(repo_dir, ec)) return out;
  std::set<std::string> sel_low;
  for (const auto& fn : selected_remote_names) sel_low.insert(to_lower_ascii(fn));
  const std::string target_sha_low = to_lower_ascii(target_commit_sha);

  for (const char* cfg_name : {"config.json", "tokenizer_config.json", "generation_config.json"}) {
    if (sel_low.count(cfg_name) > 0) continue;
    std::error_code cec;
    const fs::path cp = repo_dir / cfg_name;
    if (!fs::is_regular_file(cp, cec)) continue;

    // R19 P0-1 & R20 P2-1: NEVER classify a local FITQ config JSON as auto-deletable unless a `.axd_rev`/`.vx_rev`
    // sidecar proves it is an unmodified artifact of a previous pull: valid 40-hex commit SHA (`!= target`),
    // explicit non-zero recorded byte size matching `fsz`, AND exact cryptographic content digest match
    // (64-hex SHA-256 or 40-hex Git blob SHA-1). Preserve all user-authored or user-modified configs!
    const uint64_t fsz = fs::file_size(cp, cec);
    const std::string tok = read_rev_sidecar_first_line(cp);
    const uint64_t rec_sz = (!cec && !tok.empty()) ? extract_sidecar_recorded_size(tok) : 0;
    const std::string f_sha = (!cec && !tok.empty()) ? extract_sidecar_commit_sha(tok, fsz) : std::string();
    bool confirmed_pull_managed =
        !cec && fsz > 0 && rec_sz > 0 && rec_sz == fsz && !f_sha.empty() && is_hex_str_of_len_local(f_sha, 40);
    if (confirmed_pull_managed && !target_sha_low.empty() && f_sha == target_sha_low) {
      // Sidecar claims the target revision itself even though remote tree does not contain this file -> do not auto-delete.
      confirmed_pull_managed = false;
    }
    if (confirmed_pull_managed) {
      const std::string cid = extract_sidecar_content_id(tok);
      if (is_hex_str_of_len_local(cid, 64)) {
        try {
          if (sha256_file_hex(cp) != cid) confirmed_pull_managed = false;
        } catch (const std::exception&) {
          confirmed_pull_managed = false;
        }
      } else if (is_hex_str_of_len_local(cid, 40)) {
        try {
          if (git_blob_sha1_file_hex(cp) != cid) confirmed_pull_managed = false;
        } catch (const std::exception&) {
          confirmed_pull_managed = false;
        }
      } else {
        // Sidecar lacks a verifiable 40-hex Git blob OID or 64-hex SHA-256 digest -> NEVER auto-delete!
        confirmed_pull_managed = false;
      }
    }
    if (confirmed_pull_managed) {
      out.managed_stale.push_back(cp);
    } else {
      out.unmanaged_conflicts.push_back(cp);
    }
  }
  return out;
}

std::vector<std::string> select_remote_weight_filenames(
    const std::vector<std::string>& all_weight_names,
    std::string_view filter,
    bool auto_drafter,
    bool auto_vision,
    std::string_view repo_id,
    std::vector<std::string>* out_filter_matched,
    std::vector<std::string>* out_ambiguous_vision_cands) {
  if (out_filter_matched) out_filter_matched->clear();
  if (out_ambiguous_vision_cands) out_ambiguous_vision_cands->clear();

  // R20 P1-2 & P1-3 + R21 P1-1: Separate filename policies cleanly:
  // 1. `.fitq` is ALWAYS a MainModel (matches `classify_gguf_role()`) — never classified as a companion.
  // 2. Definite companions (`mmproj`, `projector`, `vision_encoder`/`vision-encoder`, `vision_tower`/
  //    `vision-tower`, `dflash`, `drafter`) are auto-included when enabled and excluded when disabled.
  // 3. Ambiguous `"vision"` GGUF candidates (neither direct filter matches nor definite vision cues, e.g.,
  //    both `gemma4-instruct-vision-f16.gguf` and `Llama-3.2-11B-Vision-Instruct-Q8_0.gguf`) are recorded in
  //    `out_ambiguous_vision_cands` so `filter_ambiguous_vision_candidates()` verifies their GGUF header
  //    BEFORE downloading or refreshing `.axd_rev`!
  struct RemoteRoleHints {
    bool active_drafter_cand = false;
    bool active_vision_cand = false;
    bool definite_drafter_comp = false;
    bool definite_vision_comp = false;
  };
  auto classify_remote_hints = [](std::string_view fname) -> RemoteRoleHints {
    RemoteRoleHints h{};
    const std::string low = to_lower_ascii(fname);
    if (low.ends_with(".fitq")) {
      return h;  // `.fitq` is always MainModel.
    }
    const bool is_main_dflash_preset =
        (low.find("win16g-dflash") != std::string::npos || low.find("win12g-dflash") != std::string::npos ||
         low.find("win16g_dflash") != std::string::npos || low.find("win12g_dflash") != std::string::npos);
    const bool has_drafter_cue =
        (!is_main_dflash_preset &&
         (low.find("dflash") != std::string::npos || low.find("drafter") != std::string::npos));
    h.active_drafter_cand = has_drafter_cue;
    h.definite_drafter_comp = has_drafter_cue;

    const bool has_definite_vision_cue =
        (low.find("mmproj") != std::string::npos || low.find("projector") != std::string::npos ||
         low.find("vision_encoder") != std::string::npos || low.find("vision-encoder") != std::string::npos ||
         low.find("vision_tower") != std::string::npos || low.find("vision-tower") != std::string::npos);
    h.definite_vision_comp = has_definite_vision_cue;
    h.active_vision_cand = has_definite_vision_cue || (low.find("vision") != std::string::npos);
    return h;
  };

  std::vector<std::string> initial_sel_names;
  if (!filter.empty()) {
    const SplitNameInfo fsi = parse_split_gguf_name(std::string(filter));
    const std::string fl = to_lower_ascii(filter);
    const std::string fstem_low = to_lower_ascii(fsi.base_stem);
    std::string avail_files;
    std::vector<std::string> matched_enabled;
    std::vector<std::string> matched_disabled;
    std::vector<std::string> auto_comps;
    std::vector<std::string> ambig_vis;
    for (const auto& fn : all_weight_names) {
      if (!avail_files.empty()) avail_files += ", ";
      avail_files += fn;
      const std::string low = to_lower_ascii(fn);
      bool matches_filter = false;
      if (fsi.is_split) {
        const SplitNameInfo rsi = parse_split_gguf_name(fn);
        matches_filter = rsi.is_split && to_lower_ascii(rsi.base_stem) == fstem_low &&
                         rsi.shard_total == fsi.shard_total;
      } else {
        matches_filter = (low.find(fl) != std::string::npos);
      }
      const RemoteRoleHints h = classify_remote_hints(fn);
      const bool disabled_comp = (!auto_drafter && h.definite_drafter_comp) || (!auto_vision && h.definite_vision_comp);
      const bool enabled_comp =
          !disabled_comp && ((auto_drafter && h.active_drafter_cand) || (auto_vision && h.active_vision_cand));
      if (matches_filter) {
        if (disabled_comp) matched_disabled.push_back(fn);
        else matched_enabled.push_back(fn);
      } else if (enabled_comp) {
        auto_comps.push_back(fn);
        if (auto_vision && h.active_vision_cand && !h.definite_vision_comp &&
            !(auto_drafter && h.definite_drafter_comp)) {
          ambig_vis.push_back(fn);
        }
      }
    }
    // R20 P2-2: Never pull definitely-disabled companions back in when filter matched only disabled companions!
    if (matched_enabled.empty()) {
      if (!matched_disabled.empty()) {
        std::string dis_list;
        for (const auto& d : matched_disabled) {
          if (!dis_list.empty()) dis_list += ", ";
          dis_list += d;
        }
        vx::fail("axd pull: ':{}' in '{}' only matched disabled companion file(s) ({}); "
                 "remove --no-vision/--no-drafter or select a main model",
                 filter, repo_id, dis_list);
      }
      vx::fail("axd pull: no GGUF / FITQ file matching ':{}' in '{}' (available: {})",
               filter, repo_id, avail_files.empty() ? "none" : avail_files);
    }
    initial_sel_names = matched_enabled;
    if (out_filter_matched) *out_filter_matched = matched_enabled;
    if (out_ambiguous_vision_cands) *out_ambiguous_vision_cands = std::move(ambig_vis);
    for (const auto& c : auto_comps) initial_sel_names.push_back(c);
  } else {
    for (const auto& fn : all_weight_names) {
      const RemoteRoleHints h = classify_remote_hints(fn);
      const bool disabled_comp = (!auto_drafter && h.definite_drafter_comp) || (!auto_vision && h.definite_vision_comp);
      if (!disabled_comp) initial_sel_names.push_back(fn);
    }
    if (initial_sel_names.empty()) {
      vx::fail("axd pull: repository '{}' contains no enabled main GGUF / FITQ files "
               "(all candidate files are disabled companions)",
               repo_id);
    }
  }
  return initial_sel_names;
}

std::vector<std::string> filter_ambiguous_vision_candidates(
    const std::vector<std::string>& expanded_names,
    const std::vector<std::string>& filter_matched_names,
    const std::vector<std::string>& ambiguous_vision_cands,
    const std::filesystem::path& repo_dir,
    const std::function<GgufRole(std::string_view filename)>& remote_role_probe,
    const std::unordered_map<std::string, uint64_t>* remote_sizes) {
  if (ambiguous_vision_cands.empty()) return expanded_names;

  std::set<std::string> direct_set(filter_matched_names.begin(), filter_matched_names.end());
  std::set<std::pair<std::string, int>> direct_split_groups;
  for (const auto& fn : direct_set) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) direct_split_groups.insert({si.base_stem, si.shard_total});
  }
  for (const auto& fn : expanded_names) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split && direct_split_groups.count({si.base_stem, si.shard_total}) > 0) {
      direct_set.insert(fn);
    }
  }

  std::set<std::string> ambig_set;
  std::set<std::pair<std::string, int>> ambig_split_groups;
  for (const auto& fn : ambiguous_vision_cands) {
    if (direct_set.count(fn) > 0) continue;
    ambig_set.insert(fn);
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) ambig_split_groups.insert({si.base_stem, si.shard_total});
  }
  std::map<std::pair<std::string, int>, std::string> split_shard1;
  for (const auto& fn : expanded_names) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (!si.is_split) continue;
    const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
    if (ambig_split_groups.count(gk) > 0 && direct_set.count(fn) == 0) {
      ambig_set.insert(fn);
      if (si.shard_no == 1) split_shard1[gk] = fn;
    }
  }
  if (ambig_set.empty()) return expanded_names;

  std::unordered_map<std::string, GgufRole> probed_role;
  auto resolve_role = [&](const std::string& probe_fn) -> GgufRole {
    if (const auto it = probed_role.find(probe_fn); it != probed_role.end()) return it->second;
    GgufRole local_role = GgufRole::Unknown;
    uint64_t local_sz = 0;
    if (!repo_dir.empty()) {
      std::error_code lec;
      const fs::path lp = repo_dir / vx::platform::utf8_path(probe_fn);
      if (fs::is_regular_file(lp, lec) && !lec) {
        local_sz = fs::file_size(lp, lec);
        if (!lec && local_sz > 0) {
          local_role = classify_gguf_role_from_file_header(lp);
        }
      }
    }
    uint64_t expected_sz = 0;
    if (remote_sizes) {
      if (const auto sit = remote_sizes->find(probe_fn); sit != remote_sizes->end()) expected_sz = sit->second;
    }
    GgufRole resolved = GgufRole::Unknown;
    if (local_role != GgufRole::Unknown && (expected_sz == 0 || local_sz == expected_sz)) {
      resolved = local_role;
    } else if (remote_role_probe) {
      resolved = remote_role_probe(probe_fn);
      if (resolved == GgufRole::Unknown && local_role != GgufRole::Unknown) {
        resolved = local_role;
      }
    } else {
      resolved = local_role;
    }
    probed_role[probe_fn] = resolved;
    return resolved;
  };

  std::vector<std::string> out;
  out.reserve(expanded_names.size());
  for (const auto& fn : expanded_names) {
    if (ambig_set.count(fn) == 0 || direct_set.count(fn) > 0) {
      out.push_back(fn);
      continue;
    }
    std::string probe_fn = fn;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) {
      const auto it = split_shard1.find({si.base_stem, si.shard_total});
      if (it != split_shard1.end()) probe_fn = it->second;
    }
    const GgufRole role = resolve_role(probe_fn);
    // Drop any ambiguous candidate whose GGUF header confirms it is NOT a VisionMmproj (e.g. another
    // quantization MainModel like `Llama-3.2-11B-Vision-Instruct-Q8_0.gguf`) so it is NEVER downloaded
    // and its cached `.axd_rev` is NEVER touched! Keep `VisionMmproj` (and `Unknown` for post-stage check).
    if (role == GgufRole::VisionMmproj || role == GgufRole::Unknown) {
      out.push_back(fn);
    }
  }
  return out;
}

RemoteWeightPullPlan plan_remote_weight_pull(
    const std::vector<std::string>& all_weight_names,
    std::string_view filter,
    bool auto_drafter,
    bool auto_vision,
    std::string_view repo_id,
    const std::filesystem::path& repo_dir,
    const std::function<GgufRole(std::string_view filename)>& remote_role_probe,
    const std::unordered_map<std::string, uint64_t>* remote_sizes) {
  RemoteWeightPullPlan plan{};
  std::vector<std::string> matched_vec;
  std::vector<std::string> ambig_vision_vec;
  const std::vector<std::string> initial_sel_names = select_remote_weight_filenames(
      all_weight_names, filter, auto_drafter, auto_vision, repo_id, &matched_vec, &ambig_vision_vec);

  // R22 P0-1: Expand direct `:filter` split-GGUF shard groups from `all_weight_names` FIRST so
  // sibling shards of a partially matched split model (e.g. `:Q4_K_M-00001` -> shard 1 + shard 2)
  // share the EXACT SAME expanded direct-matched set across pre-filtering, header verification,
  // and post-stage pruning (and can NEVER leak into `remaining_ambig_names`!).
  std::set<std::string> direct_set(matched_vec.begin(), matched_vec.end());
  if (!direct_set.empty()) {
    std::set<std::pair<std::string, int>> direct_split_groups;
    for (const auto& fn : direct_set) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      if (si.is_split) direct_split_groups.insert({si.base_stem, si.shard_total});
    }
    if (!direct_split_groups.empty()) {
      for (const auto& fn : all_weight_names) {
        const SplitNameInfo si = parse_split_gguf_name(fn);
        if (si.is_split && direct_split_groups.count({si.base_stem, si.shard_total}) > 0) {
          direct_set.insert(fn);
        }
      }
    }
  }
  plan.direct_matched_names.assign(direct_set.begin(), direct_set.end());

  std::vector<std::string> non_direct_ambig;
  non_direct_ambig.reserve(ambig_vision_vec.size());
  for (const auto& fn : ambig_vision_vec) {
    if (direct_set.count(fn) == 0) non_direct_ambig.push_back(fn);
  }

  // R22 P2: Filter ambiguous heuristic `vision` candidates (dropping unselected MainModel quantizations)
  // BEFORE running `expand_and_validate_split_selection()`, so an incomplete unselected remote quantization
  // (e.g. broken Q8 split) cannot block pulling a healthy `:Q4_K_M` model!
  const std::vector<std::string> filtered_initial_names = filter_ambiguous_vision_candidates(
      initial_sel_names, plan.direct_matched_names, non_direct_ambig, repo_dir, remote_role_probe, remote_sizes);

  plan.selected_names = expand_and_validate_split_selection(all_weight_names, filtered_initial_names);

  if (!non_direct_ambig.empty()) {
    std::set<std::string> ambig_input_set(non_direct_ambig.begin(), non_direct_ambig.end());
    std::set<std::pair<std::string, int>> ambig_split_groups;
    for (const auto& fn : non_direct_ambig) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      if (si.is_split) ambig_split_groups.insert({si.base_stem, si.shard_total});
    }
    for (const auto& fn : plan.selected_names) {
      if (direct_set.count(fn) > 0) continue;
      const SplitNameInfo si = parse_split_gguf_name(fn);
      const bool is_ambig = ambig_input_set.count(fn) > 0 ||
                            (si.is_split && ambig_split_groups.count({si.base_stem, si.shard_total}) > 0);
      if (is_ambig) plan.remaining_ambig_names.push_back(fn);
    }
  }
  return plan;
}

void prune_non_vision_ambiguous_staged(
    const std::filesystem::path& repo_dir,
    const std::vector<std::string>& ambiguous_remaining_names,
    const std::unordered_map<std::string, std::filesystem::path>& staged_or_live_path,
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& staged_swaps,
    std::vector<std::filesystem::path>& staged_removals,
    std::vector<std::filesystem::path>& temp_meta_files,
    std::vector<std::filesystem::path>& verified_selected_paths) {
  if (ambiguous_remaining_names.empty()) return;

  std::map<std::pair<std::string, int>, std::string> split_shard1;
  for (const auto& [fn, path] : staged_or_live_path) {
    (void)path;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split && si.shard_no == 1) split_shard1[{si.base_stem, si.shard_total}] = fn;
  }
  for (const auto& fn : ambiguous_remaining_names) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split && si.shard_no == 1) split_shard1[{si.base_stem, si.shard_total}] = fn;
  }

  std::unordered_map<std::string, GgufRole> checked_role;
  std::set<std::string> drop_names;
  for (const auto& fn : ambiguous_remaining_names) {
    std::string probe_fn = fn;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) {
      if (const auto sit = split_shard1.find({si.base_stem, si.shard_total}); sit != split_shard1.end()) {
        probe_fn = sit->second;
      }
    }
    GgufRole role = GgufRole::Unknown;
    if (const auto cit = checked_role.find(probe_fn); cit != checked_role.end()) {
      role = cit->second;
    } else {
      if (const auto pit = staged_or_live_path.find(probe_fn); pit != staged_or_live_path.end()) {
        role = classify_gguf_role_from_file_header(pit->second);
      }
      checked_role[probe_fn] = role;
    }
    if (role != GgufRole::VisionMmproj) {
      drop_names.insert(fn);
    }
  }
  if (drop_names.empty()) return;

  auto matches_any_target = [](const fs::path& p, const std::vector<fs::path>& targets) -> bool {
    for (const auto& t : targets) {
      if (same_canonical_file_path(p, t)) return true;
    }
    return false;
  };

  std::vector<fs::path> drop_dsts;
  std::vector<fs::path> drop_provs;
  std::vector<fs::path> drop_metas;
  for (const auto& fn : drop_names) {
    drop_dsts.push_back(repo_dir / vx::platform::utf8_path(fn));
    drop_provs.push_back(repo_dir / vx::platform::utf8_path(fn + ".axd_rev"));
    drop_metas.push_back(repo_dir / vx::platform::utf8_path(fn + ".axd_dl.meta"));
  }

  std::error_code rec;
  staged_swaps.erase(
      std::remove_if(staged_swaps.begin(), staged_swaps.end(),
                     [&](const std::pair<fs::path, fs::path>& sw) {
                       if (matches_any_target(sw.second, drop_dsts) ||
                           matches_any_target(sw.second, drop_provs)) {
                         fs::remove(sw.first, rec);
                         return true;
                       }
                       return false;
                     }),
      staged_swaps.end());
  staged_removals.erase(
      std::remove_if(staged_removals.begin(), staged_removals.end(),
                     [&](const fs::path& p) {
                       return matches_any_target(p, drop_dsts) || matches_any_target(p, drop_provs);
                     }),
      staged_removals.end());
  temp_meta_files.erase(
      std::remove_if(temp_meta_files.begin(), temp_meta_files.end(),
                     [&](const fs::path& p) {
                       if (matches_any_target(p, drop_metas)) {
                         fs::remove(p, rec);
                         return true;
                       }
                       return false;
                     }),
      temp_meta_files.end());
  verified_selected_paths.erase(
      std::remove_if(verified_selected_paths.begin(), verified_selected_paths.end(),
                     [&](const fs::path& p) { return matches_any_target(p, drop_dsts); }),
      verified_selected_paths.end());
}

std::string resolve_router_primary_model_id(const std::vector<DiscoveredBundle>& catalog,
                                            const DiscoveredBundle& primary_bundle,
                                            std::string_view explicit_alias,
                                            bool* out_already_in_catalog) {
  if (out_already_in_catalog) *out_already_in_catalog = false;
  // Step 1: Match by OS canonical file path FIRST so `--models-dir` entries keep their catalog ID (e.g. `b/m`).
  for (size_t i = 0; i < catalog.size(); ++i) {
    if (same_canonical_file_path(catalog[i].main_path, primary_bundle.main_path)) {
      if (out_already_in_catalog) *out_already_in_catalog = true;
      if (explicit_alias.empty()) {
        return catalog[i].id;
      }
      for (size_t j = 0; j < catalog.size(); ++j) {
        if (j != i && catalog[j].id == explicit_alias) {
          vx::fail("axd serve: --alias '{}' conflicts with catalog model '{}' ('{}')",
                   explicit_alias, catalog[j].id, vx::platform::path_to_utf8(catalog[j].main_path));
        }
      }
      return std::string(explicit_alias);
    }
  }
  // Step 2: Primary model is outside `--models-dir` — NEVER silently overwrite a different catalog model's ID!
  const std::string desired_id = !explicit_alias.empty() ? std::string(explicit_alias) : primary_bundle.id;
  for (const auto& c : catalog) {
    if (c.id == desired_id) {
      vx::fail("axd serve: default model ID '{}' ('{}') conflicts with catalog model '{}' ('{}'); "
               "pass --alias <unique-name> to disambiguate",
               desired_id, vx::platform::path_to_utf8(primary_bundle.main_path),
               c.id, vx::platform::path_to_utf8(c.main_path));
    }
  }
  return desired_id;
}

namespace {

bool is_hex_str_of_len(std::string_view s, size_t expected_len) {
  if (s.size() != expected_len) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
  }
  return true;
}

DiscoveredBundle discover_model_bundle_from_paths(const fs::path& dir,
                                                  const std::vector<fs::path>& verified_paths,
                                                  std::string_view preferred_filter,
                                                  bool auto_drafter = true,
                                                  bool auto_vision = true) {
  // Build candidates directly from the exact verified file paths (never re-enumerating unrelated stale shards
  // and avoiding Windows case-preserving directory enumeration vs remote case mismatches!).
  const auto entries = scan_model_entries_from_paths(verified_paths);
  const ScannedModelEntry* main_e = pick_best_main_model(entries, 0, preferred_filter);
  if (!main_e) {
    if (!preferred_filter.empty()) {
      vx::fail("No runnable MainModel GGUF / FITQ matching ':{}' found in '{}'",
               preferred_filter, vx::platform::path_to_utf8(dir));
    }
    vx::fail("No runnable MainModel GGUF / FITQ found in '{}'", vx::platform::path_to_utf8(dir));
  }
  const ScannedModelEntry* dr = auto_drafter ? pick_best_drafter(entries, *main_e, 0) : nullptr;
  const ScannedModelEntry* vi = auto_vision ? pick_best_vision(entries, *main_e) : nullptr;

  DiscoveredBundle b;
  b.id = main_e->base_name;
  b.display_name = main_e->base_name;
  b.main_path = main_e->path;
  b.shard_paths = main_e->shard_paths.empty() ? std::vector<fs::path>{main_e->path} : main_e->shard_paths;
  b.main_bytes = main_e->total_bytes;
  b.num_shards = main_e->num_shards;
  b.family = main_e->arch;
  b.quant_hint = main_e->quant_hint;
  b.source_dir = vx::platform::path_to_utf8(dir);
  if (dr) {
    b.drafter_path = dr->path;
    b.drafter_shard_paths = dr->shard_paths.empty() ? std::vector<fs::path>{dr->path} : dr->shard_paths;
    b.drafter_bytes = dr->total_bytes;
  }
  if (vi) {
    b.mmproj_path = vi->path;
    b.mmproj_shard_paths = vi->shard_paths.empty() ? std::vector<fs::path>{vi->path} : vi->shard_paths;
    b.mmproj_bytes = vi->total_bytes;
  }
  return b;
}

}  // namespace

std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename) {
  if (!verify_enabled) return {};
  const std::string s_hex = is_hex_str_of_len(sha256sums_hex, 64) ? to_lower_ascii(sha256sums_hex) : std::string();
  const std::string l_hex = is_hex_str_of_len(lfs_oid_hex, 64) ? to_lower_ascii(lfs_oid_hex) : std::string();
  if (!s_hex.empty() && !l_hex.empty() && s_hex != l_hex) {
    vx::fail("axd pull: checksum conflict for '{}' (SHA256SUMS.txt={} != HuggingFace LFS OID={}); refusing mixed revision",
             filename, s_hex, l_hex);
  }
  return !s_hex.empty() ? s_hex : l_hex;
}

void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename) {
  if (!is_hex_str_of_len(expected_sha_hex, 64) && trim_ws(provenance_token).empty()) {
    vx::fail("axd pull: refusing to install '{}' without a verifiable 64-hex SHA-256 checksum or immutable HuggingFace commit revision",
             filename);
  }
}

SidecarRefreshStatus refresh_cached_sidecars_under_lock(
    const std::filesystem::path& repo_dir,
    const std::function<bool()>& recheck_all_valid_under_lock,
    const std::function<std::vector<std::pair<std::string, std::string>>()>& collect_sidecar_updates,
    const std::function<void()>& before_lock_hook) {
  if (before_lock_hook) before_lock_hook();
  std::optional<RepoPullLock> prov_lock;
  try {
    prov_lock.emplace(repo_dir);
  } catch (const std::exception&) {
    return SidecarRefreshStatus::ReadOnlySkipped;
  }
  // R4 P1-7: Re-validate EVERY live file AFTER acquiring `RepoPullLock` so a concurrent `pull @B`
  // replacing files while waiting for the lock can NEVER get commit A's sidecar stamped onto file B!
  try {
    if (recheck_all_valid_under_lock && !recheck_all_valid_under_lock()) {
      return SidecarRefreshStatus::StaleAfterLock;
    }
  } catch (const std::exception&) {
    return SidecarRefreshStatus::StaleAfterLock;
  }
  std::vector<std::pair<fs::path, fs::path>> prov_swaps;
  try {
    const auto updates = collect_sidecar_updates ? collect_sidecar_updates()
                                                 : std::vector<std::pair<std::string, std::string>>{};
    for (const auto& [local_name, content] : updates) {
      const fs::path prov_dst = repo_dir / vx::platform::utf8_path(local_name + ".axd_rev");
      const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(local_name + ".axd_rev.axd_dl");
      std::ofstream out(prov_tmp, std::ios::binary | std::ios::trunc);
      if (out) {
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        out.flush();
      }
      if (!out) {
        std::error_code rec;
        fs::remove(prov_tmp, rec);
        vx::fail("axd pull: failed writing staged provenance sidecar '{}'", vx::platform::path_to_utf8(prov_tmp));
      }
      prov_swaps.emplace_back(prov_tmp, prov_dst);
    }
    if (!prov_swaps.empty()) {
      commit_staged_files_atomic(prov_swaps);
    }
    return SidecarRefreshStatus::Committed;
  } catch (const std::exception&) {
    for (const auto& [tmp_p, dst_p] : prov_swaps) {
      (void)dst_p;
      std::error_code rec;
      fs::remove(tmp_p, rec);
    }
    return SidecarRefreshStatus::ReadOnlySkipped;
  }
}

DiscoveredBundle pull_hf_model(const HfRepoSpec& spec, const PullOptions& opts) {
  if (!spec.valid) vx::fail("pull_hf_model: invalid HuggingFace repo spec");
  const fs::path cache_root = opts.cache_dir.empty() ? default_axd_cache_dir() : opts.cache_dir;
  const fs::path repo_dir = cache_root / vx::platform::utf8_path(spec.cache_slug());
  std::error_code ec;

  // Defer directory creation and write-lock acquisition until cache mutation is actually needed so
  // read-only mounted caches work cleanly for both offline fallback and already-complete online pulls!
  std::string token = opts.hf_token;
  if (token.empty()) token = getenv_str("HF_TOKEN");
  if (token.empty()) token = getenv_str("HUGGING_FACE_HUB_TOKEN");
  const std::string auth_cfg = build_curl_auth_stdin(token);

  auto run_hf_get = [&](const std::string& url, std::string& out_body) -> int {
    std::vector<std::string> args = {"-fsSL", "--retry", "3", "--connect-timeout", "15", "-A", "AmpereXceed-Dense/0.8.1"};
    if (!auth_cfg.empty()) {
      args.push_back("-K");
      args.push_back("-");
    }
    args.push_back(url);
    out_body.clear();
    return run_curl_process(args, auth_cfg, &out_body, /*inherit_stderr=*/false);
  };

  auto run_hf_range_peek = [&](const std::string& url, size_t max_bytes, std::string& out_body) -> bool {
    const std::string range_arg = "0-" + std::to_string(max_bytes > 0 ? max_bytes - 1 : 0);
    std::vector<std::string> args = {"-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "20",
                                     "-r", range_arg, "-A", "AmpereXceed-Dense/0.8.1"};
    if (!auth_cfg.empty()) {
      args.push_back("-K");
      args.push_back("-");
    }
    args.push_back(url);
    out_body.clear();
    const int prc = run_curl_process(args, auth_cfg, &out_body, /*inherit_stderr=*/false, max_bytes);
    return !out_body.empty() && (prc == 0 || out_body.size() >= max_bytes);
  };

  auto try_offline_fallback = [&](std::string_view effective_rev) -> std::pair<bool, DiscoveredBundle> {
    if (!fs::is_directory(repo_dir, ec)) return {false, {}};
    const auto existing = scan_model_entries_in_dir(repo_dir);
    if (existing.empty()) return {false, {}};
    DiscoveredBundle cached = discover_and_validate_offline_bundle(
        repo_dir, spec.filter, effective_rev, opts.auto_drafter, opts.auto_vision);
    if (!opts.quiet) {
      std::fprintf(stderr, "[HUB] Offline fallback: using cached bundle in '%s'%s%s\n",
                   vx::platform::path_to_utf8(repo_dir).c_str(),
                   effective_rev.empty() ? "" : " @",
                   std::string(effective_rev).c_str());
    }
    return {true, std::move(cached)};
  };

  // Pin an immutable Git commit SHA (`revision`) before listing or fetching ANY shard so all shards of a
  // split model come from the EXACT same immutable revision and cannot mix across concurrent upstream pushes!
  // Honor explicit `@revision` / `@tag` via `/api/models/<repo>/revision/<rev>` and NEVER silently fall back to `main`.
  std::string pinned_rev = "main";
  bool has_immutable_rev = false;
  {
    const std::string meta_url = build_hf_metadata_url(spec);
    std::string meta_json;
    const int mrc = run_hf_get(meta_url, meta_json);
    if (mrc == 0 && !meta_json.empty()) {
      try {
        const auto mobj = axd::server::JsonValue::parse(meta_json);
        if (mobj.is_object()) {
          if (const auto* sv = mobj.find("sha"); sv && sv->is_string() && is_hex_str_of_len(sv->str, 40)) {
            pinned_rev = to_lower_ascii(sv->str);
            has_immutable_rev = true;
          }
        }
      } catch (const std::exception&) {
      }
    }
    if (!spec.revision.empty() && !has_immutable_rev) {
      if (mrc != 0) {
        auto [ok_off, cached] = try_offline_fallback(spec.revision);
        if (ok_off) return cached;
      }
      vx::fail("axd pull: failed resolving requested revision '@{}' from '{}' (curl rc={})",
               spec.revision, meta_url, mrc);
    }
  }

  const std::string api_url = "https://huggingface.co/api/models/" + spec.repo_id() + "/tree/" + pinned_rev;
  std::string api_json;
  const int rc = run_hf_get(api_url, api_json);
  if (rc != 0 || api_json.empty()) {
    // Read-only safe offline fallback: if metadata already resolved an immutable commit SHA (`pinned_rev`),
    // require the entire cached bundle (including companions!) to match THAT resolved SHA!
    const std::string eff_off_rev = effective_offline_revision(spec.revision, pinned_rev, has_immutable_rev);
    auto [ok_off, cached] = try_offline_fallback(eff_off_rev);
    if (ok_off) return cached;
    vx::fail("axd pull: failed querying HuggingFace API '{}' (curl rc={}). Set HF_TOKEN for gated repos or check network.",
             api_url, rc);
  }

  const auto tree = axd::server::JsonValue::parse(api_json);
  if (!tree.is_array()) {
    vx::fail("axd pull: unexpected response from HuggingFace API '{}'", api_url);
  }

  struct RemoteFile {
    std::string rpath;
    std::string local_name;
    uint64_t size = 0;
    std::string lfs_sha256;  // Exact 64-hex SHA-256 from HF Git LFS `lfs.oid` (available even without SHA256SUMS.txt!)
    std::string git_oid;     // Fallback 40/64-hex object OID from HF tree API
    bool is_fitq = false;
    bool is_companion_meta = false;
  };
  std::vector<RemoteFile> weight_files;
  std::vector<RemoteFile> fitq_meta_files;
  bool has_fitq_weights = false;
  bool has_sha_file = false;
  RemoteFile sha_file{};

  for (const auto& item : tree.arr) {
    if (!item.is_object()) continue;
    const auto* tp = item.find("type");
    if (!tp || tp->as_string() != "file") continue;
    const auto* pp = item.find("path");
    if (!pp || !pp->is_string()) continue;
    const std::string rp = pp->str;
    if (!is_safe_remote_filename(rp) || rp.find('/') != std::string::npos) continue;

    uint64_t sz = 0;
    std::string lfs_sha;
    std::string git_oid;
    if (const auto* ov = item.find("oid"); ov && ov->is_string()) {
      git_oid = to_lower_ascii(ov->str);
    }
    if (const auto* lfs = item.find("lfs"); lfs && lfs->is_object()) {
      if (const auto* lsz = lfs->find("size"); lsz && lsz->is_number()) {
        sz = static_cast<uint64_t>(std::max<int64_t>(0, lsz->as_int64()));
      }
      if (const auto* loid = lfs->find("oid"); loid && loid->is_string() && is_hex_str_of_len(loid->str, 64)) {
        lfs_sha = to_lower_ascii(loid->str);
      }
    }
    if (sz == 0) {
      if (const auto* s = item.find("size"); s && s->is_number()) sz = static_cast<uint64_t>(std::max<int64_t>(0, s->as_int64()));
    }

    const std::string low = to_lower_ascii(rp);
    if (low == "sha256sums.txt") {
      has_sha_file = true;
      sha_file = {rp, rp, sz, lfs_sha, git_oid, false, true};
    } else if (low.ends_with(".fitq")) {
      has_fitq_weights = true;
      weight_files.push_back({rp, rp, sz, lfs_sha, git_oid, true, false});
    } else if (low.ends_with(".gguf")) {
      weight_files.push_back({rp, rp, sz, lfs_sha, git_oid, false, false});
    } else if (is_fitq_companion_filename(low)) {
      fitq_meta_files.push_back({rp, rp, sz, lfs_sha, git_oid, false, true});
    }
  }

  if (weight_files.empty()) {
    vx::fail("axd pull: repository '{}' contains no top-level .gguf or .fitq files", spec.repo_id());
  }

  // Filter `.gguf` / `.fitq` files when `:filter` is provided, then expand ANY selected split shard to its
  // complete `1..N` shard group so a partial filter (e.g. `:...-00001-of-00002.gguf`) can NEVER mix versions!
  std::vector<std::string> all_weight_names;
  all_weight_names.reserve(weight_files.size());
  std::unordered_map<std::string, RemoteFile> by_name;
  for (const auto& rf : weight_files) {
    all_weight_names.push_back(rf.local_name);
    by_name[rf.local_name] = rf;
  }

  // R21 P1-1 + R22 P0-1 & P2: Select weights, expand direct `:filter` split groups FIRST, header-verify
  // ambiguous heuristic `vision` candidates BEFORE split completeness checks or downloading/refreshing
  // `.axd_rev`, and retain ONLY genuine non-direct ambiguous candidates in `remaining_ambig_names`!
  std::unordered_map<std::string, uint64_t> remote_sizes_by_name;
  remote_sizes_by_name.reserve(weight_files.size());
  for (const auto& rf : weight_files) remote_sizes_by_name[rf.local_name] = rf.size;
  auto remote_role_probe = [&](std::string_view fname) -> GgufRole {
    const auto it = by_name.find(std::string(fname));
    if (it == by_name.end()) return GgufRole::Unknown;
    const std::string probe_url =
        "https://huggingface.co/" + spec.repo_id() + "/resolve/" + pinned_rev + "/" + it->second.rpath;
    std::string hdr_bytes;
    constexpr size_t kGgufHeaderPeekBytes = 262144;
    if (!run_hf_range_peek(probe_url, kGgufHeaderPeekBytes, hdr_bytes)) return GgufRole::Unknown;
    return classify_gguf_role_from_header_bytes(
        reinterpret_cast<const uint8_t*>(hdr_bytes.data()), hdr_bytes.size(), fname);
  };
  const RemoteWeightPullPlan pull_plan = plan_remote_weight_pull(
      all_weight_names, spec.filter, opts.auto_drafter, opts.auto_vision, spec.repo_id(),
      repo_dir, remote_role_probe, &remote_sizes_by_name);
  const std::vector<std::string>& expanded_names = pull_plan.selected_names;
  const std::set<std::string> filter_matched_names(
      pull_plan.direct_matched_names.begin(), pull_plan.direct_matched_names.end());
  const std::vector<std::string>& remaining_ambig_names = pull_plan.remaining_ambig_names;

  std::vector<RemoteFile> selected;
  selected.reserve(expanded_names.size() + fitq_meta_files.size());
  bool selected_has_fitq = false;
  for (const auto& fn : expanded_names) {
    const auto& rf = by_name.at(fn);
    if (rf.is_fitq) selected_has_fitq = true;
    selected.push_back(rf);
  }
  if (has_fitq_weights && selected_has_fitq) {
    std::vector<std::string> all_tree_names;
    all_tree_names.reserve(weight_files.size() + fitq_meta_files.size());
    std::unordered_map<std::string, RemoteFile> meta_by_name;
    for (const auto& rf : weight_files) all_tree_names.push_back(rf.local_name);
    for (const auto& mf : fitq_meta_files) {
      all_tree_names.push_back(mf.local_name);
      meta_by_name[mf.local_name] = mf;
    }
    const auto req_comps = select_fitq_required_companions(all_tree_names, true, spec.repo_id(), pinned_rev);
    for (const auto& cname : req_comps) {
      selected.push_back(meta_by_name.at(cname));
    }
  }

  // Fetch SHA256SUMS.txt from the SAME immutable revision into memory (zero disk writes for read-only caches!):
  std::string sha_text;
  std::unordered_map<std::string, std::string> expected_sha;
  if (has_sha_file) {
    const std::string sha_url = "https://huggingface.co/" + spec.repo_id() + "/resolve/" + pinned_rev + "/" + sha_file.rpath;
    const int src = run_hf_get(sha_url, sha_text);
    if (src != 0) {
      vx::fail("axd pull: failed downloading '{}' (curl rc={})", sha_url, src);
    }
    std::istringstream sf(sha_text);
    std::string line;
    while (std::getline(sf, line)) {
      const std::string t = trim_ws(line);
      if (t.size() < 66) continue;
      const std::string hex = to_lower_ascii(t.substr(0, 64));
      if (!is_hex_str_of_len(hex, 64)) continue;
      std::string fname = trim_ws(t.substr(64));
      if (!fname.empty() && fname.front() == '*') fname.erase(fname.begin());
      if (fname.starts_with("./")) fname = fname.substr(2);
      expected_sha[fname] = hex;
    }
  }

  // Resolve and cross-check expected SHA-256 across SHA256SUMS.txt and HF Git LFS `lfs.oid` UPFRONT before
  // touching any cached file — immediately failing if both sources exist and disagree on any selected file!
  std::unordered_map<std::string, std::string> resolved_sha_by_name;
  for (const auto& rf : selected) {
    const auto it = expected_sha.find(rf.local_name);
    const std::string_view sum_hex = (it != expected_sha.end()) ? std::string_view(it->second) : std::string_view();
    resolved_sha_by_name[rf.local_name] =
        resolve_verified_expected_sha(sum_hex, rf.lfs_sha256, opts.verify_sha256, rf.local_name);
  }

  auto expected_sha_for = [&](const RemoteFile& rf) -> std::string {
    const auto it = resolved_sha_by_name.find(rf.local_name);
    return (it != resolved_sha_by_name.end()) ? it->second : std::string();
  };

  auto provenance_token_for = [&](const RemoteFile& rf, const std::string& exp_sha) -> std::string {
    const std::string content_id = !exp_sha.empty() ? exp_sha : (!rf.lfs_sha256.empty() ? rf.lfs_sha256 : rf.git_oid);
    if (!has_immutable_rev || content_id.empty() || rf.size == 0) return {};
    std::string tok = pinned_rev + "|" + content_id + "|" + std::to_string(rf.size);
    if (!spec.revision.empty() && to_lower_ascii(spec.revision) != pinned_rev) {
      tok += "|";
      tok += spec.revision;
    }
    return tok;
  };

  auto read_sidecar_token = [&](const fs::path& meta_p) -> std::string {
    if (!fs::is_regular_file(meta_p, ec)) return {};
    std::ifstream mf(meta_p);
    std::string saved;
    std::getline(mf, saved);
    return trim_ws(saved);
  };

  // P1 #8 & P1 #9: Strictly READ-ONLY cache validation — NEVER mutates `.axd_rev` before acquiring
  // `RepoPullLock` or before the full bundle transaction is verified and committed!
  auto is_live_file_valid = [&](const RemoteFile& rf, bool announce) -> bool {
    const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
    if (!fs::is_regular_file(dst, ec) || rf.size == 0 || fs::file_size(dst, ec) != rf.size) return false;
    const fs::path prov_p = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev");
    const std::string exp = expected_sha_for(rf);
    if (!exp.empty()) {
      if (announce && !opts.quiet) {
        std::printf("[HUB] Verifying cached SHA-256: %s...\n", rf.local_name.c_str());
        std::fflush(stdout);
      }
      return sha256_file_hex(dst) == exp;
    }
    // No 64-hex cryptographic SHA-256 available (e.g. non-LFS file without SHA256SUMS.txt, or `--no-verify`):
    // NEVER approve a cached file by size alone — require exact provenance sidecar `(rev|oid|size[|tag])` match!
    const std::string want_prov = provenance_token_for(rf, exp);
    if (want_prov.empty()) return false;
    const std::string saved = read_sidecar_token(prov_p);
    if (saved == want_prov) return true;
    if (spec.revision.empty()) {
      // Allow previously tagged sidecar `rev|oid|size|tag` when pulling default branch matching `rev|oid|size`.
      return saved.starts_with(want_prov + "|");
    }
    return false;
  };

  auto needs_sidecar_refresh = [&](const RemoteFile& rf) -> bool {
    const std::string exp = expected_sha_for(rf);
    const std::string want_prov = provenance_token_for(rf, exp);
    if (want_prov.empty()) return false;
    const fs::path prov_p = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev");
    const std::string saved = read_sidecar_token(prov_p);
    return sidecar_needs_provenance_refresh(saved, rf.size, pinned_rev, has_immutable_rev, spec.revision);
  };

  auto check_filter_main_model = [&](const std::unordered_map<std::string, fs::path>& paths_map) -> bool {
    if (spec.filter.empty()) return true;
    for (const auto& fn : filter_matched_names) {
      const auto it = paths_map.find(fn);
      if (it == paths_map.end()) continue;
      if (classify_gguf_role(it->second) == GgufRole::MainModel) return true;
    }
    return false;
  };

  auto write_staged_text_strict = [](const fs::path& tmp_p, std::string_view content, std::string_view label) {
    std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
    if (!out) {
      vx::fail("axd pull: failed creating staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    out.close();
    if (!out) {
      std::error_code rec;
      fs::remove(tmp_p, rec);
      vx::fail("axd pull: failed writing staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
    }
  };

  std::vector<fs::path> verified_selected_paths;
  verified_selected_paths.reserve(selected.size());
  for (const auto& rf : selected) {
    if (!rf.is_companion_meta) {
      verified_selected_paths.push_back(repo_dir / vx::platform::utf8_path(rf.local_name));
    }
  }

  // R19 P0-1: Audit local FITQ config JSONs absent from remote selection:
  // - `managed_stale` (verified unmodified artifacts of a previous pull via `.axd_rev`/`.vx_rev`) may be removed atomically.
  // - `unmanaged_conflicts` (user-authored or user-modified files) are NEVER auto-deleted; abort cleanly preserving them!
  std::vector<std::string> selected_names_for_audit;
  selected_names_for_audit.reserve(selected.size());
  for (const auto& rf : selected) selected_names_for_audit.push_back(rf.local_name);

  auto check_fitq_stale_configs = [&]() -> FitqStaleConfigAudit {
    if (!selected_has_fitq || !fs::is_directory(repo_dir, ec)) return {};
    const auto aud = audit_stale_fitq_configs(
        repo_dir, selected_names_for_audit, has_immutable_rev ? std::string_view(pinned_rev) : std::string_view());
    if (!aud.unmanaged_conflicts.empty()) {
      vx::fail("axd pull: local FITQ config '{}' in '{}' is not managed by the pulled revision "
               "(user-authored or locally modified); preserving file untouched instead of deleting it. "
               "Remove/move it, or copy the bundle into a separate unmanaged local directory to customize config files.",
               vx::platform::path_to_utf8(aud.unmanaged_conflicts.front().filename()),
               vx::platform::path_to_utf8(repo_dir));
    }
    return aud;
  };

  // Read-only fast path: if every selected file is ALREADY cryptographically/provenance-verified on disk,
  // build the bundle directly from `verified_selected_paths` WITHOUT mutating anything unless a sidecar refresh
  // or pull-managed stale FITQ config removal is needed (committed atomically under `RepoPullLock`!).
  if (fs::is_directory(repo_dir, ec)) {
    const auto pre_stale_audit = check_fitq_stale_configs();
    bool all_cached = pre_stale_audit.managed_stale.empty();
    bool any_sidecar_refresh = false;
    std::unordered_map<std::string, fs::path> cached_paths;
    if (all_cached) {
      for (const auto& rf : selected) {
        if (!is_live_file_valid(rf, /*announce=*/true)) {
          all_cached = false;
          break;
        }
        if (needs_sidecar_refresh(rf)) any_sidecar_refresh = true;
        cached_paths[rf.local_name] = repo_dir / vx::platform::utf8_path(rf.local_name);
      }
    }
    if (all_cached) {
      if (!check_filter_main_model(cached_paths)) {
        vx::fail("axd pull: files matching ':{}' in '{}' do not include a main GGUF / FITQ model (header check failed)",
                 spec.filter, spec.repo_id());
      }
      if (selected_has_fitq) {
        const fs::path tok_p = repo_dir / "tokenizer.json";
        if (!fs::is_regular_file(tok_p, ec) || fs::file_size(tok_p, ec) == 0) {
          vx::fail("axd pull: FITQ bundle in '{}' is missing verified 'tokenizer.json'",
                   vx::platform::path_to_utf8(repo_dir));
        }
      }
      if (any_sidecar_refresh) {
        // R4 P1-7: Re-validate ALL live files AFTER acquiring `RepoPullLock`! If a concurrent pull
        // replaced any file while waiting for the lock, DO NOT write sidecars — fall through to
        // the normal locked download transaction!
        const SidecarRefreshStatus rstatus = refresh_cached_sidecars_under_lock(
            repo_dir,
            [&]() -> bool {
              for (const auto& rf : selected) {
                if (!is_live_file_valid(rf, /*announce=*/false)) return false;
              }
              if (!check_filter_main_model(cached_paths)) return false;
              if (selected_has_fitq) {
                std::error_code tec;
                const fs::path tok_p = repo_dir / "tokenizer.json";
                if (!fs::is_regular_file(tok_p, tec) || fs::file_size(tok_p, tec) == 0) return false;
                const auto re_aud = audit_stale_fitq_configs(
                    repo_dir, selected_names_for_audit,
                    has_immutable_rev ? std::string_view(pinned_rev) : std::string_view());
                if (!re_aud.unmanaged_conflicts.empty() || !re_aud.managed_stale.empty()) return false;
              }
              return true;
            },
            [&]() {
              std::vector<std::pair<std::string, std::string>> updates;
              for (const auto& rf : selected) {
                if (!needs_sidecar_refresh(rf)) continue;
                const std::string exp = expected_sha_for(rf);
                const std::string want_id = provenance_token_for(rf, exp);
                if (!want_id.empty()) {
                  updates.emplace_back(rf.local_name, want_id + "\n");
                }
              }
              return updates;
            });
        if (rstatus == SidecarRefreshStatus::StaleAfterLock) {
          all_cached = false;
        }
      }
      if (all_cached) {
        if (!opts.quiet) {
          for (const auto& rf : selected) {
            std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
          }
        }
        return discover_model_bundle_from_paths(repo_dir, verified_selected_paths, spec.filter,
                                                opts.auto_drafter, opts.auto_vision);
      }
    }
  }

  // Cache mutation required: ensure writable directory and acquire per-repo exclusive lock!
  fs::create_directories(repo_dir, ec);
  if (ec) {
    vx::fail("axd pull: cannot create cache directory '{}': {}", vx::platform::path_to_utf8(repo_dir), ec.message());
  }
  RepoPullLock repo_lock(repo_dir);

  auto fetch_to_temp = [&](const RemoteFile& rf, const fs::path& dl_tmp, bool allow_resume) {
    if (!allow_resume && fs::exists(dl_tmp, ec)) fs::remove(dl_tmp, ec);
    const std::string url = "https://huggingface.co/" + spec.repo_id() + "/resolve/" + pinned_rev + "/" + rf.rpath;
    if (!opts.quiet) {
      std::printf("[HUB] Downloading %s (%.2f MiB)...\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
      std::fflush(stdout);
    }
    std::vector<std::string> dargs = {"-fL", "--retry", "3", "--connect-timeout", "20",
                                      "-A", "AmpereXceed-Dense/0.8.1"};
    if (allow_resume) {
      dargs.push_back("-C");
      dargs.push_back("-");
    }
    dargs.push_back(opts.quiet ? "-sS" : "--progress-bar");
    if (!auth_cfg.empty()) {
      dargs.push_back("-K");
      dargs.push_back("-");
    }
    dargs.push_back("-o");
    dargs.push_back(vx::platform::path_to_utf8(dl_tmp));
    dargs.push_back(url);

    const int drc = run_curl_process(dargs, auth_cfg, nullptr, /*inherit_stderr=*/true);
    if (drc != 0) {
      vx::fail("axd pull: download failed for '{}' (curl rc={})", url, drc);
    }
  };

  // Pre-evaluate under lock which files need downloading; for any split GGUF `(base_stem, shard_total)` group
  // where ANY shard needs updating AND cryptographic SHA-256 does not cover every shard in that group,
  // force re-downloading the ENTIRE split group from the immutable revision so stale shards can NEVER mix!
  std::unordered_map<std::string, bool> file_valid;
  std::set<std::pair<std::string, int>> split_groups_needing_update;
  std::set<std::pair<std::string, int>> split_groups_missing_sha;
  for (const auto& rf : selected) {
    const bool ok = is_live_file_valid(rf, /*announce=*/true);
    file_valid[rf.local_name] = ok;
    const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
    if (si.is_split) {
      const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
      if (!ok) split_groups_needing_update.insert(gk);
      if (expected_sha_for(rf).empty()) split_groups_missing_sha.insert(gk);
    }
  }
  for (const auto& rf : selected) {
    const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
    const std::pair<std::string, int> gk{si.base_stem, si.shard_total};
    if (si.is_split && split_groups_needing_update.count(gk) > 0 &&
        split_groups_missing_sha.count(gk) > 0) {
      file_valid[rf.local_name] = false;
    }
  }

  // Before downloading or mutating cache, refuse to install any uncached file that lacks BOTH a verifiable
  // 64-hex SHA-256 checksum AND an immutable pinned revision provenance token!
  for (const auto& rf : selected) {
    if (file_valid[rf.local_name]) continue;
    const std::string exp_sha = expected_sha_for(rf);
    const std::string want_id = provenance_token_for(rf, exp_sha);
    require_verifiable_pull_identity(exp_sha, want_id, rf.local_name);
  }

  std::vector<std::pair<fs::path, fs::path>> staged_swaps;
  std::vector<fs::path> staged_removals;
  std::vector<fs::path> temp_meta_files;
  std::unordered_map<std::string, fs::path> staged_or_live_path;
  auto cleanup_staged_on_error = [&]() {
    for (const auto& [tmp_p, dst_p] : staged_swaps) {
      (void)dst_p;
      std::error_code rec;
      fs::remove(tmp_p, rec);
    }
    for (const auto& mp : temp_meta_files) {
      std::error_code rec;
      fs::remove(mp, rec);
    }
  };

  if (has_sha_file) {
    const fs::path sha_dst = repo_dir / vx::platform::utf8_path(sha_file.local_name);
    const fs::path sha_tmp = repo_dir / vx::platform::utf8_path(sha_file.local_name + ".axd_dl");
    write_staged_text_strict(sha_tmp, sha_text, "SHA256SUMS.txt");
    staged_swaps.emplace_back(sha_tmp, sha_dst);
  }

  // Stage & verify EVERY selected file (including all split shards) BEFORE mutating any live cached file or `.axd_rev`!
  try {
    for (const auto& rf : selected) {
      const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
      const std::string exp_sha = expected_sha_for(rf);
      const bool has_expected_sha = !exp_sha.empty();
      const std::string want_id = provenance_token_for(rf, exp_sha);

      if (file_valid[rf.local_name]) {
        if (!opts.quiet) {
          std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
        }
        // P1 #9: Defer `.axd_rev` sidecar update for unchanged SHA-hit files into `staged_swaps` so a failed
        // companion download NEVER corrupts existing `@v1` sidecars on disk!
        if (!want_id.empty() && needs_sidecar_refresh(rf)) {
          const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev");
          const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev.axd_dl");
          write_staged_text_strict(prov_tmp, want_id + "\n", "provenance sidecar");
          staged_swaps.emplace_back(prov_tmp, prov_dst);
        }
        staged_or_live_path[rf.local_name] = dst;
        continue;
      }

      const fs::path dl_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_dl");
      const fs::path dl_meta = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_dl.meta");

      // NEVER resume an unverified partial `.axd_dl` from a different/unknown revision!
      // Resume ONLY when immutable revision + content OID + size sidecar matches AND final SHA-256 will be verified.
      const bool meta_matches = !want_id.empty() && (read_sidecar_token(dl_meta) == want_id);

      bool already_staged_ok = false;
      bool can_resume = false;
      if (fs::is_regular_file(dl_tmp, ec)) {
        const uint64_t tmp_sz = fs::file_size(dl_tmp, ec);
        if (rf.size > 0 && tmp_sz == rf.size && has_expected_sha && sha256_file_hex(dl_tmp) == exp_sha) {
          already_staged_ok = true;
        } else if (meta_matches && has_expected_sha && rf.size > 0 && tmp_sz > 0 && tmp_sz < rf.size) {
          can_resume = true;
        } else {
          fs::remove(dl_tmp, ec);
          fs::remove(dl_meta, ec);
        }
      }

      if (!already_staged_ok) {
        if (!want_id.empty()) {
          std::ofstream mf(dl_meta, std::ios::binary | std::ios::trunc);
          if (mf) {
            mf << want_id << "\n";
            mf.flush();
            mf.close();
          }
          if (!mf) fs::remove(dl_meta, ec);
        } else {
          fs::remove(dl_meta, ec);
        }
        fetch_to_temp(rf, dl_tmp, /*allow_resume=*/can_resume);
        if (rf.size > 0) {
          const uint64_t got_sz = fs::file_size(dl_tmp, ec);
          if (ec || got_sz != rf.size) {
            fs::remove(dl_tmp, ec);
            fs::remove(dl_meta, ec);
            vx::fail("axd pull: size mismatch on '{}' (expected {} bytes, got {}); previous cached files preserved",
                     rf.local_name, rf.size, got_sz);
          }
        }
        if (has_expected_sha) {
          if (!opts.quiet) {
            std::printf("[HUB] Verifying SHA-256: %s...\n", rf.local_name.c_str());
            std::fflush(stdout);
          }
          const std::string got = sha256_file_hex(dl_tmp);
          if (got != exp_sha) {
            fs::remove(dl_tmp, ec);
            fs::remove(dl_meta, ec);
            vx::fail("axd pull: SHA-256 mismatch on '{}' (expected {}, got {}); previous cached files preserved",
                     rf.local_name, exp_sha, got);
          }
        }
      }
      staged_swaps.emplace_back(dl_tmp, dst);
      // Keep `.axd_rev` strictly synchronized with the weight swap in the EXACT same atomic transaction:
      // either write+validate the new provenance sidecar (failing before commit on any I/O error) OR
      // atomically invalidate/remove any pre-existing stale `.axd_rev` when `want_id` is unavailable!
      const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev");
      if (!want_id.empty()) {
        const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".axd_rev.axd_dl");
        write_staged_text_strict(prov_tmp, want_id + "\n", "provenance sidecar");
        staged_swaps.emplace_back(prov_tmp, prov_dst);
      } else {
        staged_removals.push_back(prov_dst);
      }
      temp_meta_files.push_back(dl_meta);
      staged_or_live_path[rf.local_name] = dl_tmp;
    }
  } catch (...) {
    cleanup_staged_on_error();
    throw;
  }

  // Verify via REAL GGUF / FITQ header metadata (before committing!) that `:filter` includes a genuine MainModel!
  if (!check_filter_main_model(staged_or_live_path)) {
    cleanup_staged_on_error();
    vx::fail("axd pull: files matching ':{}' in '{}' do not include a main GGUF / FITQ model (header check failed)",
             spec.filter, spec.repo_id());
  }

  // R21 P1-1 defense-in-depth: if any non-filter-matched ambiguous `vision` candidate survived probing
  // (e.g., server lacked HTTP Range) and its staged/live GGUF header is NOT `VisionMmproj`, discard its
  // staged temp files and never commit or touch its `.axd_rev`!
  prune_non_vision_ambiguous_staged(repo_dir, remaining_ambig_names, staged_or_live_path,
                                    staged_swaps, staged_removals, temp_meta_files, verified_selected_paths);

  // Re-audit under `RepoPullLock` right before commit: fail loudly if any user-authored/modified FITQ config
  // exists (preserving it untouched!), and stage removal ONLY for confirmed pull-managed stale configs + sidecars!
  const auto locked_stale_audit = [&]() {
    try {
      return check_fitq_stale_configs();
    } catch (...) {
      cleanup_staged_on_error();
      throw;
    }
  }();
  for (const auto& sp : locked_stale_audit.managed_stale) {
    staged_removals.push_back(sp);
    for (const char* sfx : {".axd_rev", ".vx_rev"}) {
      fs::path mp = sp;
      mp += sfx;
      std::error_code rec;
      if (fs::exists(mp, rec)) staged_removals.push_back(mp);
    }
  }

  // Atomically commit all verified staged files (all split shards + companions + SHA256SUMS.txt + provenance updates/invalidations)!
  commit_staged_files_atomic(staged_swaps, staged_removals);
  for (const auto& mp : temp_meta_files) fs::remove(mp, ec);

  if (selected_has_fitq) {
    const fs::path tok_p = repo_dir / "tokenizer.json";
    if (!fs::is_regular_file(tok_p, ec) || fs::file_size(tok_p, ec) == 0) {
      vx::fail("axd pull: FITQ bundle in '{}' is missing verified 'tokenizer.json' after commit",
               vx::platform::path_to_utf8(repo_dir));
    }
  }

  return discover_model_bundle_from_paths(repo_dir, verified_selected_paths, spec.filter,
                                          opts.auto_drafter, opts.auto_vision);
}

std::vector<DiscoveredBundle> list_cached_bundles(const std::filesystem::path& cache_dir) {
  const fs::path root = cache_dir.empty() ? default_axd_cache_dir() : cache_dir;
  return discover_all_models_in_dirs({root}, 0);
}

bool remove_cached_bundle(std::string_view query, const std::filesystem::path& cache_dir) {
  const fs::path raw_root = cache_dir.empty() ? default_axd_cache_dir() : cache_dir;
  // Resolve via OS filesystem (`fs::canonical`) BEFORE iterating or deleting so POSIX symlinks + `..`
  // (e.g. `/app/current/../cache`), trailing `/`, and `.` always resolve to the exact OS target!
  const fs::path root = resolve_existing_dir_canonical(raw_root, /*fail_on_error=*/true, "axd rm");
  if (root.empty()) return false;
  std::error_code ec;

  std::string q = trim_ws(query);
  if (q.empty()) return false;
  bool is_hf_prefix = false;
  if (q.starts_with("hf://")) { q = q.substr(5); is_hf_prefix = true; }
  else if (q.starts_with("hf:")) { q = q.substr(3); is_hf_prefix = true; }

  std::string q_slug = q;
  if (const size_t sl = q_slug.find('/'); sl != std::string::npos) {
    q_slug.replace(sl, 1, "__");
  }
  const std::string q_low = to_lower_ascii(q);
  const std::string q_slug_low = to_lower_ascii(q_slug);

  // Resolve matching top-level repository directories in `root` ONLY when query has explicit `hf:` prefix,
  // `/` (`org/repo`), or `__` (`org__repo`), preferring exact case-sensitive directory names before CI match!
  std::vector<fs::path> repo_exact_matches;
  std::vector<fs::path> repo_ci_matches;
  if (is_hf_prefix || q.find('/') != std::string::npos || q.find("__") != std::string::npos) {
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (!ent.is_directory(ec)) continue;
      const std::string dn_exact = vx::platform::path_to_utf8(ent.path().filename());
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(ent.path());
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(ent.path());
    }
  }
  auto resolve_unique_repo_dir = [&]() -> fs::path {
    if (repo_exact_matches.size() == 1) return repo_exact_matches[0];
    if (repo_exact_matches.size() > 1) {
      vx::fail("axd rm: ambiguous repository specifier '{}' matches multiple directories", query);
    }
    if (repo_ci_matches.size() == 1) return repo_ci_matches[0];
    if (repo_ci_matches.size() > 1) {
      vx::fail("axd rm: ambiguous repository specifier '{}' matches {} directories with different casing; specify exact case",
               query, repo_ci_matches.size());
    }
    return {};
  };

  auto assert_safe_delete_dir = [&](const fs::path& rd) {
    if (!is_safe_inside_canonical_root(rd, root, /*check_self_symlink=*/true, /*allow_equal_to_root=*/false) ||
        dir_tree_contains_symlink_or_reparse(rd)) {
      vx::fail("axd rm: refusing to delete '{}' because it is or contains a symlink/junction resolving outside cache root '{}'",
               vx::platform::path_to_utf8(rd), vx::platform::path_to_utf8(root));
    }
  };

  auto assert_safe_delete_file = [&](const fs::path& fp) {
    if (!is_safe_inside_canonical_root(fp, root, /*check_self_symlink=*/true, /*allow_equal_to_root=*/true)) {
      vx::fail("axd rm: refusing to delete '{}' because it traverses a symlink/junction or resolves outside cache root '{}'",
               vx::platform::path_to_utf8(fp), vx::platform::path_to_utf8(root));
    }
  };

  // ONLY an explicit `hf:` / `hf://` prefix unambiguously targets repository directory deletion!
  // Bare `org/m` can also be a disambiguated model ID emitted by `axd list` (`parent_name/model_name`),
  // so non-`hf:` queries ALWAYS check both model IDs and repository directories and reject conflicts!
  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir();
    if (rd.empty()) return false;
    assert_safe_delete_dir(rd);
    fs::remove_all(rd, ec);
    return !ec;
  }

  // P0-3: Scan `root` and safe direct subdirectories for duplicate split shard indices (e.g. `m-00002-of-00002.gguf`
  // + `m-00002-of-00002.GGUF`). Refuse deletion if `query` targets an ambiguous duplicate-shard group!
  {
    auto check_dir_for_dup_split_query = [&](const fs::path& dir, bool is_sub) {
      std::error_code dec;
      if (!fs::is_directory(dir, dec)) return;
      if (is_sub && !is_safe_inside_canonical_root(dir, root, /*check_self_symlink=*/true, /*allow_equal_to_root=*/false)) {
        return;
      }
      std::map<std::pair<std::string, int>, std::map<int, std::vector<std::string>>> grps;
      for (const auto& ent : fs::directory_iterator(dir, dec)) {
        if (!ent.is_regular_file(dec)) continue;
        const std::string fn = vx::platform::path_to_utf8(ent.path().filename());
        const SplitNameInfo si = parse_split_gguf_name(fn);
        if (!si.is_split || si.shard_no < 1 || si.shard_no > si.shard_total) continue;
        grps[{si.base_stem, si.shard_total}][si.shard_no].push_back(fn);
      }
      const std::string dir_lbl = is_sub ? dir_label_for_model_id(dir) : std::string();
      for (const auto& [gk, by_idx] : grps) {
        bool has_dup = false;
        for (const auto& [idx, vec] : by_idx) {
          (void)idx;
          if (vec.size() > 1) {
            has_dup = true;
            break;
          }
        }
        if (!has_dup) continue;
        const auto& [stem, total] = gk;
        std::set<std::string> toks = {stem};
        if (!dir_lbl.empty()) toks.insert(dir_lbl + "/" + stem);
        for (const auto& [idx, vec] : by_idx) {
          (void)idx;
          for (const auto& fn : vec) {
            const std::string fstem = vx::platform::path_to_utf8(fs::path(fn).stem());
            toks.insert(fn);
            toks.insert(fstem);
            if (!dir_lbl.empty()) {
              toks.insert(dir_lbl + "/" + fn);
              toks.insert(dir_lbl + "/" + fstem);
            }
          }
        }
        for (const auto& tok : toks) {
          if (tok == q || to_lower_ascii(tok) == q_low) {
            vx::fail("axd rm: refusing to delete ambiguous split GGUF '{}' (duplicate shard index in '{}'); "
                     "remove duplicate shard files manually",
                     query, vx::platform::path_to_utf8(dir));
          }
        }
      }
    };
    check_dir_for_dup_split_query(root, false);
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (ent.is_directory(ec)) check_dir_for_dup_split_query(root / ent.path().filename(), true);
    }
  }

  const auto bundles = discover_all_models_in_dirs({root}, 0);
  // Two-pass ID/alias resolution:
  // Pass 1 finalizes ALL display IDs and global/per-dir stem counts first so NO alias from one bundle
  // can EVER collide with or block another bundle's listed display ID!
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> global_stem_counts_exact;
  std::unordered_map<std::string, int> global_stem_counts_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;
  std::map<std::pair<std::string, std::string>, int> dir_single_stem_counts;
  for (const auto& b : bundles) {
    all_display_ids_exact.insert(b.id);
    all_display_ids_ci.insert(to_lower_ascii(b.id));
    global_stem_counts_exact[b.display_name]++;
    global_stem_counts_ci[to_lower_ascii(b.display_name)]++;
    if (b.num_shards == 1) {
      const std::string fn = vx::platform::path_to_utf8(b.main_path.filename());
      const std::string st = vx::platform::path_to_utf8(b.main_path.stem());
      single_filename_counts_exact[fn]++;
      single_filename_counts_ci[to_lower_ascii(fn)]++;
      dir_single_stem_counts[{b.source_dir, st}]++;
    }
    dir_stem_counts[{b.source_dir, b.display_name}]++;
  }

  auto format_candidate_ids = [](const std::vector<const DiscoveredBundle*>& matches) {
    std::string out;
    for (size_t i = 0; i < matches.size(); ++i) {
      if (i > 0) out += ", ";
      out += matches[i]->id;
    }
    return out;
  };

  std::vector<const DiscoveredBundle*> display_exact_matches;
  std::vector<const DiscoveredBundle*> alias_exact_matches;
  std::vector<const DiscoveredBundle*> combined_ci_matches;
  bool has_repo_conflict_model = false;

  for (const auto& b : bundles) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(b.source_dir));
    // Note: treat any subdirectory path (even if symlink/junction) as `in_subdir` for ID/alias matching
    // so `rm` resolves the target and then rejects external symlinks/junctions with an explicit error!
    std::error_code eq_ec;
    const bool in_subdir = !(fs::equivalent(sd, root, eq_ec) && !eq_ec) && (sd != root);
    const std::string dir_lbl = dir_label_for_model_id(sd);
    const std::string shard1_stem = vx::platform::path_to_utf8(b.main_path.stem());
    const std::string raw_filename = vx::platform::path_to_utf8(b.main_path.filename());
    const bool stem_unique_in_dir = (dir_stem_counts[{b.source_dir, b.display_name}] == 1);
    const bool is_dup_ext_in_dir = (b.num_shards == 1 && dir_single_stem_counts[{b.source_dir, shard1_stem}] > 1);

    // 1. Primary display ID exact match (always unique per bundle in `discover_all_models_in_dirs`):
    if (b.id == q) display_exact_matches.push_back(&b);

    // 2. Non-colliding physical & short aliases (NEVER allowed to shadow any bundle's primary display ID!):
    std::set<std::string> exact_aliases;
    std::set<std::string> exact_only_aliases;
    std::set<std::string> ci_aliases;
    auto add_alias = [&](const std::string& a, bool allow_exact, bool allow_ci) {
      if (a.empty() || a == b.id) return;
      if (allow_exact && all_display_ids_exact.count(a) == 0) exact_aliases.insert(a);
      const std::string al = to_lower_ascii(a);
      if (allow_ci && all_display_ids_ci.count(al) == 0) ci_aliases.insert(al);
    };
    auto add_exact_only_alias = [&](const std::string& a) {
      if (a.empty() || a == b.id) return;
      if (all_display_ids_exact.count(a) == 0) exact_only_aliases.insert(a);
    };
    if (in_subdir && !dir_lbl.empty()) {
      if (b.id.find('/') == std::string::npos) {
        add_alias(dir_lbl + "/" + b.id, true, true);
      }
      add_alias(dir_lbl + "/" + shard1_stem, true, true);
      if (stem_unique_in_dir) {
        add_alias(dir_lbl + "/" + b.display_name, true, true);
      }
      // Bare short stem alias (`m` for `b__repo/m.gguf`, or `m-00001-of-00002` for subdir split):
      // allowed ONLY when not dup-ext in dir and never shadowing any root-level primary ID;
      // if >=2 subdir models share bare `m`, BOTH add `m` to `exact_aliases` so `alias_exact_matches.size() >= 2`
      // refuses with an explicit ambiguity error listing every canonical ID!
      if (!is_dup_ext_in_dir) {
        add_alias(shard1_stem, true, true);
      }
      if (b.num_shards == 1) {
        add_exact_only_alias(dir_lbl + "/" + raw_filename);
        // Preserve exact-only bare `raw_filename` alias for unique non-dup-ext subdir singles (`axd rm solo.gguf`),
        // without granting bare `raw_filename` to subdir dup-ext singles (whose `b.id` is `<dir>/<filename>`).
        if (!is_dup_ext_in_dir && single_filename_counts_exact[raw_filename] == 1) {
          add_exact_only_alias(raw_filename);
        }
      }
    } else if (b.num_shards == 1) {
      // Cache-root single file preserves bare `raw_filename` (`m.gguf`) as an exact-only deletion alias after
      // a same-dir case-ext sibling (`m.GGUF`) is deleted; subdir dup-ext singles always use `<dir>/<filename>`.
      add_exact_only_alias(raw_filename);
    }
    if (b.num_shards > 1) {
      // Short `base_name` alias for split models ONLY when globally unique across stems AND NOT colliding
      // with any single model's actual filename (e.g. `m.gguf` vs `m.gguf-00001-of-00002.gguf`)!
      const std::string low_dn = to_lower_ascii(b.display_name);
      const bool glob_exact = (global_stem_counts_exact[b.display_name] == 1) &&
                              (single_filename_counts_exact.count(b.display_name) == 0);
      const bool glob_ci = (global_stem_counts_ci[low_dn] == 1) &&
                           (single_filename_counts_ci.count(low_dn) == 0);
      add_alias(b.display_name, glob_exact, glob_ci);
    }

    if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0) {
      alias_exact_matches.push_back(&b);
    }

    // Case-insensitive stage combines `b.id`, every valid `exact_aliases` entry (lowered), AND `ci_aliases`
    // so an ambiguous CI query (e.g. `GEMMA4` when `Gemma4` split + `gemma4` single coexist) is ALWAYS rejected!
    bool hit_ci = (to_lower_ascii(b.id) == q_low) || (ci_aliases.count(q_low) > 0);
    if (!hit_ci) {
      for (const auto& ea : exact_aliases) {
        if (to_lower_ascii(ea) == q_low) {
          hit_ci = true;
          break;
        }
      }
    }
    if (hit_ci) combined_ci_matches.push_back(&b);

    // 3. Repo-conflict protection IDs: ALWAYS include `b.id` AND `b.display_name` (independent of short-alias
    //    gating!) plus unified root/subdir qualified IDs and every registered alias so bare `org__demo` or `org/m`
    //    can NEVER silently `remove_all` a repo directory when any colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(b.id);
        conflict_ids.insert(b.display_name);
        conflict_ids.insert(shard1_stem);
        if (b.num_shards == 1) {
          conflict_ids.insert(raw_filename);
        }
        if (!dir_lbl.empty()) {
          conflict_ids.insert(dir_lbl + "/" + shard1_stem);
          conflict_ids.insert(dir_lbl + "/" + b.display_name);
          if (b.num_shards == 1) conflict_ids.insert(dir_lbl + "/" + raw_filename);
          if (b.id.find('/') == std::string::npos) conflict_ids.insert(dir_lbl + "/" + b.id);
        }
        for (const auto& cid : conflict_ids) {
          if (cid == q || to_lower_ascii(cid) == q_low) {
            has_repo_conflict_model = true;
            break;
          }
        }
      }
    }
  }

  const bool has_repo_candidate = (!repo_exact_matches.empty() || !repo_ci_matches.empty());
  if (has_repo_candidate && has_repo_conflict_model) {
    vx::fail("axd rm: '{}' matches both a cached repository directory and a model ID; "
             "use explicit 'hf:org/repo' to delete the entire repository",
             query);
  }

  const DiscoveredBundle* target = nullptr;
  if (display_exact_matches.size() == 1) {
    target = display_exact_matches[0];
  } else if (display_exact_matches.size() > 1) {
    vx::fail("axd rm: ambiguous model ID '{}' matches {} cached models ({}); use the exact listed ID or 'hf:org/repo'",
             query, display_exact_matches.size(), format_candidate_ids(display_exact_matches));
  } else if (alias_exact_matches.size() == 1) {
    // P0 #1: Guard alias matches against colliding with ANY bundle's physical stem/display_name (including
    // duplicate-extension models such as root `m.gguf` + `m.fitq` whose primary IDs shifted to `m.gguf`/`m.fitq`,
    // AND split models whose short stem was gated off), so adding `m.fitq` next to `m.gguf` can NEVER redirect
    // `axd rm m` to delete `b__repo/m.gguf`!
    // Exception preserved for R10 P0-2: a cache-root single file matched via its exact `raw_filename` (`m.gguf`)
    // is NOT blocked by an unrelated subdir `org__repo/m.gguf` (only by a split `m.gguf-00001-of-...`).
    const DiscoveredBundle* cand = alias_exact_matches[0];
    const fs::path csd = strip_trailing_separators(vx::platform::utf8_path(cand->source_dir));
    std::error_code cec;
    const bool cand_in_subdir = !(fs::equivalent(csd, root, cec) && !cec) && (csd != root);
    const std::string cand_fn = vx::platform::path_to_utf8(cand->main_path.filename());
    const bool is_root_exact_filename = (!cand_in_subdir && cand->num_shards == 1 && cand_fn == q);

    std::vector<const DiscoveredBundle*> conflicts = {cand};
    if (q.find('/') == std::string::npos) {
      for (const auto& other : bundles) {
        if (&other == cand) continue;
        if (is_root_exact_filename) {
          if (other.num_shards > 1 && other.display_name == q) {
            conflicts.push_back(&other);
          }
        } else {
          const std::string ostem = vx::platform::path_to_utf8(other.main_path.stem());
          if (ostem == q || other.display_name == q) {
            conflicts.push_back(&other);
          }
        }
      }
    } else {
      for (const auto& other : bundles) {
        if (&other == cand) continue;
        const fs::path osd = strip_trailing_separators(vx::platform::utf8_path(other.source_dir));
        std::error_code oec;
        const bool o_sub = !(fs::equivalent(osd, root, oec) && !oec) && (osd != root);
        const std::string odir = o_sub ? dir_label_for_model_id(osd) : std::string();
        if (odir.empty()) continue;
        const std::string ostem = vx::platform::path_to_utf8(other.main_path.stem());
        if ((odir + "/" + ostem) == q || (odir + "/" + other.display_name) == q) {
          conflicts.push_back(&other);
        }
      }
    }
    if (conflicts.size() > 1) {
      vx::fail("axd rm: ambiguous model ID '{}' matches {} cached models ({}); use the exact listed ID or 'hf:org/repo'",
               query, conflicts.size(), format_candidate_ids(conflicts));
    }
    target = cand;
  } else if (alias_exact_matches.size() > 1) {
    vx::fail("axd rm: ambiguous model ID '{}' matches {} cached models ({}); use the exact listed ID or 'hf:org/repo'",
             query, alias_exact_matches.size(), format_candidate_ids(alias_exact_matches));
  } else if (combined_ci_matches.size() == 1) {
    // Before accepting a case-insensitive fallback match, ensure NO OTHER bundle collides with `q_low` via
    // its physical stem, `display_name`, `filename`, or `<dir>/<stem|display_name|filename>` (e.g. reserved stems
    // of `m.gguf`/`m.fitq` or `Gemma4.GGUF`/`Gemma4.gguf` or duplicate split groups whose short aliases were gated off)!
    const DiscoveredBundle* cand = combined_ci_matches[0];
    std::vector<const DiscoveredBundle*> conflicts = {cand};
    for (const auto& other : bundles) {
      if (&other == cand) continue;
      const fs::path osd = strip_trailing_separators(vx::platform::utf8_path(other.source_dir));
      std::error_code oec;
      const bool o_sub = !(fs::equivalent(osd, root, oec) && !oec) && (osd != root);
      const std::string odir = o_sub ? dir_label_for_model_id(osd) : std::string();
      const std::string ofn = vx::platform::path_to_utf8(other.main_path.filename());
      const std::string ostem = vx::platform::path_to_utf8(other.main_path.stem());
      bool collides = (to_lower_ascii(ostem) == q_low) || (to_lower_ascii(other.display_name) == q_low) ||
                      (to_lower_ascii(ofn) == q_low);
      if (!collides && !odir.empty()) {
        collides = (to_lower_ascii(odir + "/" + ostem) == q_low) ||
                   (to_lower_ascii(odir + "/" + other.display_name) == q_low) ||
                   (to_lower_ascii(odir + "/" + ofn) == q_low);
      }
      if (collides) conflicts.push_back(&other);
    }
    if (conflicts.size() > 1) {
      vx::fail("axd rm: ambiguous model ID '{}' matches {} cached models ({}) with different casing; "
               "specify exact canonical ID or 'hf:org/repo'",
               query, conflicts.size(), format_candidate_ids(conflicts));
    }
    target = cand;
  } else if (combined_ci_matches.size() > 1) {
    vx::fail("axd rm: ambiguous model ID '{}' matches {} cached models ({}) with different casing; "
             "specify exact canonical ID or 'hf:org/repo'",
             query, combined_ci_matches.size(), format_candidate_ids(combined_ci_matches));
  }

  if (target != nullptr) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    // P0-1: Verify source directory itself does not traverse any symlink/junction outside `root`!
    if (!is_safe_inside_canonical_root(sd, root, /*check_self_symlink=*/true, /*allow_equal_to_root=*/true)) {
      vx::fail("axd rm: refusing to delete '{}' because '{}' traverses a symlink/junction or resolves outside cache root '{}'",
               target->id, vx::platform::path_to_utf8(sd), vx::platform::path_to_utf8(root));
    }

    const std::string main_fn = vx::platform::path_to_utf8(target->main_path.filename());
    const SplitNameInfo target_si = parse_split_gguf_name(main_fn);
    std::vector<fs::path> files_to_delete;
    if (target_si.is_split) {
      // P0-3: Delete ONLY the exact 1-per-index verified shard paths (`target->shard_paths`),
      // and re-check the directory for any duplicate shard index before unlinking!
      std::map<int, int> live_counts;
      for (const auto& ent : fs::directory_iterator(sd, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const SplitNameInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
        if (si.is_split && si.base_stem == target_si.base_stem && si.shard_total == target_si.shard_total) {
          if (++live_counts[si.shard_no] > 1) {
            vx::fail("axd rm: refusing to delete split GGUF '{}' due to duplicate shard index {:05d}-of-{:05d}",
                     target->id, si.shard_no, si.shard_total);
          }
        }
      }
      if (static_cast<int>(target->shard_paths.size()) != target->num_shards) {
        vx::fail("axd rm: split GGUF '{}' shard path list is incomplete ({}/{})",
                 target->id, target->shard_paths.size(), target->num_shards);
      }
      files_to_delete = target->shard_paths;
    } else {
      files_to_delete.push_back(target->main_path);
    }

    // Validate EVERY file + sidecar path BEFORE deleting the first file (all-or-nothing safety guard)!
    for (const auto& fp : files_to_delete) {
      assert_safe_delete_file(fp);
      for (const char* sfx : {".axd_rev", ".vx_rev", ".bxd_rev"}) {
        fs::path rev_p = fp;
        rev_p += sfx;
        if (fs::exists(fs::symlink_status(rev_p, ec))) {
          assert_safe_delete_file(rev_p);
        }
      }
    }

    // VXD P1-13: Transactional all-or-nothing split shard & sidecar deletion:
    // Stage every target file via same-directory atomic rename first; if ANY rename fails (e.g. locked shard),
    // roll back all already-staged files and throw so a split GGUF is NEVER left half-deleted!
    std::vector<fs::path> all_unlink_targets;
    for (const auto& fp : files_to_delete) {
      all_unlink_targets.push_back(fp);
      for (const char* sfx : {".axd_rev", ".vx_rev", ".bxd_rev"}) {
        fs::path rev_p = fp;
        rev_p += sfx;
        if (fs::exists(fs::symlink_status(rev_p, ec))) {
          all_unlink_targets.push_back(rev_p);
        }
      }
    }

    std::vector<std::pair<fs::path, fs::path>> staged_rm;  // {orig, staged}
    staged_rm.reserve(all_unlink_targets.size());
    const uint64_t rm_tag = static_cast<uint64_t>(std::time(nullptr));
    size_t rm_idx = 0;
    try {
      for (const auto& orig : all_unlink_targets) {
        fs::path staged = orig;
        staged += ".axd_rm_" + std::to_string(rm_tag) + "_" + std::to_string(rm_idx++);
        std::error_code rec;
        fs::rename(orig, staged, rec);
        if (rec) {
          vx::fail("axd rm: failed staging '{}' for deletion ({})",
                   vx::platform::path_to_utf8(orig), rec.message());
        }
        staged_rm.emplace_back(orig, staged);
      }
    } catch (...) {
      for (auto it = staged_rm.rbegin(); it != staged_rm.rend(); ++it) {
        std::error_code rbec;
        (void)fs::rename(it->second, it->first, rbec);
      }
      throw;
    }

    std::string unlink_err;
    for (const auto& [orig, staged] : staged_rm) {
      std::error_code rec;
      const bool removed = fs::remove(staged, rec);
      if ((rec || !removed) && unlink_err.empty()) {
        unlink_err = std::format("axd rm: failed deleting staged file for '{}' ({})",
                                 vx::platform::path_to_utf8(orig), rec ? rec.message() : "remove returned false");
      }
    }
    if (!unlink_err.empty()) {
      // Best-effort cleanup of any residual `.axd_rm_*` temp files before reporting failure.
      for (const auto& [orig, staged] : staged_rm) {
        (void)orig;
        std::error_code cec;
        if (fs::exists(staged, cec)) (void)fs::remove(staged, cec);
      }
      vx::fail("{}", unlink_err);
    }
    const bool removed_any = !staged_rm.empty();
    if (removed_any && is_direct_child_of_canonical_root(sd, root) &&
        is_safe_inside_canonical_root(sd, root, /*check_self_symlink=*/true, /*allow_equal_to_root=*/false)) {
      std::error_code eec;
      if (fs::is_empty(sd, eec) && !eec) (void)fs::remove(sd, eec);
    }
    return removed_any;
  }

  // Unambiguous `org/repo` or `org__repo` directory with ZERO colliding model IDs:
  if (has_repo_candidate) {
    const fs::path rd = resolve_unique_repo_dir();
    if (rd.empty()) return false;
    assert_safe_delete_dir(rd);
    fs::remove_all(rd, ec);
    return !ec;
  }
  return false;
}

std::unordered_map<std::string, std::string> load_axd_config_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) vx::fail("--config: cannot open '{}'", vx::platform::path_to_utf8(path));
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string trimmed = trim_ws(content);
  std::unordered_map<std::string, std::string> kv;
  if (trimmed.empty()) return kv;

  auto norm_key = [](std::string_view k) {
    std::string out = to_lower_ascii(trim_ws(k));
    for (char& c : out) {
      if (c == '-') c = '_';
    }
    return out;
  };

  if (trimmed.front() == '{') {
    const auto jv = axd::server::JsonValue::parse(trimmed);
    if (!jv.is_object()) vx::fail("--config: JSON root must be an object");
    auto ingest_obj = [&](const axd::server::JsonValue& obj) {
      for (const auto& [k, v] : obj.obj) {
        const std::string nk = norm_key(k);
        if (v.is_string()) kv[nk] = v.str;
        else if (v.is_bool()) kv[nk] = v.b ? "true" : "false";
        else if (v.is_number()) kv[nk] = v.is_int ? std::to_string(v.i64) : std::to_string(v.num);
        else if (v.is_array()) {
          std::string joined;
          for (size_t i = 0; i < v.arr.size(); ++i) {
            if (i > 0) joined += ",";
            const auto& el = v.arr[i];
            if (el.is_string()) joined += el.str;
            else if (el.is_number()) joined += el.is_int ? std::to_string(el.i64) : std::to_string(el.num);
          }
          kv[nk] = joined;
        }
      }
    };
    ingest_obj(jv);
    for (const auto& [k, v] : jv.obj) {
      if (v.is_object() && (norm_key(k) == "serve" || norm_key(k) == "server" || norm_key(k) == "axd")) {
        ingest_obj(v);
      }
    }
    return kv;
  }

  // Lightweight TOML / INI (`key = value`, `[section]`, `# comment`)
  size_t pos = 0;
  int line_no = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string::npos) nl = content.size();
    std::string line = content.substr(pos, nl - pos);
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    ++line_no;

    // Strip unquoted `#` comments
    bool in_dq = false, in_sq = false;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '"' && !in_sq && (i == 0 || line[i - 1] != '\\')) in_dq = !in_dq;
      else if (line[i] == '\'' && !in_dq) in_sq = !in_sq;
      else if (line[i] == '#' && !in_dq && !in_sq) {
        line.resize(i);
        break;
      }
    }
    line = trim_ws(line);
    if (line.empty()) continue;
    if (line.front() == '[' && line.back() == ']') continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      vx::fail("--config:{}: expected 'key = value' syntax", line_no);
    }
    const std::string k = norm_key(line.substr(0, eq));
    std::string v = trim_ws(line.substr(eq + 1));
    if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
      v = v.substr(1, v.size() - 2);
    } else if (v.size() >= 2 && v.front() == '[' && v.back() == ']') {
      std::string inner = v.substr(1, v.size() - 2);
      std::string joined;
      size_t p = 0;
      while (p < inner.size()) {
        size_t cm = inner.find(',', p);
        if (cm == std::string::npos) cm = inner.size();
        std::string tok = trim_ws(inner.substr(p, cm - p));
        if (tok.size() >= 2 && ((tok.front() == '"' && tok.back() == '"') || (tok.front() == '\'' && tok.back() == '\''))) {
          tok = tok.substr(1, tok.size() - 2);
        }
        if (!tok.empty()) {
          if (!joined.empty()) joined += ",";
          joined += tok;
        }
        p = (cm < inner.size()) ? (cm + 1) : inner.size();
      }
      v = joined;
    }
    if (!k.empty()) kv[k] = v;
  }
  return kv;
}

int parse_int_flag(std::string_view raw, std::string_view flag_name, int min_v, int max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty()) vx::fail("{}: empty integer value", flag_name);
  size_t parsed = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid integer '{}'", flag_name, raw);
  }
  if (parsed != s.size()) vx::fail("{}: invalid integer '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return static_cast<int>(v);
}

std::vector<int> parse_int_csv_flag(std::string_view csv, std::string_view flag_name, int min_v, int max_v) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    std::string_view tok = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
    if (tok.empty()) vx::fail("{}: empty item in '{}'", flag_name, csv);
    out.push_back(parse_int_flag(tok, flag_name, min_v, max_v));
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (out.empty()) vx::fail("{}: expected at least 1 integer value", flag_name);
  return out;
}

float parse_float_flag(std::string_view raw, std::string_view flag_name, float min_v, float max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty()) vx::fail("{}: empty numeric value", flag_name);
  size_t parsed = 0;
  float v = 0.0f;
  try {
    v = std::stof(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid float '{}'", flag_name, raw);
  }
  if (parsed != s.size() || !std::isfinite(v)) vx::fail("{}: invalid float '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return v;
}

uint64_t parse_u64_flag(std::string_view raw, std::string_view flag_name, uint64_t min_v, uint64_t max_v) {
  const std::string s = trim_ws(raw);
  if (s.empty() || s.front() == '-') vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  size_t parsed = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &parsed);
  } catch (const std::exception&) {
    vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  }
  if (parsed != s.size()) vx::fail("{}: invalid unsigned integer '{}'", flag_name, raw);
  if (v < min_v || v > max_v) {
    vx::fail("{}: value {} out of range [{}, {}]", flag_name, v, min_v, max_v);
  }
  return static_cast<uint64_t>(v);
}

int parse_ctx_flag(std::string_view raw, std::string_view flag_name, bool& out_auto) {
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low == "auto") {
    out_auto = true;
    return 32768;
  }
  out_auto = false;
  return parse_int_flag(raw, flag_name, 128, 4194304);
}

std::vector<float> parse_tensor_split_flag(std::string_view raw, bool& out_auto) {
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low.empty() || low == "auto") {
    out_auto = true;
    return {};
  }
  out_auto = false;
  std::vector<float> weights;
  size_t pos = 0;
  while (pos < low.size()) {
    size_t sep = low.find_first_of(",:", pos);
    if (sep == std::string::npos) sep = low.size();
    const std::string tok = trim_ws(low.substr(pos, sep - pos));
    if (tok.empty()) vx::fail("--tensor-split: empty ratio entry in '{}'", raw);
    const float w = parse_float_flag(tok, "--tensor-split", 0.001f, 100000.0f);
    weights.push_back(w);
    pos = (sep < low.size()) ? (sep + 1) : low.size();
  }
  if (weights.size() < 2) {
    vx::fail("--tensor-split: expected 'auto' or at least 2 comma/colon-separated positive weights (e.g. '75,25' or '75:25')");
  }
  return weights;
}

std::string suggest_closest_flag(std::string_view unknown_flag,
                                 const std::vector<std::string_view>& known_flags) {
  std::string_view best;
  size_t best_d = 4;  // Max threshold = 3 edits
  for (std::string_view cand : known_flags) {
    const size_t d = levenshtein_distance(unknown_flag, cand);
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return std::string(best);
}

}  // namespace axd::cli
