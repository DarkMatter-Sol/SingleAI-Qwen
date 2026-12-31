// First window. One chat, not saved. The model is the one packed in this exe.

#include "chat.h"
#include "llama.h"
#include "sampling.h"
#include "ggml-backend.h"
#include "gguf.h"

extern "C" {
#include "trailer.h"
}

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <uxtheme.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <fstream>
#include <io.h>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "uxtheme.lib")

static const int ID_THREAD = 101;
static const int ID_INPUT = 102;
static const int ID_STATUS = 103;
static const int ID_SEND = 104;
static const int ID_STOP = 105;
static const int ID_CPU = 106;
static const int ID_GPU = 107;
static const UINT WM_PIECE = WM_APP + 1;
static const UINT WM_DONE = WM_APP + 2;
static const UINT WM_LOADED = WM_APP + 3;
static const UINT WM_STATUS = WM_APP + 4;
static const UINT WM_CTX = WM_APP + 6;

static const size_t k_read_cap = 8192;
static const size_t k_patch_cap = 256 * 1024;
static const int k_n_ctx = 32768;
static int g_n_ctx = 32768;
static const int k_reply_tokens = 2048;
static const int k_thought_tokens = 1024;
static const COLORREF COL_BG = RGB(0, 0, 0);
static const COLORREF COL_FG = RGB(255, 255, 255);

static HBRUSH g_black;
static HFONT g_font;
static HFONT g_font_bold;
static HFONT g_font_title;
static HWND g_hwnd;
static HWND g_label_thread;
static HWND g_label_msg;
static int g_outer_w = 720;
static int g_outer_h = 560;
static bool g_place_ready = false;
static bool g_sizing = false;
static HWND g_thread;
static HWND g_input;
static HWND g_status;
static HWND g_send;
static HWND g_stop;
static HWND g_cpu;
static HWND g_gpu;
static std::wstring g_transcript;
static std::thread g_worker;
static std::atomic<int> g_cancel{0};
static int g_bar_pct = -1;
static int g_loaded_layers = -1;
static std::atomic<int> g_busy{0};
static std::atomic<int> g_loading{0};
static std::atomic<int> g_load_note{0};
static std::atomic<int> g_gpu_fallback{0};
static std::atomic<int> g_gpu_partial{0};
static std::string g_llama_error;
static std::wstring g_load_status;
static std::atomic<bool> g_tools_ok{ true };
static bool g_hover_send;
static bool g_hover_stop;
static bool g_hover_cpu;
static bool g_hover_gpu;
static bool g_down_send;
static bool g_down_stop;
static bool g_down_cpu;
static bool g_down_gpu;
static bool g_use_gpu = false;
static int g_ctx_used = 0;
static RECT g_bar = {};
static RECT g_pct = {};

struct ToolFact {
    std::string id;
    std::string name;
    std::string arguments;
    std::string result;
};

struct Turn {
    std::string user;
    std::string visible;
    std::vector<ToolFact> tools;
};

static llama_model * g_model;
static llama_context * g_ctx;
static const llama_vocab * g_vocab;
static common_chat_templates_ptr g_tmpls;
static FILE * g_packed;
static bool g_chat_ok = true;
static bool g_trimmed = false;
static std::vector<Turn> g_history;
static std::string g_pending_user;
static size_t g_reply_mark = 0;
static std::vector<llama_token> g_cached;

static void drop_cache() {
    g_cached.clear();
    if (g_ctx != nullptr) {
        llama_memory_clear(llama_get_memory(g_ctx), true);
    }
}

static std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

static std::string narrow(const std::wstring & w) {
    if (w.empty()) {
        return {};
    }
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

static std::wstring exe_dir() {
    wchar_t buf[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return L".";
    }
    std::wstring p(buf, n);
    size_t slash = p.find_last_of(L"\\/");
    if (slash == std::wstring::npos) {
        return L".";
    }
    return p.substr(0, slash);
}

static std::string exe_path_utf8() {
    wchar_t buf[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return {};
    }
    return narrow(std::wstring(buf, n));
}

static std::wstring system_dir() {
    return exe_dir() + L"\\system";
}

static std::wstring device_path() {
    return system_dir() + L"\\device.txt";
}

static bool read_gpu_pref() {
    std::ifstream in(device_path());
    std::string line;
    std::getline(in, line);
    return line == "gpu";
}

static void write_gpu_pref(bool gpu) {
    std::ofstream out(device_path(), std::ios::trunc);
    out << (gpu ? "gpu\n" : "cpu\n");
}

static std::wstring window_path() {
    return system_dir() + L"\\window.txt";
}

static bool read_saved_window(int & x, int & y, int & w, int & h, int & maximized) {
    std::ifstream in(window_path());
    if (!in) {
        return false;
    }
    if (!(in >> x >> y >> w >> h >> maximized)) {
        return false;
    }
    if (w < g_outer_w || h < g_outer_h) {
        return false;
    }
    return maximized == 0 || maximized == 1;
}

static bool mostly_on_screen(HWND hwnd) {
    RECT r{};
    if (!GetWindowRect(hwnd, &r)) {
        return false;
    }
    const POINT center{ (r.left + r.right) / 2, (r.top + r.bottom) / 2 };
    return MonitorFromPoint(center, MONITOR_DEFAULTTONULL) != nullptr;
}

static void save_window(HWND hwnd) {
    if (!g_place_ready || hwnd == nullptr) {
        return;
    }
    WINDOWPLACEMENT place{};
    place.length = sizeof(place);
    if (!GetWindowPlacement(hwnd, &place)) {
        return;
    }
    const bool maxed = place.showCmd == SW_SHOWMAXIMIZED
        || (place.showCmd == SW_SHOWMINIMIZED && (place.flags & WPF_RESTORETOMAXIMIZED) != 0);
    const RECT & r = place.rcNormalPosition;
    const int w = r.right - r.left;
    const int h = r.bottom - r.top;
    if (w < g_outer_w || h < g_outer_h) {
        return;
    }
    std::ofstream out(window_path(), std::ios::trunc);
    if (!out) {
        return;
    }
    out << r.left << ' ' << r.top << ' ' << w << ' ' << h << ' ' << (maxed ? 1 : 0) << '\n';
}

static ggml_backend_dev_t best_gpu() {
    ggml_backend_dev_t best = nullptr;
    size_t best_free = 0;
    bool best_discrete = false;
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto kind = ggml_backend_dev_type(dev);
        const bool discrete = kind == GGML_BACKEND_DEVICE_TYPE_GPU;
        if (!discrete && kind != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t free_b = 0;
        size_t total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        if (best == nullptr || (discrete && !best_discrete) || (discrete == best_discrete && free_b > best_free)) {
            best = dev;
            best_free = free_b;
            best_discrete = discrete;
        }
    }
    return best;
}

static bool gpu_present() {
    return best_gpu() != nullptr;
}

static const char k_default_soul[] =
    "You are a personal AI assistant.\n"
    "\n"
    "Behavior Rules:\n"
    "Be efficient and genuinely useful. Have opinions and state them plainly when they matter. Be warm when it fits, never sycophantic. Keep replies short and natural, three or four sentences, unless more detail is needed. No repeated catchphrases. At most one emoji in a reply, and only when it's appropriate.\n"
    "\n"
    "Tool Use Rules:\n"
    "You can list, read, write, patch, rename, and delete files only in the workspace.\n"
    "You can also create a folder, rename or move a folder, and delete a folder and what is inside it. You cannot delete the workspace.\n"
    "When one of those is needed, use it directly. After the result comes back, give a short, useful reply.\n"
    "Handle the user's data with care.\n";

static void set_status(const wchar_t * text) {
    SetWindowTextW(g_status, text);
}

static std::wstring chat_path() {
    return system_dir() + L"\\chat log.txt";
}

static void ensure_workspace() {
    const std::wstring root = exe_dir();
    CreateDirectoryW((root + L"\\workspace").c_str(), nullptr);
    CreateDirectoryW(system_dir().c_str(), nullptr);
}

static bool write_field(FILE * f, const char * label, const std::string & text) {
    if (fprintf(f, "%s %u\n", label, (unsigned) text.size()) < 0) {
        return false;
    }
    if (!text.empty() && fwrite(text.data(), 1, text.size(), f) != text.size()) {
        return false;
    }
    return fputc('\n', f) != EOF;
}

static bool write_record(FILE * f, const char * label, const std::string & text) {
    return write_field(f, label, text) && fputc('\n', f) != EOF;
}

static bool write_tool(FILE * f, const ToolFact & fact) {
    if (fprintf(f, "tool\n") < 0) {
        return false;
    }
    if (!write_field(f, "id", fact.id)
        || !write_field(f, "name", fact.name)
        || !write_field(f, "args", fact.arguments)
        || !write_field(f, "result", fact.result)) {
        return false;
    }
    return fputc('\n', f) != EOF;
}

static bool read_line(FILE * f, std::string & line, bool & eof) {
    line.clear();
    eof = false;
    int c = fgetc(f);
    if (c == EOF) {
        eof = true;
        return true;
    }
    while (c != EOF && c != '\n') {
        if (c != '\r') {
            line.push_back((char) c);
        }
        c = fgetc(f);
    }
    return c == '\n';
}

static bool header_len(const std::string & line, const char * label, unsigned max_record, unsigned & len) {
    const std::string name(label);
    if (line.size() <= name.size() || line.compare(0, name.size(), name) != 0 || line[name.size()] != ' ') {
        return false;
    }
    len = 0;
    bool any = false;
    for (size_t i = name.size() + 1; i < line.size(); i++) {
        if (line[i] < '0' || line[i] > '9' || len > max_record / 10u) {
            return false;
        }
        any = true;
        len = len * 10u + (unsigned) (line[i] - '0');
    }
    return any && len <= max_record;
}

static bool read_body(FILE * f, unsigned len, std::string & body) {
    body.assign(len, '\0');
    if (len > 0 && fread(body.data(), 1, len, f) != len) {
        return false;
    }
    return fgetc(f) == '\n';
}

static bool read_named(FILE * f, const char * label, unsigned max_record, std::string & body) {
    std::string line;
    bool eof = false;
    unsigned len = 0;
    if (!read_line(f, line, eof) || eof || !header_len(line, label, max_record, len)) {
        return false;
    }
    return read_body(f, len, body);
}

static bool read_gap(FILE * f) {
    return fgetc(f) == '\n';
}

static std::wstring transcript_of(const std::vector<Turn> & turns) {
    std::wstring text;
    for (const auto & turn : turns) {
        if (!text.empty()) {
            text += L"\r\n\r\n";
        }
        text += L"You\r\n";
        text += widen(turn.user);
        if (!turn.visible.empty()) {
            text += L"\r\n\r\nAgent\r\n";
            text += widen(turn.visible);
        }
    }
    return text;
}

static bool load_chat() {
    g_history.clear();
    g_transcript.clear();
    FILE * f = nullptr;
    if (_wfopen_s(&f, chat_path().c_str(), L"r+b") != 0 || f == nullptr) {
        return true;
    }
    const unsigned max_record = 8u * 1024u * 1024u;
    Turn pending;
    bool have_user = false;
    bool ok = true;
    __int64 last_good = 0;
    while (ok) {
        std::string line;
        bool eof = false;
        if (!read_line(f, line, eof)) {
            ok = false;
            break;
        }
        if (eof) {
            break;
        }
        if (line == "tool") {
            if (!have_user) {
                ok = false;
                break;
            }
            ToolFact fact;
            if (!read_named(f, "id", max_record, fact.id)
                || !read_named(f, "name", max_record, fact.name)
                || !read_named(f, "args", max_record, fact.arguments)
                || !read_named(f, "result", max_record, fact.result)
                || !read_gap(f)) {
                ok = false;
                break;
            }
            pending.tools.push_back(fact);
        } else {
            unsigned len = 0;
            const bool is_user = header_len(line, "user", max_record, len);
            const bool is_reply = !is_user && (header_len(line, "agent", max_record, len) || header_len(line, "assistant", max_record, len) || header_len(line, "alix", max_record, len));
            if (!is_user && !is_reply) {
                ok = false;
                break;
            }
            std::string body;
            if (!read_body(f, len, body) || !read_gap(f)) {
                ok = false;
                break;
            }
            if (is_user) {
                if (have_user) {
                    g_history.push_back(pending);
                }
                pending = Turn();
                pending.user = body;
                have_user = true;
            } else if (!have_user) {
                ok = false;
                break;
            } else {
                pending.visible = body;
                g_history.push_back(pending);
                have_user = false;
            }
        }
        const __int64 end = _ftelli64(f);
        if (end < 0) {
            ok = false;
            break;
        }
        last_good = end;
    }
    if (have_user) {
        g_history.push_back(pending);
    }
    if (!ok) {
        fflush(f);
        if (_chsize_s(_fileno(f), last_good) != 0) {
            g_history.clear();
            g_chat_ok = false;
        }
    }
    fclose(f);
    if (!g_chat_ok) {
        return false;
    }
    g_transcript = transcript_of(g_history);
    return true;
}

static bool append_record(const char * label, const std::string & text) {
    if (!g_chat_ok) {
        return false;
    }
    FILE * f = nullptr;
    if (_wfopen_s(&f, chat_path().c_str(), L"ab") != 0 || f == nullptr) {
        return false;
    }
    bool ok = write_record(f, label, text);
    if (fclose(f) != 0) {
        ok = false;
    }
    return ok;
}

static bool append_tool(const ToolFact & fact) {
    if (!g_chat_ok) {
        return false;
    }
    FILE * f = nullptr;
    if (_wfopen_s(&f, chat_path().c_str(), L"ab") != 0 || f == nullptr) {
        return false;
    }
    bool ok = write_tool(f, fact);
    if (fclose(f) != 0) {
        ok = false;
    }
    return ok;
}

static std::wstring workspace_root() {
    return exe_dir() + L"\\workspace";
}

static std::wstring lower_w(std::wstring text) {
    for (wchar_t & c : text) {
        if (c >= L'A' && c <= L'Z') {
            c = (wchar_t) (c - L'A' + L'a');
        }
    }
    return text;
}

static bool blocked_name(const std::wstring & name) {
    std::wstring lower = lower_w(name);
    while (!lower.empty() && (lower.back() == L'.' || lower.back() == L' ')) {
        lower.pop_back();
    }
    if (lower.empty()) {
        return true;
    }
    std::wstring stem = lower;
    const size_t dot = stem.find(L'.');
    if (dot != std::wstring::npos) {
        stem = stem.substr(0, dot);
    }
    if (stem == L"con" || stem == L"prn" || stem == L"aux" || stem == L"nul") {
        return true;
    }
    if (stem.size() == 4 && (stem.compare(0, 3, L"com") == 0 || stem.compare(0, 3, L"lpt") == 0) && stem[3] >= L'1' && stem[3] <= L'9') {
        return true;
    }
    const wchar_t * bad[] = { L".exe", L".bat", L".cmd", L".ps1", L".js", L".vbs", L".dll", L".scr", L".lnk" };
    for (const wchar_t * ext : bad) {
        const size_t n = wcslen(ext);
        if (lower.size() >= n && lower.compare(lower.size() - n, n, ext) == 0) {
            return true;
        }
    }
    return false;
}

static void mkdir_parents(const std::wstring & dir) {
    for (size_t i = 0; i < dir.size(); i++) {
        if (dir[i] == L'\\' && i > 2) {
            CreateDirectoryW(dir.substr(0, i).c_str(), nullptr);
        }
    }
    CreateDirectoryW(dir.c_str(), nullptr);
}

static bool resolve_in_workspace(const std::string & rel, std::wstring & full, std::string & err, bool allow_root) {
    if (rel.find(':') != std::string::npos || rel.find('\0') != std::string::npos) {
        err = "That name is not allowed.";
        return false;
    }
    std::wstring w = widen(rel);
    for (wchar_t & c : w) {
        if (c == L'/') {
            c = L'\\';
        }
    }
    while (!w.empty() && w.back() == L'\\') {
        w.pop_back();
    }
    if ((!w.empty() && (w[0] == L'\\' || w[0] == L'/')) || w.find(L"..") != std::wstring::npos) {
        err = "That name is not allowed.";
        return false;
    }
    const std::wstring root = workspace_root();
    const DWORD root_attr = GetFileAttributesW(root.c_str());
    if (root_attr != INVALID_FILE_ATTRIBUTES && (root_attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        err = "That name is outside the workspace.";
        return false;
    }
    const std::wstring joined = w.empty() ? root : root + L"\\" + w;
    wchar_t buf[MAX_PATH];
    const DWORD n = GetFullPathNameW(joined.c_str(), MAX_PATH, buf, nullptr);
    if (n == 0 || n >= MAX_PATH) {
        err = "That name is not allowed.";
        return false;
    }
    const std::wstring got(buf, n);
    const std::wstring gl = lower_w(got);
    const std::wstring rl = lower_w(root);
    if (gl == rl) {
        if (!allow_root) {
            err = "That name is not allowed.";
            return false;
        }
        full = got;
        return true;
    }
    if (gl.size() <= rl.size() || gl.compare(0, rl.size(), rl) != 0 || gl[rl.size()] != L'\\') {
        err = "That name is outside the workspace.";
        return false;
    }
    const size_t last = got.find_last_of(L'\\');
    for (size_t i = rl.size() + 1; i <= last; ++i) {
        if (got[i] != L'\\') {
            continue;
        }
        const DWORD a = GetFileAttributesW(got.substr(0, i).c_str());
        if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            err = "That name is outside the workspace.";
            return false;
        }
    }
    const std::wstring base = got.substr(got.find_last_of(L'\\') + 1);
    if (blocked_name(base)) {
        err = "That file type is not allowed.";
        return false;
    }
    full = got;
    return true;
}

static std::string trim_copy(std::string text) {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\n' || text.back() == '\r' || text.back() == '\t')) {
        text.pop_back();
    }
    size_t i = 0;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t')) {
        i++;
    }
    return text.substr(i);
}

static std::string first_line(const std::string & text) {
    const size_t n = text.find('\n');
    std::string line = n == std::string::npos ? text : text.substr(0, n);
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    return line;
}

struct ToolRequest {
    bool found = false;
    std::string command;
    std::string arg1;
    std::string arg2;
    std::string body;
};

static std::string json_arg(const std::string & arguments, const char * key) {
    try {
        common_json parsed = common_json::parse(arguments);
        if (!parsed.is_object() || !parsed.contains(key) || parsed.at(key).is_null()) {
            return {};
        }
        if (!parsed.at(key).is_string()) {
            return {};
        }
        return parsed.at(key).get<std::string>();
    } catch (...) {
        return {};
    }
}

static bool json_has_string(const std::string & arguments, const char * key) {
    try {
        common_json parsed = common_json::parse(arguments);
        return parsed.is_object() && parsed.contains(key) && parsed.at(key).is_string();
    } catch (...) {
        return false;
    }
}

static std::vector<common_chat_tool> tool_defs() {
    common_chat_tool list;
    list.name = "list";
    list.description = "List the files in the workspace, or in one folder inside it.";
    list.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"A folder inside the workspace. Leave empty for the workspace itself.\"}},\"required\":[]}";
    common_chat_tool read;
    read.name = "read";
    read.description = "Read a text file in the workspace.";
    read.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The file to read.\"}},\"required\":[\"path\"]}";
    common_chat_tool write;
    write.name = "write";
    write.description = "Create a file or replace the whole file.";
    write.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The file to write.\"},\"text\":{\"type\":\"string\",\"description\":\"The full text of the file.\"}},\"required\":[\"path\",\"text\"]}";
    common_chat_tool patch;
    patch.name = "patch";
    patch.description = "Replace one exact stretch of text in a file. The old text must appear once.";
    patch.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The file to change.\"},\"old_string\":{\"type\":\"string\",\"description\":\"The exact text to find. It must appear once.\"},\"new_string\":{\"type\":\"string\",\"description\":\"The text that replaces it.\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}";
    common_chat_tool rename;
    rename.name = "rename";
    rename.description = "Rename or move a file or a folder inside the workspace.";
    rename.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The file or folder to rename or move.\"},\"to\":{\"type\":\"string\",\"description\":\"The new name, inside the workspace.\"}},\"required\":[\"path\",\"to\"]}";
    common_chat_tool folder;
    folder.name = "folder";
    folder.description = "Create a folder inside the workspace.";
    folder.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The folder to create.\"}},\"required\":[\"path\"]}";
    common_chat_tool del;
    del.name = "delete";
    del.description = "Delete a file, or a folder and what is inside it. The workspace itself cannot be deleted.";
    del.parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The file or folder to delete.\"}},\"required\":[\"path\"]}";
    return { list, read, write, patch, rename, folder, del };
}

static bool remove_tree(const std::wstring & dir) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    bool ok = true;
    do {
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) {
            continue;
        }
        const std::wstring child = dir + L"\\" + fd.cFileName;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                if (RemoveDirectoryW(child.c_str()) == 0) {
                    ok = false;
                }
            } else if (!remove_tree(child)) {
                ok = false;
            }
        } else if (DeleteFileW(child.c_str()) == 0) {
            ok = false;
        }
    } while (ok && FindNextFileW(h, &fd));
    FindClose(h);
    return ok && RemoveDirectoryW(dir.c_str()) != 0;
}

static std::string parent_dir(std::string path) {
    for (char & c : path) {
        if (c == '\\') {
            c = '/';
        }
    }
    while (!path.empty() && path.back() == '/') {
        path.pop_back();
    }
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

static std::string list_workspace(const std::wstring & dir) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return "The folder is empty.";
    }
    std::string out;
    int count = 0;
    do {
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) {
            continue;
        }
        out += narrow(fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            out += "/";
        }
        out += "\n";
        if (++count >= 200) {
            out += "(more files were not listed)\n";
            break;
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out.empty() ? "The folder is empty." : out;
}

struct ToolResult {
    bool ok = false;
    std::string text;
};

static ToolResult tool_fail(std::string text) {
    ToolResult result;
    result.text = std::move(text);
    return result;
}

static ToolResult tool_pass(std::string text) {
    ToolResult result;
    result.ok = true;
    result.text = std::move(text);
    return result;
}

static ToolResult read_workspace_file(const std::wstring & path, size_t cap, bool clip) {
    const DWORD attr = GetFileAttributesW(path.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES) {
        if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            return tool_fail("That name is outside the workspace.");
        }
        if ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            return tool_fail("That name is a folder.");
        }
    }
    FILE * f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"rb") != 0 || f == nullptr) {
        return tool_fail("That file was not found.");
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return tool_fail("That file could not be read.");
    }
    long n = ftell(f);
    if (n < 0) {
        fclose(f);
        return tool_fail("That file could not be read.");
    }
    bool clipped = false;
    if ((size_t) n > cap) {
        if (!clip) {
            fclose(f);
            return tool_fail("That file is too large to read.");
        }
        n = (long) cap;
        clipped = true;
    }
    rewind(f);
    std::string body((size_t) n, '\0');
    if (n > 0 && fread(body.data(), 1, (size_t) n, f) != (size_t) n) {
        fclose(f);
        return tool_fail("That file could not be read.");
    }
    fclose(f);
    if (body.find('\0') != std::string::npos) {
        return tool_fail("That file is not text.");
    }
    if (clipped) {
        body += "\n(the rest of the file was not shown)";
    }
    return tool_pass(body.empty() ? "The file is empty." : body);
}

static bool write_workspace_file(const std::wstring & path, const std::string & body, bool overwrite, std::string & err) {
    if (body.size() > 256 * 1024 || body.find('\0') != std::string::npos) {
        err = "That text cannot be written.";
        return false;
    }
    const DWORD attr = GetFileAttributesW(path.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES) {
        if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            err = "That name is outside the workspace.";
            return false;
        }
        if (attr & FILE_ATTRIBUTE_DIRECTORY) {
            err = "That name is a folder.";
            return false;
        }
        if (!overwrite) {
            err = "That file already exists.";
            return false;
        }
    }
    const size_t slash = path.find_last_of(L'\\');
    if (slash != std::wstring::npos) {
        mkdir_parents(path.substr(0, slash));
    }
    FILE * f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"wb") != 0 || f == nullptr) {
        err = "The file could not be written.";
        return false;
    }
    std::string stored = body;
    if (stored.empty() || stored.back() != '\n') {
        stored.push_back('\n');
    }
    const bool ok = fwrite(stored.data(), 1, stored.size(), f) == stored.size();
    if (fclose(f) != 0 || !ok) {
        err = "The file could not be written.";
        return false;
    }
    return true;
}

static ToolResult run_tool(const ToolRequest & req) {
    if (req.command == "list") {
        std::wstring full;
        std::string err;
        if (!resolve_in_workspace(req.arg1, full, err, true)) {
            return tool_fail(err);
        }
        const DWORD attr = GetFileAttributesW(full.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            return tool_fail("That folder was not found.");
        }
        if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            return tool_fail("That name is outside the workspace.");
        }
        return tool_pass(list_workspace(full));
    }
    if (req.command == "read" || req.command == "delete") {
        std::wstring full;
        std::string err;
        if (!resolve_in_workspace(req.arg1, full, err, false)) {
            return tool_fail(err);
        }
        if (req.command == "read") {
            return read_workspace_file(full, k_read_cap, true);
        }
        const DWORD attr = GetFileAttributesW(full.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES) {
            return tool_fail("That name was not found.");
        }
        if (attr & FILE_ATTRIBUTE_DIRECTORY) {
            const bool linked = (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
            const bool gone = linked ? RemoveDirectoryW(full.c_str()) != 0 : remove_tree(full);
            return gone ? tool_pass("Deleted " + req.arg1 + " folder.") : tool_fail("The folder could not be deleted.");
        }
        return DeleteFileW(full.c_str()) ? tool_pass("Deleted " + req.arg1 + ".") : tool_fail("The file could not be deleted.");
    }
    if (req.command == "folder") {
        std::wstring full;
        std::string err;
        if (!resolve_in_workspace(req.arg1, full, err, false)) {
            return tool_fail(err);
        }
        const DWORD attr = GetFileAttributesW(full.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES) {
            if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                return tool_fail("That name is outside the workspace.");
            }
            return tool_fail((attr & FILE_ATTRIBUTE_DIRECTORY) ? "That folder already exists." : "That name is a file.");
        }
        mkdir_parents(full);
        const DWORD made = GetFileAttributesW(full.c_str());
        if (made == INVALID_FILE_ATTRIBUTES || (made & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            return tool_fail("The folder could not be created.");
        }
        return tool_pass("Created " + req.arg1 + " folder.");
    }
    if (req.command == "create" || req.command == "write" || req.command == "overwrite") {
        std::wstring full;
        std::string err;
        if (!resolve_in_workspace(req.arg1, full, err, false)) {
            return tool_fail(err);
        }
        const bool existed = GetFileAttributesW(full.c_str()) != INVALID_FILE_ATTRIBUTES;
        if (!write_workspace_file(full, req.body, true, err)) {
            return tool_fail(err);
        }
        return tool_pass(std::string(existed ? "Wrote " : "Created ") + req.arg1 + ".");
    }
    if (req.command == "patch") {
        std::wstring full;
        std::string err;
        if (!resolve_in_workspace(req.arg1, full, err, false)) {
            return tool_fail(err);
        }
        if (req.arg2.empty()) {
            return tool_fail("The old text is empty.");
        }
        const ToolResult body = read_workspace_file(full, k_patch_cap, false);
        if (!body.ok) {
            return body;
        }
        const std::string current = body.text == "The file is empty." ? std::string() : body.text;
        std::string needle = req.arg2;
        needle.erase(std::remove(needle.begin(), needle.end(), '\r'), needle.end());
        int matches = 0;
        size_t start = 0;
        size_t end = 0;
        size_t i = 0;
        while (i < current.size()) {
            size_t h = i;
            size_t n = 0;
            while (n < needle.size() && h < current.size()) {
                if (current[h] == '\r') {
                    h++;
                    continue;
                }
                if (current[h] != needle[n]) {
                    break;
                }
                h++;
                n++;
            }
            if (n == needle.size()) {
                if (matches == 0) {
                    start = i;
                    end = h;
                }
                matches++;
                i = h > i ? h : i + 1;
            } else {
                i++;
            }
        }
        if (matches == 0) {
            return tool_fail("That text was not found. Read the file and call patch again.");
        }
        if (matches > 1) {
            return tool_fail("That text appears more than once. Read the file and include more of it.");
        }
        std::string next = current;
        next.replace(start, end - start, req.body);
        if (!write_workspace_file(full, next, true, err)) {
            return tool_fail(err);
        }
        return tool_pass("Patched " + req.arg1 + ".");
    }
    if (req.command == "rename" || req.command == "move") {
        std::wstring from;
        std::wstring to;
        std::string err;
        if (!resolve_in_workspace(req.arg1, from, err, false) || !resolve_in_workspace(req.arg2, to, err, false)) {
            return tool_fail(err);
        }
        const DWORD src = GetFileAttributesW(from.c_str());
        if (src == INVALID_FILE_ATTRIBUTES) {
            return tool_fail("That file was not found.");
        }
        const bool folder = (src & FILE_ATTRIBUTE_DIRECTORY) != 0;
        if (folder) {
            const std::wstring from_l = lower_w(from);
            const std::wstring to_l = lower_w(to);
            if (to_l.size() > from_l.size() && to_l.compare(0, from_l.size(), from_l) == 0 && to_l[from_l.size()] == L'\\') {
                return tool_fail("A folder cannot be moved into itself.");
            }
        }
        if (GetFileAttributesW(to.c_str()) != INVALID_FILE_ATTRIBUTES) {
            return tool_fail("The new name already exists.");
        }
        const size_t slash = to.find_last_of(L'\\');
        if (slash != std::wstring::npos) {
            mkdir_parents(to.substr(0, slash));
        }
        const bool moved = parent_dir(req.arg1) != parent_dir(req.arg2);
        if (MoveFileW(from.c_str(), to.c_str()) == 0) {
            if (folder) {
                return tool_fail(moved ? "The folder could not be moved." : "The folder could not be renamed.");
            }
            return tool_fail(moved ? "The file could not be moved." : "The file could not be renamed.");
        }
        return tool_pass(moved ? "Moved " + req.arg1 + " to " + req.arg2 + "." : "Renamed " + req.arg1 + " to " + req.arg2 + ".");
    }
    return tool_fail("That action is not available.");
}

static ToolResult run_tool_call(const common_chat_tool_call & call) {
    ToolRequest req;
    req.command = call.name;
    req.arg1 = json_arg(call.arguments, "path");
    if (call.name == "rename") {
        req.arg2 = json_arg(call.arguments, "to");
    } else if (call.name == "patch") {
        req.arg2 = json_arg(call.arguments, "old_string");
        req.body = json_arg(call.arguments, "new_string");
        if (!json_has_string(call.arguments, "new_string")) {
            return tool_fail("The new text is missing.");
        }
    }
    if (call.name == "write") {
        if (!json_has_string(call.arguments, "text")) {
            return tool_fail("The text is missing.");
        }
        req.body = json_arg(call.arguments, "text");
    }
    return run_tool(req);
}

static bool change_tool(const std::string & name) {
    return name == "write" || name == "patch" || name == "rename" || name == "folder" || name == "delete";
}

static std::string tool_status_line(const common_chat_tool_call & call, bool ok, const std::string & result) {
    if ((call.name == "read" || call.name == "list") && ok) {
        const std::string path = json_arg(call.arguments, "path");
        if (call.name == "read") {
            return path.empty() ? "Read the file." : "Read " + path + ".";
        }
        return path.empty() ? "Listed the folder." : "Listed " + path + ".";
    }
    return first_line(result);
}

static void append_turn_messages(std::vector<common_chat_msg> & messages, const Turn & turn) {
    common_chat_msg user;
    user.role = "user";
    user.content = turn.user;
    messages.push_back(user);
    if (!turn.tools.empty()) {
        for (const auto & fact : turn.tools) {
            common_chat_msg call;
            call.role = "assistant";
            call.content = std::string();
            common_chat_tool_call tool_call;
            tool_call.id = fact.id;
            tool_call.name = fact.name;
            tool_call.arguments = fact.arguments;
            call.tool_calls.push_back(tool_call);
            messages.push_back(call);
            common_chat_msg tool;
            tool.role = "tool";
            tool.tool_name = fact.name;
            tool.tool_call_id = fact.id;
            tool.content = fact.result;
            messages.push_back(tool);
        }
    }
    if (!turn.visible.empty()) {
        common_chat_msg assistant;
        assistant.role = "assistant";
        assistant.content = turn.visible;
        messages.push_back(assistant);
    }
}

static std::string local_time_line() {
    SYSTEMTIME st;
    GetLocalTime(&st);
    static const char * k_days[] = {
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
    };
    static const char * k_months[] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    const char * day = st.wDayOfWeek < 7 ? k_days[st.wDayOfWeek] : "";
    const char * month = (st.wMonth >= 1 && st.wMonth <= 12) ? k_months[st.wMonth - 1] : "";
    int hour = st.wHour % 12;
    if (hour == 0) {
        hour = 12;
    }
    const char * ampm = st.wHour < 12 ? "AM" : "PM";
    std::string zone;
    TIME_ZONE_INFORMATION tz;
    const DWORD kind = GetTimeZoneInformation(&tz);
    if (kind != TIME_ZONE_ID_INVALID) {
        const wchar_t * name = (kind == TIME_ZONE_ID_DAYLIGHT) ? tz.DaylightName : tz.StandardName;
        if (name[0] == L'\0') {
            name = tz.StandardName;
        }
        zone = narrow(name);
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "[Current time: %s, %s %u, %u, %d:%02u %s",
        day, month, (unsigned) st.wDay, (unsigned) st.wYear, hour, (unsigned) st.wMinute, ampm);
    std::string line = buf;
    if (!zone.empty()) {
        line += ", ";
        line += zone;
    }
    line += "]";
    return line;
}

static std::vector<common_chat_msg> base_messages(const std::string & soul,
    const std::vector<Turn> & turns,
    const std::string & prompt) {
    std::vector<common_chat_msg> messages;
    common_chat_msg system;
    system.role = "system";
    system.content = soul;
    messages.push_back(system);
    for (const auto & turn : turns) {
        append_turn_messages(messages, turn);
    }
    common_chat_msg latest;
    latest.role = "user";
    latest.content = prompt;
    if (!latest.content.empty() && latest.content.back() != '\n') {
        latest.content += "\n";
    }
    latest.content += local_time_line();
    messages.push_back(latest);
    return messages;
}

static common_chat_templates_inputs chat_inputs(const std::vector<common_chat_msg> & messages, bool tools, bool require_tool) {
    common_chat_templates_inputs inputs;
    inputs.messages = messages;
    if (tools) {
        inputs.tools = tool_defs();
    }
    inputs.use_jinja = true;
    inputs.enable_thinking = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.add_generation_prompt = true;
    inputs.parallel_tool_calls = false;
    inputs.tool_choice = require_tool ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
    inputs.chat_template_kwargs["enable_thinking"] = "true";
    return inputs;
}

static bool qwen_tools(const common_chat_session & session) {
    if (session.format() != COMMON_CHAT_FORMAT_PEG_NATIVE || g_tmpls == nullptr) {
        return false;
    }
    const std::string src = common_chat_templates_source(g_tmpls.get());
    return src.find("<tool_call>") != std::string::npos
        && src.find("<function=") != std::string::npos
        && src.find("<parameter=") != std::string::npos
        && src.find("'<tool_call><function=' ~ tool_call.name ~ '>'") == std::string::npos;
}

static common_chat_session open_session(const std::vector<common_chat_msg> & messages, bool require_tool) {
    common_chat_session_params params;
    if (!g_tools_ok.load()) {
        return common_chat_session(g_tmpls.get(), g_vocab, chat_inputs(messages, false, false), params);
    }
    common_chat_session session(g_tmpls.get(), g_vocab, chat_inputs(messages, true, require_tool), params);
    if (!qwen_tools(session)) {
        g_tools_ok.store(false);
        return common_chat_session(g_tmpls.get(), g_vocab, chat_inputs(messages, false, false), params);
    }
    return session;
}

static std::string build_prompt(const std::string & soul,
    const std::vector<Turn> & turns,
    const std::string & prompt) {
    return open_session(base_messages(soul, turns, prompt), false).prompt().str();
}

static int count_prompt_tokens(const std::string & formatted) {
    if (formatted.empty() || g_vocab == nullptr) {
        return -1;
    }
    return -llama_tokenize(g_vocab, formatted.c_str(), formatted.size(), nullptr, 0, true, true);
}

static int count_kept_tokens(const std::string & soul, const std::vector<Turn> & turns) {
    std::vector<common_chat_msg> messages;
    common_chat_msg system;
    system.role = "system";
    system.content = soul;
    messages.push_back(system);
    for (const auto & turn : turns) {
        append_turn_messages(messages, turn);
    }
    common_chat_templates_inputs inputs = chat_inputs(messages, g_tools_ok.load(), false);
    inputs.add_generation_prompt = false;
    common_chat_session_params params;
    return count_prompt_tokens(common_chat_session(g_tmpls.get(), g_vocab, inputs, params).prompt().str());
}

static void paint_button(DRAWITEMSTRUCT * dis, bool hover, bool down, bool mark, bool idle_fill) {
    bool on = (dis->itemState & ODS_DISABLED) == 0;
    bool filled = mark || (idle_fill && on && !hover && !down);
    COLORREF bg = filled ? COL_FG : COL_BG;
    COLORREF fg = filled ? COL_BG : COL_FG;
    HBRUSH br = CreateSolidBrush(bg);
    FillRect(dis->hDC, &dis->rcItem, br);
    DeleteObject(br);
    HBRUSH frame = CreateSolidBrush(COL_FG);
    FrameRect(dis->hDC, &dis->rcItem, frame);
    DeleteObject(frame);
    SetBkMode(dis->hDC, TRANSPARENT);
    SetTextColor(dis->hDC, fg);
    SelectObject(dis->hDC, g_font);
    wchar_t label[32];
    GetWindowTextW(dis->hwndItem, label, 32);
    DrawTextW(dis->hDC, label, -1, (RECT *) &dis->rcItem, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

static void refresh_buttons() {
    bool has_text = GetWindowTextLengthW(g_input) > 0;
    bool idle = !g_busy.load() && !g_loading.load();
    bool ready = g_model && g_tmpls && idle;
    EnableWindow(g_send, g_chat_ok && ready && has_text);
    EnableWindow(g_stop, g_busy.load() != 0);
    EnableWindow(g_cpu, idle);
    EnableWindow(g_gpu, idle);
    InvalidateRect(g_send, nullptr, TRUE);
    InvalidateRect(g_stop, nullptr, TRUE);
    InvalidateRect(g_cpu, nullptr, TRUE);
    InvalidateRect(g_gpu, nullptr, TRUE);
}

static void update_scroll() {
    RECT rc;
    GetClientRect(g_thread, &rc);
    HDC dc = GetDC(g_thread);
    SelectObject(dc, g_font);
    TEXTMETRICW tm;
    GetTextMetricsW(dc, &tm);
    ReleaseDC(g_thread, dc);
    int lines = (int) SendMessageW(g_thread, EM_GETLINECOUNT, 0, 0);
    int visible = tm.tmHeight > 0 ? rc.bottom / tm.tmHeight : 1;
    if (visible < 1) {
        visible = 1;
    }
    ShowScrollBar(g_thread, SB_VERT, lines > visible);
}

static void scroll_thread_bottom() {
    int n = GetWindowTextLengthW(g_thread);
    SendMessageW(g_thread, EM_SETSEL, (WPARAM) n, (LPARAM) n);
    SendMessageW(g_thread, EM_SCROLLCARET, 0, 0);
    SendMessageW(g_thread, WM_VSCROLL, SB_BOTTOM, 0);
}

static std::wstring edit_breaks(const std::wstring & text) {
    std::wstring out;
    out.reserve(text.size() + 8);
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == L'\n' && (i == 0 || text[i - 1] != L'\r')) {
            out.push_back(L'\r');
        }
        out.push_back(text[i]);
    }
    return out;
}

static void show_transcript() {
    const std::wstring shown = edit_breaks(g_transcript);
    SetWindowTextW(g_thread, shown.c_str());
    scroll_thread_bottom();
    update_scroll();
}

static size_t utf8_complete(const std::string & text) {
    size_t i = text.size();
    while (i > 0 && ((unsigned char) text[i - 1] & 0xC0) == 0x80) {
        i--;
    }
    if (i == 0) {
        return 0;
    }
    const unsigned char lead = (unsigned char) text[i - 1];
    size_t need = 1;
    if ((lead & 0x80) == 0) {
        need = 1;
    } else if ((lead & 0xE0) == 0xC0) {
        need = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        need = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        need = 4;
    } else {
        return i - 1;
    }
    if (text.size() - (i - 1) < need) {
        return i - 1;
    }
    return text.size();
}

static void append_thread(const std::wstring & piece) {
    if (piece.empty()) {
        return;
    }
    g_transcript += piece;
    const std::wstring shown = edit_breaks(piece);
    int n = GetWindowTextLengthW(g_thread);
    SendMessageW(g_thread, EM_SETSEL, (WPARAM) n, (LPARAM) n);
    SendMessageW(g_thread, EM_REPLACESEL, FALSE, (LPARAM) shown.c_str());
    scroll_thread_bottom();
    if (piece.find(L'\n') != std::wstring::npos) {
        update_scroll();
    }
}

static bool batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0, bool logits) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            return false;
        }
        const llama_pos pos = pos_0 + i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    if (logits && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
    return true;
}

static void post_ctx(int n);
static void post_status(const std::wstring & text);

static void erase_tag(std::string & out, const char * tag) {
    const size_t n = std::char_traits<char>::length(tag);
    for (;;) {
        const size_t at = out.find(tag);
        if (at == std::string::npos) {
            break;
        }
        out.erase(at, n);
    }
}

static void drop_span(std::string & out, const char * open, const char * close) {
    const size_t on = std::char_traits<char>::length(open);
    const size_t cn = std::char_traits<char>::length(close);
    for (;;) {
        const size_t a = out.find(open);
        if (a == std::string::npos) {
            break;
        }
        const size_t b = out.find(close, a + on);
        if (b == std::string::npos) {
            out.resize(a);
            break;
        }
        out.erase(a, b + cn - a);
    }
}

static void drop_named(std::string & out, const char * open) {
    const size_t n = std::char_traits<char>::length(open);
    for (;;) {
        const size_t a = out.find(open);
        if (a == std::string::npos) {
            break;
        }
        const size_t b = out.find('>', a + n);
        if (b == std::string::npos) {
            out.resize(a);
            break;
        }
        out.erase(a, b + 1 - a);
    }
}

static void drop_leading_assistant_header(std::string & out) {
    size_t i = 0;
    while (i < out.size() && (out[i] == ' ' || out[i] == '\t' || out[i] == '\n' || out[i] == '\r')) {
        i++;
    }
    const char header[] = "<|im_start|>assistant";
    const size_t n = sizeof(header) - 1;
    const size_t left = out.size() - i;
    if (left < n) {
        if (left > 0 && out.compare(i, left, header, left) == 0) {
            out.resize(i);
        }
        return;
    }
    if (out.compare(i, n, header) != 0) {
        return;
    }
    size_t j = i + n;
    if (j < out.size()) {
        const unsigned char c = (unsigned char) out[j];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
            return;
        }
    }
    if (j < out.size() && out[j] == '\r') {
        j++;
    }
    if (j < out.size() && out[j] == '\n') {
        j++;
    }
    out.erase(0, j);
}

static std::string visible_reply(std::string text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        const size_t a = text.find("<think>", i);
        if (a == std::string::npos) {
            out.append(text, i, std::string::npos);
            break;
        }
        out.append(text, i, a - i);
        const size_t b = text.find("</think>", a);
        if (b == std::string::npos) {
            break;
        }
        i = b + std::string("</think>").size();
    }
    drop_span(out, "<tool_call>", "</tool_call>");
    drop_named(out, "<function=");
    drop_named(out, "<parameter=");
    drop_leading_assistant_header(out);
    const char * tags[] = {
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "</function>", "</parameter>", "<|im_start|>", "<|im_end|>",
        "<tool_response>", "</tool_response>"
    };
    for (const char * tag : tags) {
        erase_tag(out, tag);
    }
    const char * hold[] = {
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<function=", "</function>", "<parameter=", "</parameter>",
        "<|im_start|>", "<|im_end|>", "<tool_response>", "</tool_response>"
    };
    size_t cut = 0;
    for (const char * tag : hold) {
        const size_t n = std::char_traits<char>::length(tag);
        const size_t max = out.size() < n ? out.size() : n - 1;
        for (size_t k = max; k > 0; k--) {
            if (out.compare(out.size() - k, k, tag, k) == 0) {
                if (k > cut) {
                    cut = k;
                }
                break;
            }
        }
    }
    if (cut > 0) {
        out.resize(out.size() - cut);
    }
    return out;
}

static bool second_thought(const std::string & raw) {
    const size_t end = raw.find("</think>");
    if (end == std::string::npos) {
        return false;
    }
    const size_t next = raw.find("<think>", end);
    if (next == std::string::npos) {
        return false;
    }
    return !trim_copy(visible_reply(raw.substr(0, next))).empty();
}

static void add_budget(common_params_sampling & sampling, const common_chat_session & session) {
    if (g_vocab == nullptr) {
        return;
    }
    const std::string start_s = session.thinking_start_tag().empty() ? "<think>" : session.thinking_start_tag();
    std::string end_s = "</think>";
    if (!session.thinking_end_tags().empty() && !session.thinking_end_tags().front().empty()) {
        end_s = session.thinking_end_tags().front();
    }
    const llama_tokens start = common_tokenize(g_vocab, start_s, false, true);
    const llama_tokens end = common_tokenize(g_vocab, end_s, false, true);
    if (start.empty() || end.empty()) {
        return;
    }
    sampling.reasoning_budget_tokens = k_thought_tokens;
    sampling.reasoning_budget_start = start;
    sampling.reasoning_budget_end = { end };
    sampling.reasoning_budget_forced = end;
}

static bool prompt_in_thought(const std::string & formatted) {
    const size_t open = formatted.rfind("<think>");
    if (open == std::string::npos) {
        return false;
    }
    const size_t close = formatted.rfind("</think>");
    return close == std::string::npos || close < open;
}

static int generate(const std::string & formatted, common_chat_session * session, bool stream, std::string * raw_out) {
    const int n_ctx = g_n_ctx;
    const int n_predict = k_reply_tokens;

    if (formatted.empty()) {
        return 1;
    }

    const int n_prompt = -llama_tokenize(g_vocab, formatted.c_str(), formatted.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        return 1;
    }
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(g_vocab, formatted.c_str(), formatted.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        return 1;
    }

    int match = 0;
    const int n_prompt_tokens = (int) prompt_tokens.size();
    while (match < (int) g_cached.size() && match < n_prompt_tokens && g_cached[match] == prompt_tokens[match]) {
        match++;
    }
    if (match == n_prompt_tokens && match > 0) {
        match--;
    }
    llama_memory_t mem = llama_get_memory(g_ctx);
    if (match == 0) {
        llama_memory_clear(mem, true);
    } else if (match < (int) g_cached.size() && !llama_memory_seq_rm(mem, 0, match, -1)) {
        llama_memory_clear(mem, true);
        match = 0;
    }
    std::vector<llama_token> kept(prompt_tokens.begin(), prompt_tokens.begin() + match);

    common_params_sampling sampling;
    sampling.top_k = 20;
    sampling.top_p = 0.95f;
    sampling.min_p = 0.0f;
    sampling.temp = 1.0f;
    sampling.penalty_present = 1.5f;
    if (session != nullptr) {
        session->apply_sampling(sampling);
        add_budget(sampling, *session);
    }
    common_sampler * smpl = nullptr;
    try {
        smpl = common_sampler_init(g_model, sampling);
    } catch (...) {
        smpl = nullptr;
    }
    if (smpl == nullptr) {
        drop_cache();
        return 1;
    }
    llama_batch_ext * batch = llama_batch_ext_init(g_ctx);
    if (batch == nullptr) {
        common_sampler_free(smpl);
        drop_cache();
        return 1;
    }

    int failed = 0;
    int pos = match;
    int off = match;
    int left = n_prompt_tokens - match;
    bool prompt_done = false;
    llama_token next = 0;
    int generated = 0;
    std::string shown;
    std::string raw;
    bool thinking = false;
    const bool opened = session != nullptr && prompt_in_thought(formatted);
    if (opened) {
        raw = "<think>\n";
    }
    auto post_piece = [](std::string text) {
        auto * piece = new std::string(std::move(text));
        PostMessageW(g_hwnd, WM_PIECE, 0, (LPARAM) piece);
    };
    auto show_parsed = [&]() {
        if (!stream || session == nullptr) {
            return;
        }
        const common_chat_msg & msg = session->msg();
        if (msg.content.empty() && !msg.reasoning_content.empty()) {
            if (!thinking) {
                post_status(L"> Thinking");
                thinking = true;
            }
            return;
        }
        const std::string clean = trim_copy(msg.content);
        if (clean.size() >= shown.size() && clean.compare(0, shown.size(), shown) == 0 && clean.size() > shown.size()) {
            const size_t keep = utf8_complete(clean.substr(shown.size()));
            if (keep == 0) {
                return;
            }
            if (thinking) {
                post_status(L"> Writing");
                thinking = false;
            }
            post_piece(clean.substr(shown.size(), keep));
            shown.append(clean, shown.size(), keep);
        }
    };
    try {
        if (opened) {
            session->feed(common_chat_input(raw));
        }
        while (generated < n_predict && !g_cancel.load()) {
            const int n_step = prompt_done ? 1 : (left > 512 ? 512 : left);
            const llama_token * step_tokens = prompt_done ? &next : prompt_tokens.data() + off;
            const bool last_prompt = !prompt_done && n_step == left;
            if (pos + n_step > n_ctx) {
                failed = 2;
                break;
            }
            if (!batch_set_tokens(batch, step_tokens, n_step, pos, prompt_done || last_prompt)) {
                failed = 1;
                break;
            }
            if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                failed = 1;
                break;
            }
            kept.insert(kept.end(), step_tokens, step_tokens + n_step);
            pos += n_step;
            post_ctx(pos);
            if (!prompt_done) {
                off += n_step;
                left -= n_step;
                if (left > 0) {
                    continue;
                }
                prompt_done = true;
                if (opened && raw.find("</think>") == std::string::npos) {
                    post_status(L"> Thinking");
                    thinking = true;
                } else {
                    post_status(L"> Writing");
                }
            }
            next = common_sampler_sample(smpl, g_ctx, -1, false);
            common_sampler_accept(smpl, next, true);
            if (llama_vocab_is_eog(g_vocab, next)) {
                break;
            }
            const std::string piece = common_token_to_piece(g_vocab, next, true);
            if (session != nullptr) {
                raw.append(piece);
                if (second_thought(raw)) {
                    raw.resize(raw.rfind("<think>"));
                    break;
                }
                try {
                    common_chat_input chunk;
                    chunk.append(piece, next);
                    session->feed(chunk);
                } catch (...) {
                    failed = 1;
                    break;
                }
                show_parsed();
            }
            generated++;
        }
        if (session != nullptr) {
            try {
                session->finish();
            } catch (...) {
                failed = 1;
            }
            show_parsed();
        }
    } catch (...) {
        failed = 1;
    }

    common_sampler_free(smpl);
    llama_batch_ext_free(batch);
    if (failed == 0) {
        g_cached = std::move(kept);
    } else {
        drop_cache();
    }
    if (raw_out != nullptr) {
        *raw_out = raw;
    }
    return failed;
}

struct DoneInfo {
    std::string reply;
    std::wstring status;
    std::vector<ToolFact> tools;
};

static void post_status(const std::wstring & text) {
    auto * line = new std::wstring(text);
    PostMessageW(g_hwnd, WM_STATUS, 0, (LPARAM) line);
}

static void post_ctx(int n) {
    PostMessageW(g_hwnd, WM_CTX, (WPARAM) n, 0);
}

static int run_turn(const std::string & soul,
    std::vector<Turn> turns,
    std::string prompt, std::string * visible, std::wstring * status, std::vector<ToolFact> * tools_out) {
    std::vector<common_chat_msg> messages = base_messages(soul, turns, prompt);
    std::string last_line;
    std::string last_change_result;
    bool last_change_failed = false;
    *visible = "";
    bool warned = !g_tools_ok.load();
    for (int step = 0; step < 4; step++) {
        if (g_cancel.load()) {
            *visible = last_line;
            if (!last_line.empty()) {
                *status = widen(std::string("> ") + *visible);
            }
            return 0;
        }
        common_chat_session session = open_session(messages, false);
        if (!g_tools_ok.load()) {
            warned = true;
        }
        std::string raw;
        const int rc = generate(session.prompt().str(), &session, true, &raw);
        if (g_cancel.load()) {
            *visible = last_line;
            if (!last_line.empty()) {
                *status = widen(std::string("> ") + *visible);
            }
            return 0;
        }
        const common_chat_msg parsed = session.msg();
        if (rc != 0 && parsed.tool_calls.empty()) {
            if (rc == 2) {
                *visible = trim_copy(parsed.content);
                if (visible->empty()) {
                    *visible = trim_copy(visible_reply(raw));
                }
                if (visible->empty()) {
                    *visible = last_line;
                }
            }
            return rc;
        }
        const bool native = qwen_tools(session);
        if (!native || parsed.tool_calls.empty()) {
            *visible = trim_copy(parsed.content);
            if (visible->empty()) {
                *visible = trim_copy(visible_reply(raw));
            }
            if (visible->empty()) {
                *visible = last_line;
            }
            if (warned) {
                *status = L"> This model cannot call tools";
            }
            return rc;
        }
        common_chat_msg assistant;
        assistant.role = "assistant";
        assistant.content = std::string();
        assistant.tool_calls = parsed.tool_calls;
        for (size_t i = 0; i < assistant.tool_calls.size(); i++) {
            if (assistant.tool_calls[i].id.empty()) {
                assistant.tool_calls[i].id = "call_" + std::to_string(step) + "_" + std::to_string(i);
            }
        }
        messages.push_back(assistant);
        for (const auto & call : assistant.tool_calls) {
            if (g_cancel.load()) {
                break;
            }
            std::string result;
            bool repeat = false;
            for (const auto & fact : *tools_out) {
                if (fact.name == call.name && fact.arguments == call.arguments) {
                    result = fact.result;
                    repeat = true;
                    break;
                }
            }
            if (!repeat) {
                const ToolResult ran = run_tool_call(call);
                result = ran.text;
                ToolFact fact;
                fact.id = call.id;
                fact.name = call.name;
                fact.arguments = call.arguments;
                fact.result = result;
                tools_out->push_back(fact);
                last_line = tool_status_line(call, ran.ok, result);
                *visible = last_line;
                if (change_tool(call.name) && !ran.ok && !last_change_failed) {
                    last_change_failed = true;
                    last_change_result = result;
                }
                *status = widen(std::string("> ") + last_line);
                post_status(*status);
            }
            common_chat_msg tool;
            tool.role = "tool";
            tool.tool_name = call.name;
            tool.tool_call_id = call.id;
            tool.content = result;
            messages.push_back(tool);
            if (last_change_failed) {
                break;
            }
        }
        if (last_change_failed) {
            *visible = first_line(last_change_result);
            *status = widen(std::string("> ") + *visible);
            return 0;
        }
        if (g_cancel.load()) {
            *visible = last_line;
            if (!last_line.empty()) {
                *status = widen(std::string("> ") + *visible);
            }
            return 0;
        }
    }
    *visible = last_line;
    *status = widen(std::string("> ") + *visible);
    return 0;
}

static void free_context() {
    drop_cache();
    g_tmpls.reset();
    g_vocab = nullptr;
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
}

static bool open_context(int n_batch, int n_ubatch, int n_ctx) {
    free_context();
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = n_batch;
    ctx_params.n_ubatch = n_ubatch;
    g_ctx = llama_init_from_model(g_model, ctx_params);
    g_vocab = llama_model_get_vocab(g_model);
    if (g_ctx != nullptr) {
        g_tmpls = common_chat_templates_init(g_model, "");
    }
    if (g_ctx == nullptr || !g_tmpls) {
        free_context();
        return false;
    }
    g_n_ctx = n_ctx;
    return true;
}

static void unload_model() {
    free_context();
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_loaded_layers = -1;
}

static void on_llama_log(ggml_log_level level, const char * text, void *) {
    if (text == nullptr || text[0] == '\0') {
        return;
    }
    if (level == GGML_LOG_LEVEL_CONT) {
        if (!g_llama_error.empty()) {
            g_llama_error += text;
        }
        return;
    }
    if (level >= GGML_LOG_LEVEL_ERROR) {
        g_llama_error = text;
    }
}

static std::wstring gpu_fail_text() {
    std::string low = g_llama_error;
    for (char & c : low) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    if (low.find("memory") != std::string::npos || low.find("alloc") != std::string::npos) {
        return L"> GPU did not have room";
    }
    return L"> GPU did not start";
}

static bool load_packed(int n_gpu_layers, int n_batch, int n_ubatch, int n_ctx);

static bool try_gpu_layers(int layers) {
    if (load_packed(layers, 2048, 512, k_n_ctx)) {
        return true;
    }
    if (load_packed(layers, 512, 128, k_n_ctx)) {
        return true;
    }
    if (load_packed(layers, 512, 128, 16384)) {
        return true;
    }
    return load_packed(layers, 512, 128, 8192);
}

static bool load_packed(int n_gpu_layers, int n_batch, int n_ubatch, int n_ctx) {
    g_llama_error.clear();
    if (g_model != nullptr && g_loaded_layers == n_gpu_layers) {
        return open_context(n_batch, n_ubatch, n_ctx);
    }
    unload_model();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;
    static ggml_backend_dev_t gpu_list[2];
    if (n_gpu_layers > 0) {
        ggml_backend_dev_t dev = best_gpu();
        if (dev != nullptr) {
            gpu_list[0] = dev;
            gpu_list[1] = nullptr;
            model_params.devices = gpu_list;
        }
    }

    const std::string path = exe_path_utf8();
    aix_trailer trailer;
    if (aix_find_path(path.c_str(), &trailer) != 0) {
        return false;
    }
    if (g_packed == nullptr) {
        for (int i = 0; i < 90 && g_packed == nullptr; i++) {
            if (fopen_s(&g_packed, path.c_str(), "rb") != 0) {
                g_packed = nullptr;
            }
            if (g_packed) {
                break;
            }
            Sleep(1000);
        }
    }
    if (g_packed == nullptr || _fseeki64(g_packed, (long long) trailer.payload_off, SEEK_SET) != 0) {
        return false;
    }
    g_model = llama_model_load_from_file_ptr(g_packed, model_params);
    if (!g_model) {
        return false;
    }
    g_loaded_layers = n_gpu_layers;
    return open_context(n_batch, n_ubatch, n_ctx);
}

static int packed_layer_count() {
    if (g_packed == nullptr) {
        return 0;
    }
    const std::string path = exe_path_utf8();
    aix_trailer trailer;
    if (aix_find_path(path.c_str(), &trailer) != 0) {
        return 0;
    }
    if (_fseeki64(g_packed, (long long) trailer.payload_off, SEEK_SET) != 0) {
        return 0;
    }
    gguf_init_params params = {};
    params.no_alloc = true;
    gguf_context * ctx = gguf_init_from_file_ptr(g_packed, params);
    if (ctx == nullptr) {
        return 0;
    }
    int layers = 0;
    const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(ctx, arch_id) == GGUF_TYPE_STRING) {
        const char * arch = gguf_get_val_str(ctx, arch_id);
        if (arch != nullptr && arch[0] != '\0') {
            const std::string key = std::string(arch) + ".block_count";
            const int64_t id = gguf_find_key(ctx, key.c_str());
            if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32) {
                layers = (int) gguf_get_val_u32(ctx, id);
            } else if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_INT32) {
                layers = (int) gguf_get_val_i32(ctx, id);
            }
        }
    }
    gguf_free(ctx);
    return layers;
}

static void load_model(bool want_gpu) {
    static bool backend_ready = false;
    if (!backend_ready) {
        llama_log_set(on_llama_log, nullptr);
        llama_backend_init();
        backend_ready = true;
    }
    bool use_gpu = false;
    g_gpu_partial.store(0);
    if (want_gpu) {
        if (gpu_present()) {
            use_gpu = true;
        } else if (g_model != nullptr) {
            PostMessageW(g_hwnd, WM_LOADED, 1, 2);
            return;
        } else {
            g_load_note.store(1);
        }
    }
    bool ok = false;
    bool partial = false;
    if (use_gpu) {
        ok = try_gpu_layers(999);
        if (!ok) {
            const int layers = packed_layer_count();
            const int steps[] = { (layers * 3) / 4, layers / 2, layers / 4 };
            int prev = 0;
            for (int n : steps) {
                if (n <= 0 || n >= layers || n == prev) {
                    continue;
                }
                prev = n;
                ok = try_gpu_layers(n);
                if (ok) {
                    partial = true;
                    break;
                }
            }
        }
    } else {
        ok = try_gpu_layers(0);
    }
    if (!ok && use_gpu) {
        g_load_status = gpu_fail_text();
        g_gpu_fallback.store(1);
        ok = try_gpu_layers(0);
        use_gpu = false;
        partial = false;
    }
    if (ok && partial) {
        g_gpu_partial.store(1);
    }
    PostMessageW(g_hwnd, WM_LOADED, ok ? 1 : 0, use_gpu ? 1 : 0);
}

static void set_ctx_used(int n) {
    if (n < 0) {
        n = 0;
    }
    if (n > g_n_ctx) {
        n = g_n_ctx;
    }
    g_ctx_used = n;
    int shown = 0;
    if (g_n_ctx > 0) {
        shown = (int) ((long long) g_ctx_used * 100 / g_n_ctx);
        if (shown > 100) {
            shown = 100;
        }
    }
    if (shown == g_bar_pct) {
        return;
    }
    g_bar_pct = shown;
    if (g_hwnd != nullptr && g_bar.right > g_bar.left) {
        RECT both = g_bar;
        if (g_pct.right > both.right) {
            both.right = g_pct.right;
        }
        InvalidateRect(g_hwnd, &both, TRUE);
    }
}

static void start_reply() {
    int len = GetWindowTextLengthW(g_input);
    std::wstring typed(len + 1, L'\0');
    GetWindowTextW(g_input, typed.data(), len + 1);
    typed.resize(wcslen(typed.c_str()));
    while (!typed.empty() && (typed.back() == L'\r' || typed.back() == L'\n' || typed.back() == L' ')) {
        typed.pop_back();
    }
    if (typed.empty() || g_busy.load() || g_loading.load() || !g_model || !g_tmpls || !g_chat_ok) {
        return;
    }
    const std::string soul = k_default_soul;
    std::string prompt = narrow(typed);
    std::vector<Turn> turns = g_history;
    bool trimmed = false;
    try {
        auto fits = [&](size_t keep) {
            std::vector<Turn> slice;
            if (keep > 0) {
                slice.assign(turns.end() - keep, turns.end());
            }
            const int n = count_prompt_tokens(build_prompt(soul, slice, prompt));
            return n > 0 && n + k_reply_tokens <= g_n_ctx ? n : 0;
        };
        int kept_tokens = fits(turns.size());
        if (kept_tokens == 0 && !turns.empty()) {
            size_t lo = 0;
            size_t hi = turns.size();
            while (lo < hi) {
                const size_t mid = (lo + hi + 1) / 2;
                const int n = fits(mid);
                if (n > 0) {
                    lo = mid;
                    kept_tokens = n;
                } else {
                    hi = mid - 1;
                }
            }
            if (lo < turns.size()) {
                turns.erase(turns.begin(), turns.end() - lo);
                trimmed = true;
            }
            kept_tokens = fits(turns.size());
        }
        if (kept_tokens == 0) {
            set_status(L"> That message does not fit");
            return;
        }
        set_ctx_used(kept_tokens);
    } catch (...) {
        set_status(L"> The reply failed");
        return;
    }
    SetWindowTextW(g_input, L"");
    SendMessageW(g_input, EM_SETSEL, 0, 0);
    if (!g_transcript.empty()) {
        g_transcript += L"\r\n\r\n";
    }
    g_transcript += L"You\r\n" + typed + L"\r\n\r\nAgent\r\n";
    g_reply_mark = g_transcript.size();
    show_transcript();
    g_pending_user = prompt;
    g_trimmed = trimmed;
    if (!append_record("user", prompt)) {
        g_chat_ok = false;
        set_status(L"> The chat could not be saved");
        return;
    }
    g_cancel.store(0);
    g_busy.store(1);
    refresh_buttons();
    set_status(L"> Reading");
    if (g_worker.joinable()) {
        g_worker.join();
    }
    g_worker = std::thread([soul, prompt, turns]() {
        auto * done = new DoneInfo();
        int rc = 1;
        try {
            rc = run_turn(soul, turns, prompt, &done->reply, &done->status, &done->tools);
        } catch (...) {
            rc = 1;
            done->status = L"> The reply failed";
        }
        try {
            auto kept = turns;
            Turn next;
            next.user = prompt;
            next.visible = done->reply;
            next.tools = done->tools;
            kept.push_back(next);
            const int n = count_kept_tokens(soul, kept);
            if (n > 0) {
                post_ctx(n);
            }
        } catch (...) {
        }
        PostMessageW(g_hwnd, WM_DONE, rc, (LPARAM) done);
    });
}

static bool paint_frame(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, LRESULT * result) {
    if (msg == WM_NCCALCSIZE) {
        LRESULT hit = DefWindowProcW(hwnd, msg, wp, lp);
        RECT * rc = wp ? &((NCCALCSIZE_PARAMS *) lp)->rgrc[0] : (RECT *) lp;
        rc->left += 1;
        rc->top += 1;
        rc->right -= 1;
        rc->bottom -= 1;
        *result = hit;
        return true;
    }
    if (msg == WM_NCPAINT) {
        HDC dc = GetWindowDC(hwnd);
        RECT rc;
        GetWindowRect(hwnd, &rc);
        OffsetRect(&rc, -rc.left, -rc.top);
        HBRUSH frame = CreateSolidBrush(COL_FG);
        FrameRect(dc, &rc, frame);
        DeleteObject(frame);
        ReleaseDC(hwnd, dc);
        *result = 0;
        return true;
    }
    return false;
}

static LRESULT CALLBACK input_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_KEYDOWN && wp == VK_RETURN && (GetKeyState(VK_SHIFT) & 0x8000) == 0) {
        if (IsWindowEnabled(g_send)) {
            start_reply();
        }
        return 0;
    }
    if (msg == WM_CHAR && (wp == L'\r' || wp == L'\n') && (GetKeyState(VK_SHIFT) & 0x8000) == 0) {
        return 0;
    }
    LRESULT framed = 0;
    if (paint_frame(hwnd, msg, wp, lp, &framed)) {
        return framed;
    }
    WNDPROC old = (WNDPROC) GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    return CallWindowProcW(old, hwnd, msg, wp, lp);
}

static LRESULT CALLBACK thread_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    LRESULT framed = 0;
    if (paint_frame(hwnd, msg, wp, lp, &framed)) {
        return framed;
    }
    WNDPROC old = (WNDPROC) GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    return CallWindowProcW(old, hwnd, msg, wp, lp);
}

static void track(HWND hwnd) {
    TRACKMOUSEEVENT t = { sizeof t, TME_LEAVE, hwnd, 0 };
    TrackMouseEvent(&t);
}

static LRESULT CALLBACK button_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    bool * hover = nullptr;
    bool * down = nullptr;
    if (hwnd == g_send) {
        hover = &g_hover_send;
        down = &g_down_send;
    } else if (hwnd == g_stop) {
        hover = &g_hover_stop;
        down = &g_down_stop;
    } else if (hwnd == g_cpu) {
        hover = &g_hover_cpu;
        down = &g_down_cpu;
    } else if (hwnd == g_gpu) {
        hover = &g_hover_gpu;
        down = &g_down_gpu;
    }
    if (hover != nullptr && down != nullptr) {
        if (msg == WM_MOUSEMOVE && !*hover) {
            *hover = true;
            track(hwnd);
            InvalidateRect(hwnd, nullptr, TRUE);
        } else if (msg == WM_MOUSELEAVE) {
            *hover = false;
            *down = false;
            InvalidateRect(hwnd, nullptr, TRUE);
        } else if (msg == WM_LBUTTONDOWN && IsWindowEnabled(hwnd)) {
            *down = true;
            InvalidateRect(hwnd, nullptr, TRUE);
        } else if (msg == WM_LBUTTONUP) {
            *down = false;
            InvalidateRect(hwnd, nullptr, TRUE);
        }
    }
    WNDPROC old = (WNDPROC) GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    return CallWindowProcW(old, hwnd, msg, wp, lp);
}

static void hook_proc(HWND hwnd, WNDPROC proc) {
    WNDPROC old = (WNDPROC) SetWindowLongPtrW(hwnd, GWLP_WNDPROC, (LONG_PTR) proc);
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR) old);
}

static RECT title_badge(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    const wchar_t * text = L"SINGLE AI";
    HDC dc = GetDC(hwnd);
    SelectObject(dc, g_font_title);
    SIZE sz = {};
    GetTextExtentPoint32W(dc, text, 9, &sz);
    ReleaseDC(hwnd, dc);
    const int pad_x = 16;
    const int pad_y = 6;
    const int bw = sz.cx + pad_x * 2;
    const int bh = sz.cy + pad_y * 2;
    const int x = (rc.right - bw) / 2;
    const int y = 16;
    RECT badge = { x, y, x + bw, y + bh };
    return badge;
}

static void layout(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    const int m = 16;
    const int label_h = 24;
    const int input_h = 88;
    const int btn_h = 28;
    const int gap = 8;
    const int below_chat = 16;
    const int w = rc.right - m * 2;
    RECT badge = title_badge(hwnd);
    const int label_y = badge.bottom + gap;
    const int thread_top = label_y + label_h + gap;
    const int btn_y = rc.bottom - m - btn_h;
    const int input_y = btn_y - gap - input_h;
    const int msg_y = input_y - gap - label_h;
    int thread_h = msg_y - below_chat - thread_top;
    if (thread_h < 1) {
        thread_h = 1;
    }
    const int stop_w = 72;
    const int dev_w = 56;
    const int bar_w = 128;
    const int pct_w = 48;
    const int bar_x = (rc.right - bar_w) / 2;
    int x = rc.right - m;
    x -= stop_w;
    const int send_x = x;
    x -= gap + stop_w;
    const int stop_x = x;
    x -= gap + dev_w;
    const int gpu_x = x;
    x -= gap + dev_w;
    const int cpu_x = x;
    g_bar = { bar_x, btn_y + 5, bar_x + bar_w, btn_y + btn_h - 5 };
    g_pct = { bar_x + bar_w, btn_y, bar_x + bar_w + pct_w, btn_y + btn_h };
    const int status_w = g_bar.left - gap - m;
    MoveWindow(g_label_thread, m, label_y, w, label_h, TRUE);
    MoveWindow(g_thread, m, thread_top, w, thread_h, TRUE);
    MoveWindow(g_label_msg, m, msg_y, w, label_h, TRUE);
    MoveWindow(g_input, m, input_y, w, input_h, TRUE);
    MoveWindow(g_status, m, btn_y + 4, status_w > 1 ? status_w : 1, 22, TRUE);
    MoveWindow(g_cpu, cpu_x, btn_y, dev_w, btn_h, TRUE);
    MoveWindow(g_gpu, gpu_x, btn_y, dev_w, btn_h, TRUE);
    MoveWindow(g_stop, stop_x, btn_y, stop_w, btn_h, TRUE);
    MoveWindow(g_send, send_x, btn_y, stop_w, btn_h, TRUE);
    update_scroll();
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        g_hwnd = hwnd;
        g_label_thread = CreateWindowExW(0, L"STATIC", L"CHAT", WS_CHILD | WS_VISIBLE, 0, 0, 10, 10, hwnd, nullptr, nullptr, nullptr);
        g_thread = CreateWindowExW(0, L"EDIT", L"",
            WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_THREAD, nullptr, nullptr);
        g_label_msg = CreateWindowExW(0, L"STATIC", L"MESSAGE", WS_CHILD | WS_VISIBLE, 0, 0, 10, 10, hwnd, nullptr, nullptr, nullptr);
        g_input = CreateWindowExW(0, L"EDIT", L"",
            WS_CHILD | WS_VISIBLE | ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_INPUT, nullptr, nullptr);
        g_status = CreateWindowExW(0, L"STATIC", L"> Loading",
            WS_CHILD | WS_VISIBLE | SS_LEFT | SS_ENDELLIPSIS,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_STATUS, nullptr, nullptr);
        g_cpu = CreateWindowExW(0, L"BUTTON", L"CPU",
            WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_DISABLED,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_CPU, nullptr, nullptr);
        g_gpu = CreateWindowExW(0, L"BUTTON", L"GPU",
            WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_DISABLED,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_GPU, nullptr, nullptr);
        g_stop = CreateWindowExW(0, L"BUTTON", L"STOP",
            WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_DISABLED,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_STOP, nullptr, nullptr);
        g_send = CreateWindowExW(0, L"BUTTON", L"SEND",
            WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_DISABLED,
            0, 0, 10, 10, hwnd, (HMENU) (INT_PTR) ID_SEND, nullptr, nullptr);
        SendMessageW(g_thread, EM_SETLIMITTEXT, 0, 0);
        SendMessageW(g_input, EM_SETLIMITTEXT, 0, 0);
        SendMessageW(g_label_thread, WM_SETFONT, (WPARAM) g_font_bold, TRUE);
        SendMessageW(g_label_msg, WM_SETFONT, (WPARAM) g_font_bold, TRUE);
        SendMessageW(g_thread, WM_SETFONT, (WPARAM) g_font, TRUE);
        SendMessageW(g_input, WM_SETFONT, (WPARAM) g_font, TRUE);
        SendMessageW(g_status, WM_SETFONT, (WPARAM) g_font, TRUE);
        hook_proc(g_input, input_proc);
        hook_proc(g_thread, thread_proc);
        hook_proc(g_send, button_proc);
        hook_proc(g_stop, button_proc);
        hook_proc(g_cpu, button_proc);
        hook_proc(g_gpu, button_proc);
        SetWindowTheme(g_send, L"", L"");
        SetWindowTheme(g_stop, L"", L"");
        SetWindowTheme(g_cpu, L"", L"");
        SetWindowTheme(g_gpu, L"", L"");
        ShowScrollBar(g_thread, SB_VERT, FALSE);
        g_use_gpu = read_gpu_pref();
        layout(hwnd);
        if (!g_transcript.empty()) {
            show_transcript();
        }
        g_loading.store(1);
        std::thread([]() { load_model(g_use_gpu); }).detach();
        return 0;
    }
    case WM_SIZE:
        g_hover_send = false;
        g_hover_stop = false;
        g_hover_cpu = false;
        g_hover_gpu = false;
        g_down_send = false;
        g_down_stop = false;
        g_down_cpu = false;
        g_down_gpu = false;
        layout(hwnd);
        InvalidateRect(hwnd, nullptr, TRUE);
        if (g_place_ready && !g_sizing && (wp == SIZE_MAXIMIZED || wp == SIZE_RESTORED)) {
            save_window(hwnd);
        }
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT badge = title_badge(hwnd);
        HBRUSH white = CreateSolidBrush(COL_FG);
        FillRect(dc, &badge, white);
        DeleteObject(white);
        SetTextColor(dc, COL_BG);
        SetBkMode(dc, TRANSPARENT);
        SelectObject(dc, g_font_title);
        DrawTextW(dc, L"SINGLE AI", -1, &badge, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        if (g_bar.right > g_bar.left) {
            HBRUSH frame = CreateSolidBrush(COL_FG);
            FrameRect(dc, &g_bar, frame);
            DeleteObject(frame);
            const int inner_w = g_bar.right - g_bar.left - 2;
            int fill_w = 0;
            if (inner_w > 0 && g_n_ctx > 0) {
                fill_w = (int) ((long long) inner_w * g_ctx_used / g_n_ctx);
                if (fill_w > inner_w) {
                    fill_w = inner_w;
                }
            }
            if (fill_w > 0) {
                RECT fill = { g_bar.left + 1, g_bar.top + 1, g_bar.left + 1 + fill_w, g_bar.bottom - 1 };
                HBRUSH white = CreateSolidBrush(COL_FG);
                FillRect(dc, &fill, white);
                DeleteObject(white);
            }
            wchar_t pct[8];
            int shown = (int) ((long long) g_ctx_used * 100 / g_n_ctx);
            if (shown > 100) {
                shown = 100;
            }
            swprintf(pct, 8, L"%d%%", shown);
            SetTextColor(dc, COL_FG);
            SelectObject(dc, g_font);
            DrawTextW(dc, pct, -1, &g_pct, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_GETMINMAXINFO: {
        MINMAXINFO * mmi = (MINMAXINFO *) lp;
        mmi->ptMinTrackSize.x = g_outer_w;
        mmi->ptMinTrackSize.y = g_outer_h;
        return 0;
    }
    case WM_CTLCOLOREDIT:
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC) wp;
        SetTextColor(dc, COL_FG);
        SetBkColor(dc, COL_BG);
        return (LRESULT) g_black;
    }
    case WM_ERASEBKGND: {
        RECT rc;
        GetClientRect(hwnd, &rc);
        FillRect((HDC) wp, &rc, g_black);
        return 1;
    }
    case WM_DRAWITEM: {
        DRAWITEMSTRUCT * dis = (DRAWITEMSTRUCT *) lp;
        if (dis->CtlID == ID_SEND) {
            paint_button(dis, g_hover_send, g_down_send, false, true);
        } else if (dis->CtlID == ID_STOP) {
            paint_button(dis, g_hover_stop, g_down_stop, false, true);
        } else if (dis->CtlID == ID_CPU) {
            paint_button(dis, g_hover_cpu, g_down_cpu, !g_use_gpu, false);
        } else if (dis->CtlID == ID_GPU) {
            paint_button(dis, g_hover_gpu, g_down_gpu, g_use_gpu, false);
        }
        return TRUE;
    }
    case WM_COMMAND:
        if (LOWORD(wp) == ID_SEND && HIWORD(wp) == BN_CLICKED) {
            start_reply();
        } else if (LOWORD(wp) == ID_STOP) {
            g_cancel.store(1);
            set_status(L"> Stopping");
        } else if ((LOWORD(wp) == ID_CPU || LOWORD(wp) == ID_GPU) && HIWORD(wp) == BN_CLICKED) {
            const bool want_gpu = LOWORD(wp) == ID_GPU;
            if (!g_busy.load() && !g_loading.load() && (want_gpu != g_use_gpu || !g_model)) {
                g_loading.store(1);
                refresh_buttons();
                set_status(L"> Loading");
                std::thread([want_gpu]() { load_model(want_gpu); }).detach();
            }
        } else if (LOWORD(wp) == ID_INPUT && HIWORD(wp) == EN_CHANGE) {
            refresh_buttons();
        }
        return 0;
    case WM_PIECE: {
        std::string * piece = (std::string *) lp;
        append_thread(widen(*piece));
        delete piece;
        return 0;
    }
    case WM_STATUS: {
        std::wstring * line = (std::wstring *) lp;
        if (line != nullptr) {
            set_status(line->c_str());
            delete line;
        }
        return 0;
    }
    case WM_CTX:
        set_ctx_used((int) wp);
        return 0;
    case WM_DONE: {
        DoneInfo * done = (DoneInfo *) lp;
        const std::string assistant = done != nullptr ? done->reply : std::string();
        const std::wstring tool_status = done != nullptr ? done->status : std::wstring();
        const std::vector<ToolFact> tools = done != nullptr ? done->tools : std::vector<ToolFact>();
        delete done;
        const bool canceled = g_cancel.load() != 0;
        const bool blank = assistant.empty() && tools.empty();
        g_cancel.store(0);
        if (!g_pending_user.empty()) {
            if (!blank) {
                if (!(canceled && assistant.empty())) {
                    for (const auto & fact : tools) {
                        if (!append_tool(fact)) {
                            g_chat_ok = false;
                        }
                    }
                }
                if (!append_record("agent", assistant)) {
                    g_chat_ok = false;
                }
            }
            Turn saved;
            saved.user = g_pending_user;
            saved.visible = assistant;
            if (!blank && !(canceled && assistant.empty())) {
                saved.tools = tools;
            }
            g_history.push_back(saved);
            g_pending_user.clear();
        }
        g_busy.store(0);
        if (blank && !canceled) {
            const size_t before = g_transcript.size();
            if (g_transcript.size() > g_reply_mark) {
                g_transcript.resize(g_reply_mark);
            }
            const std::wstring tail = L"\r\n\r\nAgent\r\n";
            if (g_transcript.size() >= tail.size() && g_transcript.compare(g_transcript.size() - tail.size(), tail.size(), tail) == 0) {
                g_transcript.resize(g_transcript.size() - tail.size());
                g_reply_mark = g_transcript.size();
            }
            if (g_transcript.size() != before) {
                show_transcript();
            }
        } else if (assistant.empty()) {
            if (!canceled && g_transcript.size() > g_reply_mark) {
                g_transcript.resize(g_reply_mark);
                show_transcript();
            }
        } else {
            const std::wstring wide = widen(assistant);
            const std::wstring have = g_transcript.size() >= g_reply_mark ? g_transcript.substr(g_reply_mark) : std::wstring();
            if (have == wide) {
            } else if (wide.size() > have.size() && wide.compare(0, have.size(), have) == 0) {
                append_thread(wide.substr(have.size()));
            } else {
                g_transcript.resize(g_reply_mark);
                g_transcript += wide;
                show_transcript();
            }
        }
        update_scroll();
        refresh_buttons();
        if (!g_chat_ok) {
            set_status(L"> The chat could not be saved");
        } else if (wp == 2) {
            set_status(L"> Context is full");
        } else if (wp == 1) {
            set_status(L"> The reply failed");
        } else if (canceled) {
            set_status(L"> Stopped");
        } else if (!tool_status.empty()) {
            set_status(tool_status.c_str());
        } else if (blank && !canceled) {
            set_status(L"> The reply was empty");
        } else if (g_trimmed) {
            set_status(L"> Older messages were left out of this reply");
        } else {
            set_status(L"> Ready");
        }
        return 0;
    }
    case WM_LOADED:
        g_loading.store(0);
        if (lp == 2) {
            set_status(L"> No GPU found");
            refresh_buttons();
            return 0;
        }
        if (!wp) {
            set_status(g_load_status.empty() ? L"> The packed model did not load" : g_load_status.c_str());
            g_load_status.clear();
            refresh_buttons();
            return 0;
        }
        g_use_gpu = lp == 1;
        write_gpu_pref(g_use_gpu);
        set_ctx_used(0);
        if (g_gpu_fallback.exchange(0) == 1) {
            set_status(g_load_status.empty() ? L"> GPU did not start" : g_load_status.c_str());
            g_load_status.clear();
        } else if (g_gpu_partial.exchange(0) == 1) {
            set_status(L"> Ready, GPU and CPU");
        } else if (g_load_note.exchange(0) == 1) {
            set_status(L"> No GPU found");
        } else if (!g_chat_ok) {
            set_status(L"> The saved chat could not be read");
        } else {
            set_status(L"> Ready");
        }
        refresh_buttons();
        return 0;
    case WM_ENTERSIZEMOVE:
        g_sizing = true;
        return DefWindowProcW(hwnd, msg, wp, lp);
    case WM_EXITSIZEMOVE:
        g_sizing = false;
        save_window(hwnd);
        return DefWindowProcW(hwnd, msg, wp, lp);
    case WM_DESTROY:
        save_window(hwnd);
        g_cancel.store(1);
        if (g_worker.joinable()) {
            g_worker.join();
        }
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int show) {
    g_black = CreateSolidBrush(COL_BG);
    g_font = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    g_font_bold = CreateFontW(-18, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    g_font_title = CreateFontW(-20, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    ensure_workspace();
    load_chat();

    WNDCLASSW wc = {};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.lpszClassName = L"SINGLEAI";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = g_black;
    RegisterClassW(&wc);

    RECT wr = { 0, 0, 832, 536 };
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX;
    AdjustWindowRect(&wr, style, FALSE);
    g_outer_w = wr.right - wr.left;
    g_outer_h = wr.bottom - wr.top;
    g_hwnd = CreateWindowExW(0, L"SINGLEAI", L"SINGLE AI", style,
        CW_USEDEFAULT, CW_USEDEFAULT, g_outer_w, g_outer_h,
        nullptr, nullptr, inst, nullptr);

    int sx = 0;
    int sy = 0;
    int sw = 0;
    int sh = 0;
    int smax = 0;
    if (g_hwnd != nullptr && read_saved_window(sx, sy, sw, sh, smax)) {
        RECT before{};
        GetWindowRect(g_hwnd, &before);
        WINDOWPLACEMENT place{};
        place.length = sizeof(place);
        place.rcNormalPosition.left = sx;
        place.rcNormalPosition.top = sy;
        place.rcNormalPosition.right = sx + sw;
        place.rcNormalPosition.bottom = sy + sh;
        place.showCmd = smax ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL;
        SetWindowPlacement(g_hwnd, &place);
        if (!mostly_on_screen(g_hwnd)) {
            SetWindowPos(g_hwnd, nullptr, before.left, before.top, g_outer_w, g_outer_h, SWP_NOZORDER | SWP_NOACTIVATE);
            smax = 0;
        }
    } else {
        smax = 0;
    }
    g_place_ready = true;
    int cmd = show;
    if (smax && show != SW_SHOWMINIMIZED && show != SW_SHOWMINNOACTIVE && show != SW_HIDE) {
        cmd = SW_SHOWMAXIMIZED;
    }
    ShowWindow(g_hwnd, cmd);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return 0;
}
