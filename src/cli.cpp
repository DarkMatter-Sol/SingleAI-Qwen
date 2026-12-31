// Step 1 harness. One prompt, soul.md as the system turn, no window.
// The chat template comes from the GGUF. Thinking is off.

#include "chat.h"
#include "llama.h"

extern "C" {
#include "trailer.h"
}

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

static std::string read_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s [-m model.gguf] -s soul.md -p \"prompt\" [-n max_tokens] [-c ctx]\n", argv0);
    fprintf(stderr, "       omit -m when this exe has the model packed inside it\n");
}

static std::string self_path() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(NULL, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return {};
    }
    return std::string(buf, n);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return {};
    }
    buf[n] = 0;
    return buf;
#endif
}

static FILE * open_read(const char * path) {
#ifdef _WIN32
    for (int i = 0; i < 90; i++) {
        FILE * f = nullptr;
        if (fopen_s(&f, path, "rb") == 0 && f != nullptr) {
            return f;
        }
        Sleep(1000);
    }
    return nullptr;
#else
    return fopen(path, "rb");
#endif
}

static int seek_abs(FILE * f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (long long) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string soul_path = "soul.md";
    std::string prompt;
    int n_predict = 128;
    int n_ctx = 32768;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-m") {
            const char * v = need("-m");
            if (!v) return 2;
            model_path = v;
        } else if (a == "-s") {
            const char * v = need("-s");
            if (!v) return 2;
            soul_path = v;
        } else if (a == "-p") {
            const char * v = need("-p");
            if (!v) return 2;
            prompt = v;
        } else if (a == "-n") {
            const char * v = need("-n");
            if (!v) return 2;
            n_predict = std::stoi(v);
        } else if (a == "-c") {
            const char * v = need("-c");
            if (!v) return 2;
            n_ctx = std::stoi(v);
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (prompt.empty()) {
        usage(argv[0]);
        return 2;
    }

    const std::string soul = read_file(soul_path);
    if (soul.empty()) {
        fprintf(stderr, "soul.md is missing or empty: %s\n", soul_path.c_str());
        return 1;
    }

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
    }, nullptr);

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;

    const std::string load_path = model_path.empty() ? self_path() : model_path;
    if (load_path.empty()) {
        fprintf(stderr, "could not find this program's own path\n");
        return 1;
    }

    FILE * packed = nullptr;
    llama_model * model = nullptr;
    aix_trailer trailer;
    if (aix_find_path(load_path.c_str(), &trailer) == 0) {
        packed = open_read(load_path.c_str());
        if (packed == nullptr || seek_abs(packed, trailer.payload_off) != 0) {
            fprintf(stderr, "found a packed model but could not open it\n");
            if (packed) {
                fclose(packed);
            }
            return 1;
        }
        fprintf(stderr, "packed payload_off=%llu payload_size=%llu\n",
            (unsigned long long) trailer.payload_off,
            (unsigned long long) trailer.payload_size);
        model = llama_model_load_from_file_ptr(packed, model_params);
    } else if (!model_path.empty()) {
        model = llama_model_load_from_file(model_path.c_str(), model_params);
    } else {
        fprintf(stderr, "this program has no packed model. Pass -m, or run the fused exe.\n");
        return 1;
    }
    if (!model) {
        fprintf(stderr, "unable to load model\n");
        if (packed) {
            fclose(packed);
        }
        return 1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = n_ctx;
    ctx_params.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "unable to create context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    if (!tmpls) {
        fprintf(stderr, "model has no chat template\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    common_chat_templates_inputs inputs;
    inputs.messages.push_back({ "system", soul });
    inputs.messages.push_back({ "user", prompt });
    inputs.use_jinja = true;
    inputs.enable_thinking = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    inputs.add_generation_prompt = true;
    inputs.chat_template_kwargs["enable_thinking"] = "false";

    const common_chat_params chat = common_chat_templates_apply(tmpls.get(), inputs);
    const std::string formatted = chat.prompt.str();
    if (formatted.empty()) {
        fprintf(stderr, "chat template produced an empty prompt\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "--- prompt ---\n%s\n--- end prompt ---\n", formatted.c_str());

    const int n_prompt = -llama_tokenize(vocab, formatted.c_str(), formatted.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        fprintf(stderr, "failed to count prompt tokens\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, formatted.c_str(), formatted.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "failed to tokenize the prompt\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(64));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_token next = 0;
    const llama_token * tokens = prompt_tokens.data();
    int n_tokens = (int) prompt_tokens.size();
    int generated = 0;

    while (generated < n_predict) {
        const int used = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const int n_ctx_used = used < 0 ? 0 : used + 1;
        if (n_ctx_used + n_tokens > n_ctx) {
            fprintf(stderr, "\ncontext size exceeded\n");
            break;
        }
        batch_set_tokens(batch, tokens, n_tokens, n_ctx_used);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            llama_sampler_free(smpl);
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        next = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, next)) {
            break;
        }
        char buf[256];
        const int n = llama_token_to_piece(vocab, next, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "failed to convert token to text\n");
            break;
        }
        fwrite(buf, 1, n, stdout);
        fflush(stdout);
        tokens = &next;
        n_tokens = 1;
        generated++;
    }
    printf("\n");

    llama_sampler_free(smpl);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    if (packed) {
        fclose(packed);
    }
    llama_backend_free();
    return generated > 0 ? 0 : 1;
}
