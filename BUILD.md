# Building SingleAI Qwen

This is the Qwen program. The Gemma 4 program stays in [singleai-gemma](../singleai-gemma). How this program differs is in [QWEN.md](QWEN.md).

The file that ships is `models/Qwen3.5-9B-IQ4_XS-4.1GB.gguf` from [nace-ai/Qwen3.5-9B-GGUF](https://huggingface.co/nace-ai/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-IQ4_XS-4.1GB.gguf). It is 4,136,357,728 bytes. The fused window is `dist/singleai-qwen.exe`. The FAT32 limit is 4,294,967,295.

What is already here:

| File | Job |
|---|---|
| `scripts/fuse.py` | Pad a harness to 64 KB, append a GGUF, write the 16-byte `AIXE` trailer. Streams the model, so it does not need another 4 GB of RAM. Refuses a file that would exceed FAT32 unless `--allow-over-4gb` is passed. |
| `scripts/inspect_gguf.py` | Read a GGUF header and print the largest tensors. Does not read the weights. |
| `src/trailer.c` | Find that trailer, including when a signature has been appended after it. 64-bit offsets, so the payload can sit past 2 GB. |
| `src/map_windows.c` | Map the running exe's payload. Retries for 90 seconds if Defender has the file locked. Keeps the mapping handle alive until the view is closed. |
| `singleai-qwen-probe` | Prints `payload_off`, `payload_size`, and whether those bytes start with `GGUF`. |

Tools are Qwen's own format: `<tool_call>`, `<function=`, and `<parameter=`. A model whose template does not have those turns tools off. The template writes the opening `<think>` in the prompt. The program hides that thought until `</think>`.

## Windows

From `singleai-qwen`, in a Developer PowerShell with the Vulkan SDK set:

```
powershell -File scripts\fetch-llama.ps1
powershell -File scripts\build-windows.ps1
python scripts\fuse.py build\Release\singleai-qwen-win.exe models\Qwen3.5-9B-IQ4_XS-4.1GB.gguf dist\singleai-qwen.exe
build\Release\singleai-qwen-probe.exe dist\singleai-qwen.exe
```

`build-windows.ps1` also builds `singleai-qwen-cli.exe` and `singleai-qwen-probe.exe`. Fuse the window, `singleai-qwen-win.exe`, not the console program. llama.cpp must be commit `171527522610996f5f0acf12334e185156ca8f44` (v1.1.0, build b12774, 2026-11-26), the same pin as the Gemma program. A newer checkout, including 1.2.0 (`7b923e60af99239b876f33c192b736623ab573cf`, 2026-12-16), is not used. Run `fetch-llama.ps1` before the build. It replaces that folder. Then confirm with `git -C third_party\llama.cpp rev-parse HEAD`. A library change needs a full rebuild, not only `win.cpp`.

Sign after fusion. The trailer is the 16 bytes before the certificate, not the last 16 bytes of a signed file.