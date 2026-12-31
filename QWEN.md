# Qwen

This is the Qwen program. The Gemma 4 program stays in [singleai-gemma](../singleai-gemma). Do not copy files between them.

## Model

`models/Qwen3.5-9B-IQ4_XS-4.1GB.gguf` from [nace-ai/Qwen3.5-9B-GGUF](https://huggingface.co/nace-ai/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-IQ4_XS-4.1GB.gguf). The file is 4,136,357,728 bytes. The name is that repo's size label, not one llama.cpp quant: about 45% IQ4_XS, 33% IQ3_XXS, and 17% IQ3_S, at 3.69 bits per weight. It is not Unsloth's `Qwen3.5-9B-IQ4_XS.gguf`, which is 5.17 GB. The fused window is `dist/singleai-qwen.exe`. llama.cpp is `171527522610996f5f0acf12334e185156ca8f44` (v1.1.0, build b12774, 2026-11-26), the same pin as Gemma 4. A folder left on 1.2.0 (`7b923e60af99239b876f33c192b736623ab573cf`, build b13368, 2026-12-16) or 0.9.0 (`0fb8f157`, 2026-11-12) is not used. `scripts/fetch-llama.ps1` deletes it and clones 1.1.0. After it runs, `git -C third_party\llama.cpp rev-parse HEAD` must print `171527522610996f5f0acf12334e185156ca8f44`.

## Thought

The template writes `<think>` at the end of the prompt, before the model speaks. The reply starts inside that thought.

If the prompt's last `<think>` has no `</think>` after it, the program gives that opening tag to the parser once and does not show it. The status says `Thinking` until `</think>`. The thought is not shown and is not saved. The words after `</think>` are the reply. A prompt that already closed the thought is left alone.

## Tools

Qwen's own tags: `<tool_call>`, `<function=`, and `<parameter=`. Tools stay off when the template does not have those tags, and when the template builds a call by pasting strings together.

## Sampling

`top_k` 20, `top_p` 0.95, `min_p` 0, temperature 1.0, presence penalty 1.5. The thought budget is 1024 tokens. A reply stops at 2048 tokens. The context is 32768, then 16384, then 8192 if the larger one does not fit. On GPU, those sizes are tried again with three quarters of the layers, then half, then one quarter. The KV cache is not quantized.

## What both programs do

The soul is compiled into the program. [soul.md](soul.md) is the same text. The chat log is `system\chat log.txt`. The tools only see the `workspace` folder next to the program. The latest message sent to the model ends with the PC's local time. That line is not shown and is not saved in the chat log.

A tool can list, read, write, and patch a file, and rename or delete a file. It can create a folder, rename or move a folder, and delete a folder and what is inside it. It cannot delete the workspace, move a folder into itself, or follow a link out of the workspace. The first failed change stops the rest of that reply. A later success does not erase it.

Build steps are in [BUILD.md](BUILD.md).
