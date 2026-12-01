# Caesar

Caesar runs [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on a CPU. The tokenizer, hybrid language model, vision encoder, and generation loop are written in Julia. [Read the source guide](https://caesar.xmit.dev), starting with an ELI18 walkthrough of how a prompt becomes an answer.

## Run a prompt

```sh
nix run github:pcarrier/caesar -- 'Hello!'
```

From a checkout, run `nix develop` or `direnv allow`, then `caesar 'Hello!'`. The first run installs the pinned Julia packages, downloads the 4.55 GB checkpoint and tokenizer, and verifies their checksums. Interrupted downloads resume automatically. Later runs reuse the local cache. Use `--model /path/to/Qwen3.5-2B` for an existing snapshot.

The CLI streams the answer on stdout and reports model loading, vision encoding, and prompt progress on stderr.

The CLI defaults to a single-user chat with thinking disabled and greedy decoding. Use `--think` for the thinking prefix, `--raw` for text completion, or `--temperature 0.7` to sample. Media options can be repeated in prompt order.

```sh
caesar --image photo.jpg 'What is in this picture?'
caesar --video clip.mp4 'What changes during the clip?'
```

FFmpeg decodes local media. Video input samples up to 32 frames at a target of two frames per second and pairs them for the vision encoder. Generation handles one sequence at a time. Memory-mapped BF16 weights and Float32 arithmetic keep model loading practical on a laptop. Long contexts and high-resolution images still increase compute and memory use.

## Using less memory

BF16 is the default everywhere. For lower memory use, pass `--q4`. Caesar builds a 1.06 GB local cache from the original checkpoint on first use and reuses it on later runs. This reduces the decoder's weight traffic from 3.76 GB per token to 1.06 GB. Four-bit rounding can change the answer. Vision and decoder activations still use Float32 arithmetic.

```sh
caesar --q4 'Hello!'
caesar-bench --q4
```

In Julia, use `load_model(q4=true)` to select the same cache.

## Speed on the MacBook Neo

These are median CPU rates on an 8 GiB MacBook Neo with an A18 Pro. Each precision ran on its own, with one warm-up followed by three trials on the same 40-token prompt and 12 generated tokens after the first prediction.

| Decoder weights | Prompt tokens/s | Generated tokens/s |
| --- | ---: | ---: |
| BF16 (default) | 6.92 | 0.21 |
| Four-bit (`--q4`) | 39.62 | 4.95 |

Reproduce with `caesar-bench 12` and `caesar-bench --q4 12`.

## Use Julia directly

```julia
using Caesar
model = load_model()
tokenizer = Tokenizer(model)
generate(model, "Name a primary color."; tokenizer, max_new_tokens=8)
ids = encode(tokenizer, "The capital of France is")
decode(tokenizer, generate(model, ids; max_new_tokens=8))
```

## Read, rebuild, and verify

Start with [the generation loop](https://caesar.xmit.dev/#src-caesar-jl-generating-an-answer) and follow one token through [the decoder](https://caesar.xmit.dev/#src-text-jl-from-embeddings-to-logits). Each chapter comes from a Julia file, with Markdown in its top-level comments. Run `caesar-docs` to rebuild the offline guide at `docs/index.html`. Building the guide requires no model weights.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
CAESAR_TEST_MODEL="$(julia --project=. -e 'using Caesar; print(Caesar.default_model_dir())')" julia --project=. test/runtests.jl
```

The checkpoint checks compare token IDs, text and multimodal logits, and still-image and video embeddings against Hugging Face Transformers.

Run `caesar-deploy` inside the Nix shell to rebuild and publish the guide with xmit.
