> **This fork (`inkling-rdna2`):** AMD RDNA2 / Vulkan inference fork of `llama.cpp` — heavily tuned for **12 GB RX 6700 XT (gfx1031, RADV)** across **Qwen4-35B-A3B**, **Qwen3.5/3.8 & Ternary Bonsai 2.5 27B**, and **Inkling 2 Mini**. Previous Inkling write-up: [INKLING-RDNA2.md](INKLING-RDNA2.md).

## Fork Optimizations (AMD RDNA2 / Vulkan)

### 1. Qwen4-35B-A3B (`qwen4exp`) — 256K–512K Context & Two-Tier Memory on 12 GB VRAM
- **Two-Tier QSA KV Cache (`LLAMA_QSA_KV_HOST=1`, `LLAMA_QSA_IDX_TYPE=q4_0`):** Keeps the tiny Tier-1 Lightning Indexer (`idx_`) in `eDeviceLocal` VRAM while placing the sparse-attended Tier-2 K/V cache (`q8_0` or `q4_0`) in GPU-accessible pinned host RAM (`GTT`, zero CPU graph splits). Unlocks **256K** (and **512K**) context on 12 GB VRAM with `3/3` 203K-token needle retrieval and `0` ring timeouts.
- **Direct `I32` Sparse Index Path (`LLAMA_QSA_DIRECT_IDX=1`):** Emits compacted `[n_sel, n_tokens]` `int32` KV indices directly from `top_k_mask_i32` (with a 512-element LDS bitonic sort) into Flash Attention when `n_kv >= 8192`, eliminating the `128–256 MiB` `F16` `-inf`/0 mask tensor and `fa_sparse_compact` scan (`TOP_K_MASK` `5.86 -> 0.54 ms`, **`10.8×` faster**).
- **Sparse QSA Flash Attention Prefill + Multi-Token Union-Sparse FA (`LLAMA_QSA_UNION4=1`):** Enables `use_sparse` + GQA for long-context prefill (skipping dense KV dequant/scans over 64K–256K tokens) and groups `G = 4` consecutive query tokens into one `Br = 32` workgroup (`fa_sparse_union4.comp`) over the exact deduplicated union of their selected KV cells (4-bit membership mask packed in bits `24..27`, early-break on `-1`). Cuts `FLASH_ATTN_EXT` at 64K `q8_0` from **`370.1 -> 211.1 ms`**, pushing **`pp65536` (`q8_0`) to `1,011.8 tok/s`** and **203K-token `q8_0` prefill from `363.5 -> 618.3+ tok/s` (`+70%`)**.
- **Lightning Indexer `BT = 32` Prefill Tile:** Adds a prefill-specialized `lightning_indexer_bt32_f32` pipeline (`n_tokens >= 16`, `4×` fewer `idx_` key reloads), cutting `LIGHTNING_INDEXER` at 64K from **`60.2 -> 22.8 ms` (`2.64×`)**.
- **Per-Model GPU-Accessible GTT Expert Offload (`LLAMA_GTT_TENSOR_REGEX`):** Allocates selected MoE expert layers directly in GPU-accessible pinned host RAM (`GTT`, zero CPU graph splits), enabling higher-accuracy quants like **`UD-IQ2_M` (`15.09 GB`, `-0.260` PPL vs `UD-IQ1_M`)** on 12 GB VRAM at **`55.7–58.1 tok/s` decode / `791.5 tok/s` `pp13k`** (with Shard 2 Engram symlinked at `0 GB` extra disk).
- **Qwen4 Kernel & MTP Optimizations:** `DATA_A_IQ1_M` integer-dot `mul_mmq` (`2.9×` faster `IQ1_M MUL_MAT_ID`), `HC_POST_GATE_SIG` (`SIGMOID -> SCALE -> DSV4_HC_POST`, `80/80` hits) and `SCALE_SILU` fusions, half-wave MMVQ packing, and `LLAMA_MTP_HEAD_TOPK` wired into `qwen4exp::graph_mtp`.

### 2. RDNA2 Vulkan Kernels, GDN Replay & Speculative Decoding (All Models)
- **GDN Recurrent Fusions & Direct State Replay (`LLAMA_GDN_IDS=1`):** Direct cache-indexed `GATED_DELTA_NET` (`ggml_gated_delta_net_ext_ids`), `PACKED_ROWS` (`+28%` GDN decode), plus fused `CONV_REPLAY_SILU`, `GDN_STATE_STORE`, `RMS_NORM_SCALE`, `MULTI_CPY4`, and `MUL_FWHT`.
- **RDNA2 Integer-Dot MMQ & MMVQ Tuning:** `QUANT_R_MMQ=2` + SWAR unpack for `Q2_0`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ2_*`, scalar `IQ1_S`/`IQ1_M`/`IQ4_NL`/`NVFP4` MMQ & MMQ_ID shaders, `64×128` (`BS=256`, `WARP=32`) large integer MMQ tile, column-shared `NUM_COLS=2..4` MMVQ, and `Q4_0`/`Q6_K`/`Q2_0` RDNA2 rows/WG tuning.
- **RDNA2 Flash Attention Tuning:** `FA_SCALAR` tight `Br` (`row_split=1`) decode, multi-token GQA batching (`GQA_MULTI_TOK_BIT`), contiguous-block `Q4_0` V-dequant (`+23.9%` FA decode), `shmem_staging` quantized D=128 prefill (`+47.5%` @ 32K), and chunked 64 MiB `f16` dequant for D>=256 >32K.
- **Speculative Decoding & Server:** Per-model `LLAMA_MTP_HEAD_TOPK` and `LLAMA_DFLASH_HEAD_TOPK` vocab pruning, Inkling 2 `DSpark` / `CONV_STEP` / `LOOP_GATE` / `L2_CLIP` / large-WG `ARGMAX` fusions, and `--slot-persist` prompt cache persistence across restarts and router swaps.

### Measured Results on AMD RX 6700 XT (12 GB GDDR6, Vulkan RADV)

| Model / Preset | Context & KV | Decode (MTP/Spec) | Prefill | VRAM | Notes |
|---|---|---:|---:|---:|---|
| **Qwen4-35B-A3B `UD-IQ1_M`** | 256K `q8_0` two-tier | **82.6–88.0 tok/s** (`93.2` greedy) | **1,550–1,651 tok/s** short (`618`–`661` @ 203K) | ~11.9 GiB | 100% GPU MoE, `PPL 4.326`, `3/3` 203K needle |
| **Qwen4-35B-A3B `UD-IQ2_M`** | 256K `q8_0` two-tier | **55.7–58.1 tok/s** | **791.5 tok/s** @ 13K | ~11.8 GiB | 25/40 VRAM + 15 GTT, **`PPL 4.065` (`-0.260`)** |
| **Qwen3.5-9B / Qwen3.8-27B / Bonsai 2.5 27B / Inkling 2 Mini** | 128K–256K | Full RDNA2 GDN + MMQ/MMVQ + spec fusions | +12–47% long-ctx prefill | <12.0 GiB | Bit-exact greedy verified across all presets |

### Key Environment Variables

```bash
# Qwen4 two-tier QSA KV cache + direct sparse indices + G=4 union-sparse FA
LLAMA_QSA_KV_HOST=1
LLAMA_QSA_IDX_TYPE=q4_0
LLAMA_QSA_DIRECT_IDX=1
LLAMA_QSA_UNION4=1

# Per-model GPU-accessible GTT expert offload (zero CPU graph splits)
LLAMA_GTT_TENSOR_REGEX='UD-IQ2_M=blk\.([0-9]|1[0-4])\.ffn_.*_exps'

# GDN direct replay + speculative LM-head top-K vocab pruning
LLAMA_GDN_IDS=1
LLAMA_MTP_HEAD_TOPK='Qwen3.8-27B=65536,Ternary-Bonsai-2.5-27B=65536,Qwen4-35B-A3B=49152'
LLAMA_DFLASH_HEAD_TOPK='Qwen3.5 9B DFlash=65536'
```

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
