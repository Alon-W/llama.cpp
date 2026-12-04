> **This fork (`inkling-rdna2`):** AMD RDNA2 / Vulkan inference fork of `llama.cpp` — heavily tuned for **12 GB RX 6700 XT (gfx1031, RADV)** across **Qwen4-35B-A3B**, **Qwen3.5/3.8 & Ternary Bonsai 2.5 27B**, and **Inkling 2 Mini**. Previous Inkling write-up: [INKLING-RDNA2.md](INKLING-RDNA2.md).

## Fork Optimizations (AMD RDNA2 / Vulkan)

### 1. Qwen4-35B-A3B (`qwen4exp`) — 256K–512K Context & Two-Tier Memory on 12 GB VRAM
- **Two-Tier QSA KV Cache (`LLAMA_QSA_KV_HOST=1`, `LLAMA_QSA_IDX_TYPE=q4_0`):** Keeps the tiny Tier-1 Lightning Indexer (`idx_`) in `eDeviceLocal` VRAM while placing the sparse-attended Tier-2 K/V cache (`q8_0` or `q4_0`) in GPU-accessible pinned host RAM (`GTT`, zero CPU graph splits). Unlocks **256K** (and **512K**) context on 12 GB VRAM with `3/3` 203K-token needle retrieval and `0` ring timeouts.
- **Direct `I32` Sparse Index Path (`LLAMA_QSA_DIRECT_IDX=1`):** Emits compacted `[n_sel, n_tokens]` `int32` KV indices directly from `top_k_mask_i32` (with a 512-element LDS bitonic sort) into Flash Attention when `n_kv >= 8192`, eliminating the `128–256 MiB` `F16` `-inf`/0 mask tensor and `fa_sparse_compact` scan (`TOP_K_MASK` `5.86 -> 0.54 ms`, **`10.8×` faster**).
- **Sparse QSA Flash Attention Prefill + Multi-Token Union-Sparse FA (`LLAMA_QSA_UNION4=1`):** Enables `use_sparse` + GQA for long-context prefill (skipping dense KV dequant/scans over 64K–256K tokens) and groups `G = 4` consecutive query tokens into one `Br = 32` workgroup (`fa_sparse_union4.comp`) over the exact deduplicated union of their selected KV cells (4-bit membership mask packed in bits `24..27`, early-break on `-1`). Cuts `FLASH_ATTN_EXT` at 64K `q8_0` from **`370.1 -> 211.1 ms`**, pushing **`pp65536` (`q8_0`) to `1,011.8 tok/s`** and **203K-token `q8_0` prefill from `363.5 -> 618.3+ tok/s` (`+70%`)**.
- **Lightning Indexer `BT = 32` Prefill Tile:** Adds a prefill-specialized `lightning_indexer_bt32_f32` pipeline (`n_tokens >= 16`, `4×` fewer `idx_` key reloads), cutting `LIGHTNING_INDEXER` at 64K from **`60.2 -> 22.8 ms` (`2.64×`)**.
- **Per-Model GPU-Accessible GTT Expert Offload (`LLAMA_GTT_TENSOR_REGEX`):** Allocates selected MoE expert layers directly in GPU-accessible pinned host RAM (`GTT`, zero CPU graph splits), enabling higher-accuracy quants like **`UD-IQ2_M` (`15.09 GB`, `-0.260` PPL vs `UD-IQ1_M`)** on 12 GB VRAM at **`55.7–58.1 tok/s` decode / `791.5 tok/s` `pp13k`** (with Shard 2 Engram symlinked at `0 GB` extra disk).
- **Qwen4 Kernel & MTP Optimizations:** `DATA_A_IQ1_M` integer-dot `mul_mmq` (`2.9×` faster `IQ1_M MUL_MAT_ID`), `HC_POST_GATE_SIG` (`SIGMOID -> SCALE -> DSV4_HC_POST`, `80/80` hits) and `SCALE_SILU` fusions, half-wave MMVQ packing, and `LLAMA_MTP_HEAD_TOPK` wired into `qwen4exp::graph_mtp`.

### 2. GDN Replay, Graph Fusions & Speculative Decoding (Qwen3.5-9B / Qwen3.8-27B / Ternary Bonsai 2.5 27B)
- **GDN State Replay & Direct Cache Indexing (`6971f5e01`, `0acbc73b1`, `LLAMA_GDN_IDS=1`):** Cherry-picked GDN replay (`#31669`) and added `ggml_gated_delta_net_ext_ids` (CPU + Vulkan) to read state and pending inputs directly from recurrent caches; enabled `PACKED_ROWS` for RDNA2 (`8bed3c52b`, `+28%` GDN decode, `+12%` prefill).
- **GDN / Hadamard Kernel Fusions (`hc37`):**
  - `CONV_REPLAY_SILU` (`73b2150fb`): collapses 5-op GDN conv replay (`GET_ROWS + CONCAT + CPY + TRANSPOSE + CONT + SSM_CONV + SILU`, 240 dispatches/round) into 1 coalesced kernel (`48/48` fired, `-0.82 ms`/MTP round).
  - `GDN_STATE_STORE` (`478fc2c8d`): writes updated GDN state directly into `StateBuf`, eliminating `48× CPY` (`~300–450 MB` VRAM traffic/round, `-0.53 ms`/round).
  - `MUL_FWHT` (`55f13ab05`): fuses Bonsai 2.5's Hadamard sign-flip `MUL -> RESHAPE -> FWHT` into one `fwht.comp` dispatch (`162/162` fused, `+2.1–2.2%` prefill, `+1.3%` `pp4`).
  - `RMS_NORM_SCALE` (`3e88a7105`): fuses `96/96` GDN Q/K L2-norm `RMS_NORM + SCALE` dispatches (bit-exact float32 order).
  - `MULTI_CPY4` (`a65d8635e`): fuses `192 -> 48` GDN `store_inputs(k, v, g, b)` `CPY` dispatches (`-24 MiB` VRAM).
- **Speculative Decoding & Vision Fixes:**
  - Per-model `LLAMA_MTP_HEAD_TOPK` (`f71df58bc`, `df11aa904`) and `LLAMA_DFLASH_HEAD_TOPK` (`d36592aa5`) LM-head vocab pruning for faster MTP/DFlash drafting.
  - M-RoPE vision fix (`aeb46e43f`): allows forward position jumps on DFlash `embd_row` injection (fixes HTTP 500 on vision prompts).
  - **Ternary Bonsai 2.5 27B (`qwen38-27b`) cumulative result:** `c1 66.55 tok/s` (`code 69.63`, greedy `82.1`, MTP round `37.23 ms`), `pp512 388.4`, `115K` 3-needle `3/3 PASS` (`198.8` pp / `45.62` tg, `11,890 MiB` VRAM).

### 3. RDNA2 Vulkan MMQ, MMVQ & Flash Attention Kernels
- **Integer-Dot MMQ / MMQ_ID Shaders:**
  - Added scalar int-dot MMQ/MMQ_ID pipelines for **`IQ1_S`** (`84e54c034`, `+26.5%`), **`IQ1_M`** (`a7f106497`, `2.9×` faster `MUL_MAT_ID`), **`IQ4_NL`** (`42a06fc17`, `53401f6da`), **`NVFP4`** (`5a9bffc5e`, `+7.5%` Inkling prefill), and registered **`IQ1_S`/`IQ2_*`/`IQ3_*` MMQ_ID** (`fe041288b`, `+12.6%` Inkling prefill).
  - RDNA2 `64×128` (`BS=256`, `WARP=32`) large integer MMQ tile (`2ed2d53bc`, `+21%` `Q6_K`, `+18%` `Q2_0`), `64×64` `MUL_MAT_ID` tile (`b5bc996de`), `BK_STEP=2` (`f7f33214b`), `WMITER=2` for `IQ2`/`IQ3` (`279174318`), out-of-range `_ne1` column skip (`de64cfb28`), and `QUANT_R_MMQ=2` + SWAR unpack for `Q2_0`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ2_*` (`7b39bb2bd`, `a88e963f5`, `4834e5559`, `88ab379f8`, `+5.5%` Qwen3.5-9B & Bonsai prefill).
  - RDNA2 `split_k` for under-occupied `MUL_MAT` (`09ccd480b`, GDN f32 `m=48` `-29.6%`) and contiguous/dim0-broadcast fast paths in `mul.comp` (`31118eaba`).
- **RDNA2 MMVQ (Decode & Speculative Verify):**
  - Column-shared A load/dequant across `NUM_COLS=2..4` (`3e22c34ce`, `ad2ad8cdc`, `912b4c401`), `Q2_0` 4×4 B-byte-transpose unpack (`254c3eba0`, 24 → 7 VALU ops) + `8 rows/WG` from `n=4` (`ceb4477b4`, `fb7148cfa`, `0fe35b20d`), `Q6_K` batch MMVQ (`fa9bc6a54`, `d21168bfd`, `+24%` Qwen3.5-9B DFlash), `Q4_K`/`Q4_0` RDNA2 rows/WG tuning (`d28d46729`, `102c53d8d`), `mul_mat_vec_id` `nei1` folding into `WorkGroupID.z` (`610d60708`, `-288` dispatches/step), and AMD 4-subgroup f32 matvec (`6d77e8134`).
- **RDNA2 Flash Attention (`FA_SCALAR`):**
  - Tight `Br` (`row_split=1`) decode for `D=256` (`da2fc91ae`, `+20.9%` `pp4@32K`) and `D=128` (`8cabc4902`), contiguous-block `Q4_0` V-dequant (`072e486d5`, `+23.9%` FA `q4_0` decode), multi-token GQA batching (`06832193a`, `-12.6%` FA), `wave32` `32×16` (`D=256`, `abc7f13c7`, `+32%`) and `32×32` (`D=128`, `55bc8f773`) prefill tiles, `shmem_staging` quantized `D=128` prefill (`d9c1732af`, `6f3d96add`, `+47.5%` Inkling `@32K`), `dequant_q4_0_transpose` (`79b002589`), `128 MiB` `dequant_kv_sz` cap (`99e738d61`), and chunked `64 MiB` `f16` dequant for `D>=256 >32K` (`55ca60892`).

### 4. Inkling 2 Mini + DSpark & Server
- **Inkling 2 Mini Kernel Fusions:** Extended `CONV_STEP` fusion to `1..8` tokens + speculative rollback slots (`cc4a6a232`, `-1.90 ms`/round, `+6.7%` DSpark), `TMAX=4` multi-token `LOOP_GATE`/`LOOP_APPLY` (`6ecaea0f6`), pre-multiply scale into `L2_CLIP` (`cfb3dee1a`, `-96` `MUL`/tok), large-WG `ARGMAX` up to 1024 (`57fbd4797`), DSpark draft graph cleanup (`ff3bf7752`), `ignore_merges` vocab fix (`4b570f7c4`), and `--slot-persist` prompt cache persistence across restarts/router swaps (`852a9da9a`).

### Measured Results on AMD RX 6700 XT (12 GB GDDR6, Vulkan RADV)

| Model / Preset | Context & KV | Decode (MTP/Spec) | Prefill | VRAM | Notes |
|---|---|---:|---:|---:|---|
| **Qwen4-35B-A3B `UD-IQ1_M`** | 256K `q8_0` two-tier | **82.6–88.0 tok/s** (`93.2` greedy) | **1,550–1,651 tok/s** short (`618`–`661` @ 203K) | ~11.9 GiB | 100% GPU MoE, `PPL 4.326`, `3/3` 203K needle |
| **Qwen4-35B-A3B `UD-IQ2_M`** | 256K `q8_0` two-tier | **55.7–58.1 tok/s** | **791.5 tok/s** @ 13K | ~11.8 GiB | 25/40 VRAM + 15 GTT, **`PPL 4.065` (`-0.260`)** |
| **Ternary Bonsai 2.5 27B (`Q2_0` + MTP)** | 128K `q4_0` | **66.6 tok/s** (`82.1` greedy) | **388.4 tok/s** (`198.8` @ 115K) | ~11.9 GiB | `3/3` 115K needle (`45.6` tg), bit-exact |
| **Qwen3.5-9B (`Q6_K` + DFlash)** | 256K `q4_0` | **~137 tok/s** greedy | **~1,015 tok/s** (`pp512`) | <12.0 GiB | M-RoPE vision fixed, bit-exact |
| **Inkling 2 Mini Code (`DSpark`)** | 128K `q4_0` | **~93 tok/s** greedy | **~1,031 tok/s** (`pp512`) | <12.0 GiB | `+47.5%` @ 32K prefill, bit-exact |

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
