# Qwen3.8 Flash Next on an 8 GiB GPU

The hybrid profile reached a median **15.184 decode tokens/s** in a 4,096-token
slot. The tuned upstream configuration reached **10.494 tokens/s**. Both used
the same **79 input tokens**. During prompt processing the upstream profile was
faster. These measurements describe one workstation and a short, repeated
task after warmup. They do not measure throughput at the end of a full window.

## What was measured

Three blocks used four fresh processes each. The order was U S B F, F B S U,
B U F S. Every row below includes every start, in chronological order within
that profile. Each process generated 257 setup tokens, then two timed replies of
256 tokens each. All 24 timed replies reached the requested limit. The server
counts the first token with prompt processing. Each process contributed 510
decode intervals divided by the sum of its two decode times. This yields
1,530 intervals per profile.

| Profile | Block 1 | Block 2 | Block 3 | Median tok/s | Range tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| U · llama.cpp, 45 CPU MoE layers | 5.296 | 10.494 | 10.525 | 10.494 | 5.296–10.525 |
| S · Siliang, preloaded L2 and hybrid GPU execution | 10.560 | 15.184 | 15.606 | 15.184 | 10.560–15.606 |
| B · Siliang, preloaded host L2 without the GPU expert arena | 7.171 | 8.670 | 8.880 | 8.670 | 7.171–8.880 |
| F · S with the one-miss transfer disabled | 12.104 | 14.899 | 12.513 | 12.513 | 12.104–14.899 |

| Median in seconds | Start to ready | Setup request | Prompt processing | Complete timed request |
| --- | ---: | ---: | ---: | ---: |
| U | 82.355 | 50.907 | 2.650 | 26.956 |
| S | 119.765 | 24.702 | 5.202 | 21.988 |
| B | 112.160 | 110.384 | 4.653 | 34.028 |
| F | 106.542 | 25.258 | 4.664 | 23.831 |

Startup and setup use three observations each. The last two columns use all
six replies per profile. Complete requests include prompt processing and local
HTTP overhead. For S, time to ready varied from 106.278 to 171.787 s and request
time from 21.117 to 32.164 s. For U those ranges were 68.213–97.448 s and
26.471–58.314 s. File-cache state was uncontrolled. The first block includes
slow runs. No runs were removed.

- S had 44.7% higher median decode throughput than U and 18.4% shorter median
  request time. The files, placement and execution paths differ. **This is a
  comparison of complete configurations.**
- S had 75.1% higher median decode throughput than B on the same file. B serves
  experts from ordinary host RAM. S adds pinning, a GPU arena, hybrid
  scheduling and a different prefill path. These changes are coupled.
- S and F differ by one option, `--expert-cache-hybrid-stream-miss`. Its
  median advantage was 21.3%. S was slower in the first block and faster
  in two. A larger sample would be needed to estimate the typical benefit.
- Within each profile all six timed replies had the same token hash. Each
  profile produced a different sequence. This test measures speed and
  repeatability on one prompt. It does not establish accuracy or output
  equivalence.

## Memory and I/O

S and F filled 24,576 expert slots before readiness (46,091,206,656 bytes,
42.926 GiB). The CUDA registration covered 24,618 slots in a 44,032 MiB
budget. The preload completed with zero pending reads. The final source miss
count was still 24,576 after each run. Across all three starts and including
setup, S recorded 560,622 L1 selections and 542,418 L2 selections out of
1,103,040, with zero outside both tiers. The scheduler used 88,530 streamed
transfers. F recorded 544,476 L1 and 558,564 L2 selections with zero uncovered.

The separate per-layer token embedding tensor is about 26.82 GiB. It remains
file-backed and may incur page faults. A zero explicit read count during
generation cannot exclude mapped I/O. Pinned memory is host RAM, and can
also appear in shared GPU memory counters. Do not add these figures together.

| Sampled over process lifetime | U | S | B | F |
| --- | ---: | ---: | ---: | ---: |
| Peak process dedicated GPU MiB | 7,605 | 6,928 | 3,842 | 6,928 |
| Peak process shared GPU MiB | 180 | 44,621 | 554 | 44,621 |
| Minimum available RAM MiB | 22,706 | 22,844 | 23,339 | 23,385 |
| Minimum remaining system commit MiB | 20,036 | 12,532 | 15,616 | 12,635 |

The upstream profile reached 7,909 MiB of **device-wide** usage on the
8,192 MiB GPU, including other allocations. Windows reported page reads
during these runs and up to 14.1% pagefile usage. The sampler cannot attribute
every physical disk read to an individual tensor.

## Reproduction

The machine used Windows 11 x64, Ryzen 5 2600 (6 cores, 12 threads), 80 GiB RAM,
a 2 GiB pagefile, RTX 2070 (8 GiB, driver 610.88) and one SATA SSD for both files.
Both local binaries were built with MSVC 19.44, Ninja, Release, CUDA 13.2,
`CMAKE_CUDA_ARCHITECTURES=75-real`, `GGML_NATIVE=OFF`,
`GGML_BACKEND_DL=ON` and `GGML_CPU_ALL_VARIANTS=ON`. The release packages use
a separate CI build. No LLAMA, GGML or Siliang runtime environment overrides
were set.

- Upstream U used [llama.cpp b11188](https://github.com/ggml-org/llama.cpp/commit/e85e15cf6d810cd1268498c2e5b657bb3ece47bc)
  with the merged UD-Q2_K_XL file, SHA-256
  `f26a5e679710fb4cd048f481ff082d9af9c79fbd640d1867ef58c425518659d7`.
- S, B and F used [Siliang 888f9525a](https://github.com/SpeederX/siliang-engine/commit/888f9525ac9e1cd0a23af310a4aefdbf0355b349)
  with the uniform IQ2_XS expert-major variant, SHA-256
  `3f4d846472e06d990e0a4ed8debb56c652e10cb1f9757e755e1ab658450f45a9`.
  After deinterleaving, 1,222 of 1,224 tensor payloads matched U. The gate
  and up tensors of block 2 use IQ2_XS here and IQ3_XXS in U. A layout
  conversion alone will not reproduce that quantization change.

Set `$Server` to the corresponding llama-server executable and `$Model` to
the GGUF file in PowerShell. Use one fresh process at a time. The automated
runs also passed `--sleep-idle-seconds 12` to unload after the last request.
The examples leave the server awake for interactive use.

### S · hybrid, 4,096 tokens

```powershell
& $Server --model $Model --ctx-size 4096 --batch-size 4096 --ubatch-size 256 `
    --n-gpu-layers 99 --n-cpu-moe 48 --no-op-offload --threads 12 --threads-batch 12 `
    --parallel 1 --ctx-checkpoints 4 --cache-ram 0 --expert-cache-l1-k-decode 0 `
    --expert-cache-prefill-layer-major --no-checkpoint-ubatch --expert-cache `
    --expert-cache-l2-mib 44032 --expert-cache-l2-policy lfu --expert-cache-l1-k 1660 `
    --expert-cache-exchange-r 20 --expert-cache-elevator-p 20 `
    --expert-cache-l1-policy slfu --expert-cache-prefill --expert-cache-hybrid `
    --expert-cache-staging-threads 1 --expert-cache-l2-pinned-mib 44032 `
    --expert-cache-route-stats --expert-cache-memory-report --load-mode none --no-warmup `
    --reasoning off --no-webui -lv 4 --host 127.0.0.1 --port 19931 `
    --expert-cache-hybrid-cost '350.000,650.000,400.000,40.000,900.000,170.000' `
    --expert-cache-decode-l2-retain --expert-cache-hybrid-gpu-skip-cpu `
    --expert-cache-hybrid-activation-only --expert-cache-hybrid-activation-warmup 128 `
    --expert-cache-hybrid-stream-miss --demote-k-hot off `
    --expert-cache-hybrid-pinned-cpu-pct 40 --fit off --expert-cache-l2-preload
```

For F, remove only `--expert-cache-hybrid-stream-miss` from S.

### B · host L2, 4,096 tokens

```powershell
& $Server --model $Model --batch-size 4096 --ubatch-size 256 --n-gpu-layers 99 `
    --n-cpu-moe 48 --threads 12 --threads-batch 12 --parallel 1 --cache-ram 0 --no-warmup `
    --reasoning off --no-webui -lv 4 --host 127.0.0.1 --fit off --no-op-offload `
    --ctx-checkpoints 4 --expert-cache --expert-cache-l2-mib 44032 `
    --expert-cache-l2-policy lfu --expert-cache-roll off --no-expert-cache-prefill `
    --load-mode none --expert-cache-memory-report --expert-cache-l2-preload `
    --ctx-size 4096 --port 19931
```

### U · upstream, 4,096 tokens

```powershell
& $Server --model $Model --batch-size 4096 --ubatch-size 1024 --n-gpu-layers 99 `
    --n-cpu-moe 45 --threads 12 --threads-batch 12 --parallel 1 --cache-ram 0 --no-warmup `
    --reasoning off --no-webui -lv 4 --host 127.0.0.1 --fit off --ctx-checkpoints 4 `
    --ctx-size 4096 --port 19931
```

### Replay the short prompt

From a second terminal at the repository root, run the following command
once after each server becomes ready.

```powershell
python scripts/measure_decode.py qwen
```

The client uses the native completion endpoint with temperature 0, top-k 1,
seed 42, prompt reuse disabled and EOS ignored. The SHA-256 over little-endian
32-bit prompt token IDs was
`498f63da632b18cfa6b129986c8bb191ca9de1983c91d129ecf776cf20c1b778`.

### Exercise recovery

On a fresh S process with a 4,096-token slot, run
`python scripts/measure_decode.py qwen --context 4096`. One run recovered
the code at the beginning of both replies with 3,584 and 3,595 input tokens.
The changed suffix reused 3,580 tokens. An input of 4,104 tokens returned
HTTP 400. The next 79-token request returned all 256 tokens with the same
hash as the six timed S replies. A final request generated 1,536 tokens at
13.268 decode tokens/s. This single synthetic check uses forced lengths.
It tests prefix reuse and recovery, with no scoring of general answer quality.

## Larger window

A 262,144-token slot reserves capacity for a larger history. Running the
79-token task in that slot tests the cost of the new memory placement.
Use the separate growing-prefix exercise below for actual long inputs.

The servers both reported a slot size of 262,144 with Q8_0 K and V. S placed
3,672 MiB of KV on the CPU and reduced K to 1,580. U kept KV on the GPU and
the output projection on the CPU. With the same 79-token protocol and
order S U, U S, S U, all 12 timed replies reached 256 tokens.

| Profile | Block 1 | Block 2 | Block 3 | Median tok/s | Range tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 8.201 | 8.333 | 8.620 | 8.333 | 8.201–8.620 |
| U | 8.490 | 8.577 | 8.437 | 8.490 | 8.437–8.577 |

U was 1.9% faster at the median with overlapping ranges. Complete requests
took a median 35.273 s (34.491–37.448) on S and 33.209 s (32.898–34.114) on U.
The six replies within each configuration shared one token hash. The two
configurations produced different sequences. The smaller-window advantage
did not carry over to these settings.

S served 525,006 selections from L1 and 578,034 from L2 including setup.
All three runs reported zero additional expert misses after preload. Peak
sampled dedicated/shared GPU memory was 7,426/44,631 MiB on S and
7,487/980 MiB on U. Minimum available RAM was 19,991 MiB on S and
36,796 MiB on U. Minimum remaining system commit was 9,254 MiB on S and
34,328 MiB on U. Windows recorded page reads in both profiles. Pagefile
usage peaked at 5.14%.

### S · 262,144 tokens, host KV

```powershell
& $Server --model $Model --ctx-size 262144 --batch-size 256 --ubatch-size 64 `
    --n-gpu-layers 99 --n-cpu-moe 48 --no-op-offload --threads 12 --threads-batch 12 `
    --parallel 1 --ctx-checkpoints 4 --cache-ram 0 --expert-cache-l1-k-decode 0 `
    --expert-cache-prefill-layer-major --no-checkpoint-ubatch --expert-cache `
    --expert-cache-l2-mib 44032 --expert-cache-l2-policy lfu --expert-cache-l1-k 1580 `
    --expert-cache-exchange-r 20 --expert-cache-elevator-p 20 `
    --expert-cache-l1-policy slfu --expert-cache-prefill --expert-cache-hybrid `
    --expert-cache-staging-threads 1 --expert-cache-l2-pinned-mib 44032 `
    --expert-cache-route-stats --expert-cache-memory-report --load-mode none --no-warmup `
    --reasoning off --no-webui -lv 4 --host 127.0.0.1 --port 19931 `
    --expert-cache-hybrid-cost '350.000,650.000,400.000,40.000,900.000,170.000' `
    --expert-cache-decode-l2-retain --expert-cache-hybrid-gpu-skip-cpu `
    --expert-cache-hybrid-activation-only --expert-cache-hybrid-activation-warmup 128 `
    --expert-cache-hybrid-stream-miss --demote-k-hot off `
    --expert-cache-hybrid-pinned-cpu-pct 40 --fit off --no-kv-offload --cache-type-k q8_0 `
    --cache-type-v q8_0 --flash-attn on --expert-cache-l2-preload
```

### U · 262,144 tokens, GPU KV and host output projection

```powershell
& $Server --model $Model --batch-size 512 --ubatch-size 256 --n-gpu-layers 99 `
    --n-cpu-moe 48 --threads 12 --threads-batch 12 --parallel 1 --cache-ram 0 --no-warmup `
    --reasoning off --no-webui -lv 4 --host 127.0.0.1 --fit off --ctx-checkpoints 4 `
    -ot '^output\.weight$=CPU' --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on `
    --ctx-size 262144 --port 19931
```

### Growing prefix

Add `--timeout 54000` to the large-window server command. On a fresh
process, run `python scripts/measure_decode.py qwen --context 262144`.
This test can take many hours. It requests 8,192, 32,768, 65,536, 131,072,
196,608 and 261,120 input tokens with the same early priority record.
The client reports every completed response as JSON, including the input
length, token hashes and cached prefix. Inspect the first words as well as
the code match. The client also requests an altered suffix, an oversized
input and a short recovery. Only completed lengths demonstrate coverage.
