# llm-kv-tiers: KV-cache offload tiers for LLM inference

**When an LLM server sees the same long prompt prefix again, is it faster to reload the saved KV cache from storage or to recompute it on the GPU?**

A storage question applied to LLM inference. Companion to [omics-storage-bench](https://github.com/kallatavinash/omics-storage-bench), which asks the same question for genomics pipelines. [vLLM](https://github.com/vllm-project/vllm) serves the model. [LMCache](https://github.com/LMCache/LMCache) stores KV for each 256-token chunk in CPU memory, local NVMe or EBS, and loads it back when the same prefix shows up again. Each prompt is sent twice. The first request computes the KV cache from scratch (prefill). The repeat request loads it from the tier under test. The metric is time to first token (TTFT).

**Setup:** AWS g6.xlarge (1x NVIDIA L4 24 GB, 4 vCPU, 16 GB RAM), On-Demand, us-east-2. Qwen2.5-7B-Instruct (bf16). vLLM 0.31.0, LMCache 0.5.9 (multi-process server). The KV cache takes 57,344 bytes per token, so a 16K-token prompt carries about 0.93 GB of KV.

## Results: TTFT for a repeated 16K-token prompt

| Tier | Where the KV comes from | Repeat TTFT | vs recompute |
|---|---|---|---|
| none | recomputed on the GPU (prefill) | 4,726 ms | 1.0x |
| gpu | vLLM prefix cache in GPU memory | 111 ms | 43x faster |
| cpu | LMCache, pinned host DRAM | 232 ms | 20x faster |
| nvme (warm) | LMCache file tier on local NVMe, served from the Linux page cache | 395 ms | 12x faster |
| nvme-cold | local NVMe instance store, O_DIRECT (page cache bypassed) | 1,348 ms | 3.5x faster |
| ebs-cold | EBS gp3 root volume (default 125 MB/s), O_DIRECT | 6,312 ms | **1.3x slower** |

The full grid (2K, 8K and 16K prompts, first and repeat) is in [`results/kv_tiers_l4.csv`](results/kv_tiers_l4.csv). nvme-cold was run three times, and its 16K repeat varied by under 1% (1,341 to 1,354 ms).

## What it shows

- **Break-even bandwidth.** Offloading only pays if the tier delivers KV faster than the GPU can recompute it. Here that is 0.93 GB / 4.7 s ≈ **200 MB/s**. Local NVMe clears the bar, and default gp3 does not.
- **The device numbers match the timings.** `iostat` during the cold runs showed:
  - NVMe peaked at 715 MB/s, serving parallel 128 KB reads. That accounts for the 1.35 s (0.93 GB / 0.715 GB/s ≈ 1.3 s, plus the GPU path).
  - EBS ran flat at exactly 125 MB/s, with 256 KB requests. That is the gp3 default throughput cap, not a drive or software limit.
- **"Disk" results can be DRAM in disguise.** The first NVMe run (395 ms) was served almost entirely from the page cache: `fincore` showed all 1.51 GB of KV files resident in memory. A cold measurement needs O_DIRECT or a dropped cache, plus device-level evidence.
- **Benchmark tools can understate the drive.** Single-job `fio` (1 MB blocks, queue depth 16) measured the NVMe at 450 MB/s. LMCache's parallel 128 KB reads got 715 MB/s from the same device. Measure with the real access pattern.

## Caveats

- Some cold repeats are faster than the device can explain: the 2K and 8K NVMe rows, and EBS at 16K (6.3 s measured vs about 7.1 s for a pure load at 125 MiB/s). The vLLM log rules out recompute: on the 16K EBS repeat only about 11 tail tokens were computed, so every chunk was a cache hit. The LMCache lookup took 6,088 ms of the 6,312 ms TTFT, which means the repeat was waiting on disk reads. The likely cause of the gap is write-behind. Disk writes are slow (NVMe about 224 MB/s, EBS at most 125 MiB/s), so a few chunks were probably still in the DRAM buffer when the repeat arrived. The 16K NVMe row matches the device math and is the headline. The client already waits 3 s between first and repeat. The next run lengthens that so the writes finish first.
- vLLM ran with `VLLM_USE_FLASHINFER_SAMPLER=0`, after a FlashInfer JIT compile failure. LMCache fell back to PyTorch copies because its compiled `cuda_ops` was missing. Both may add overhead to the offload tiers. Neither affects prefill.
- LMCache stores only full 256-token chunks, so up to 255 tail tokens are recomputed on every repeat.
- Warm EBS was not run, because it takes the same page-cache path as warm NVMe.
- This is a single node with one request at a time. Concurrency, and gp3 with provisioned throughput, are next.

## Lab 2: what does splitting prefill and decode cost?

**Question:** In disaggregated serving, one GPU computes the prompt (prefill) and another generates the answer (decode). The KV cache has to move between them. How much time does that hop add, and what limits it?

**Setup:** two AWS g6.xlarge (1x L4 each), same AZ, 10 Gb/s network, plain TCP (no RDMA, no GPUDirect). vLLM 0.31.0 with NixlConnector (NIXL 1.4.1, UCX over TCP), `kv_role kv_both` on both nodes, vLLM's `toy_proxy_server.py` in front. Same model and client as Lab 1 (`client/ttft_bench.py --url ...`). Each prompt is sent twice: "first", then "repeat".

### Results: TTFT for a 16K-token prompt (0.93 GB of KV in BF16)

| Run | KV dtype | Attention kernel | TTFT first / repeat | Added by the split |
|---|---|---|---|---|
| colocated | BF16 | FLASH_ATTN | 4,900 / 4,910 ms | - |
| split (P -> D) | BF16 | FLASH_ATTN | 7,120 / 8,090 ms | +2.2 to 3.2 s (+45-65%) |
| colocated | BF16 | TRITON_ATTN | 6,650 / 6,650 ms | - (kernel control) |
| colocated | FP8 | TRITON_ATTN | 6,410 / 6,420 ms | - |
| split (P -> D) | FP8 | TRITON_ATTN | 7,640 / 8,520 ms | +1.2 to 2.1 s (+19-33%) |

2K and 8K rows are in [`results/kv_pd_l4.csv`](results/kv_pd_l4.csv). Rows tagged `-invalid` are runs where the requested attention backend was silently ignored; they are kept for the record and excluded above.

### What it shows

- **The network link was not the limit.** `iperf3` measured 9.94 Gb/s with 4 flows and 4.96 Gb/s on a single flow (AWS caps a single flow at about 5 Gb/s). The KV transfer sustained only about 300 MB/s (2.4 Gb/s): `sar` on the decode node saw 216-432 MB/s received, and `nvidia-smi dmon` on the prefill node saw 245-527 MB/s of PCIe transmit with the GPU at about 8% SM use.
- **The copies were the limit.** Without RDMA, each KV block is staged GPU -> host memory -> TCP socket -> host memory -> GPU. That path, not the NIC, sets the rate.
- **Against Lab 1's break-even.** Lab 1 found that reloading KV beats recomputing it above about 196 MB/s. This TCP path runs at about 1.5x that rate, so used as a remote KV reload tier it would only just beat recomputing.
- **FP8 KV halves the bytes and roughly halves the added time.** But on the L4, FP8 KV forced the Triton attention kernel, which is 36% slower at prefill than FLASH_ATTN here. Total TTFT with FP8 did not drop; the transfer cost did.
- **The fabric sets the tax (line-rate estimates, 0.94 GB ÷ link speed).** TCP measured 2,220 ms; RDMA at 10 Gb/s ~780 ms; RDMA at 400 Gb/s ~19 ms; NVLink in one rack ~1 ms. On a GPU prefix-cache hit (111 ms reload, Lab 1) the hop is 95% of TTFT over TCP, ~88% at 10 Gb/s RDMA, ~15% at 400 Gb/s, ~1% on NVLink. Real paths run below line rate, as the TCP result shows.
- **Why disaggregate at all, and what it implies for sizing.** Splitting is done so decode GPUs never stall behind long prefills and the two phases scale separately, not to speed up a single request. The KV hop is the tax. To keep it under 10% of TTFT at 16K, the path must deliver about 1.9 GB/s of KV per in-flight request (0.93 GB in 0.49 s; estimate), about 6x what TCP staging delivered here, and that need multiplies with concurrent requests. This lab prices the cost only. The client stops at the first token, so decode speed (time per output token) and the benefit under mixed load are not measured; that needs concurrent users (Lab 3).
- **The added time is transfer time.** Fitting the BF16 first-request deltas at 2K, 8K and 16K gives about 2.3 s per GB of KV moved plus about 0.1 s fixed (estimate). Effective rate: 0.93 GB in 2.22 s ≈ 420 MB/s (first), in 3.18 s ≈ 290 MB/s (repeat), matching `sar` on the decode node. FP8 shows a larger fixed part (about 0.4 s). Likely limit: UCX over TCP stages GPU memory through host bounce buffers with CPU-driven copies on a 4-vCPU instance; CPU was not captured, so this is a hypothesis (add `mpstat` next time).

### Caveats

- Prefix caching was off (`--no-enable-prefix-caching`), so "first" and "repeat" are two samples of the same cold path (full prefill on P, then the hop), not a cache hit. This keeps the hop the only variable; the hop size does not depend on P's cache, since P ships all KV unless D already holds the prefix. Production setups leave prefix caching on; Lab 3 will keep it on and control hits with unique vs shared-prefix prompts.
- Single request at a time, one P and one D node. Concurrency is the next lab.
- The split "repeat" is about 0.9 s slower than "first" at 16K, in both BF16 and FP8. Not yet explained.
- vLLM ran with `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer JIT failure, as in Lab 1). FP8 on the L4 defaults to the FlashInfer attention backend, which also failed to JIT-compile, so FP8 runs use `--attention-backend TRITON_ATTN`. The `VLLM_ATTENTION_BACKEND` environment variable is ignored in vLLM 0.31.
- The natural next step is RDMA (EFA with GPUDirect), which on AWS needs g6.8xlarge or larger.

## Reproduce

See [RUNBOOK.md](RUNBOOK.md) for the exact commands. In short: launch a g6.xlarge with the AWS Deep Learning AMI, install vLLM and LMCache, then for each tier start an LMCache server and vLLM, and run `python client/ttft_bench.py --tier <name>`. Results are appended to `~/results.csv`.

## Repo layout

```
client/ttft_bench.py      TTFT client (streams one token, records time to first token)
results/kv_tiers_l4.csv   all runs: tier, prompt tokens, first/repeat, TTFT in ms
results/kv_pd_l4.csv      Lab 2: colocated vs split (P/D) TTFT
RUNBOOK.md                setup and per-tier commands as actually run
```
