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

## Reproduce

See [RUNBOOK.md](RUNBOOK.md) for the exact commands. In short: launch a g6.xlarge with the AWS Deep Learning AMI, install vLLM and LMCache, then for each tier start an LMCache server and vLLM, and run `python client/ttft_bench.py --tier <name>`. Results are appended to `~/results.csv`.

## Repo layout

```
client/ttft_bench.py      TTFT client (streams one token, records time to first token)
results/kv_tiers_l4.csv   all runs: tier, prompt tokens, first/repeat, TTFT in ms
RUNBOOK.md                setup and per-tier commands as actually run
```
