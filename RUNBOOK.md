# Runbook: Lab 1 as actually run (2026-12-07/08)

## Instance
- g6.xlarge On-Demand (1x L4 24 GB, 4 vCPU, 16 GB RAM), us-east-2a, 100 GB gp3 root.
- AMI: AWS Deep Learning OSS Nvidia Driver AMI GPU PyTorch, Ubuntu 22.04 (driver 580).
- Access via SSM Session Manager. Use one tmux session per terminal tab: `server` for the servers, `lab` for the client.
- The DLAMI already mounts the local NVMe instance store (LVM) at `/opt/dlami/nvme`. Do not mkfs it. Link it instead: `sudo ln -s /opt/dlami/nvme /mnt/nvme`.

## Setup
```
sudo apt-get update && sudo NEEDRESTART_MODE=l apt-get install -y python3.10-venv fio sysstat
python3 -m venv ~/kv && source ~/kv/bin/activate
pip install -U pip && pip install -U vllm lmcache      # ran as vLLM 0.31.0, LMCache 0.5.9
export HF_HOME=/mnt/nvme/hf
export VLLM_USE_FLASHINFER_SAMPLER=0                    # FlashInfer JIT compile crashed on startup
```

## Raw device baseline
```
fio --name=seq --filename=<dir>/fio.dat --rw=read --bs=1M --size=4G --direct=1 --ioengine=libaio --iodepth=16
```
Run once on `/mnt/nvme` (instance store) and once on `~` (EBS root).

## Per tier
Between tiers: stop vLLM (Ctrl-C), then
```
pkill -f "lmcache server"; sleep 3; rm -rf <kvdir>/*; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
```

| Tier | LMCache server | vLLM extra flags |
|---|---|---|
| none | not running | `--no-enable-prefix-caching` |
| gpu | not running | none (vLLM prefix cache on) |
| cpu | `--l1-size-gb 4 --no-l1-use-lazy --eviction-policy LRU --port 5555` | `--no-enable-prefix-caching` + KV config below |
| nvme | `--l1-size-gb 2 --no-l1-use-lazy --eviction-policy LRU --port 5555 --l2-adapter '{"type":"fs","base_path":"/mnt/nvme/kvdisk","use_odirect":false}' --l2-store-policy skip_l1 --l2-prefetch-policy skip_l1` | same |
| nvme-cold | as nvme, with `"use_odirect":true` | same |
| ebs-cold | as nvme-cold, with `"base_path":"/home/ubuntu/kvdisk"` | same |

Start the LMCache server in the background: `nohup lmcache server <flags> > ~/lmcache_<tier>.log 2>&1 &`

vLLM:
```
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 20480 --gpu-memory-utilization 0.90 <extra flags> 2>&1 | tee ~/vllm_<tier>.log
```
KV config for the LMCache tiers:
```
--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"localhost","lmcache.mp.port":5555}}'
```
LMCache 0.5.9 only ships this multi-process connector. vLLM's built-in `LMCacheConnectorV1` fails with this version.

Client, after "Application startup complete":
```
python client/ttft_bench.py --tier <tier>
```
For the cold tiers, capture device stats around the client run:
```
iostat -xm 1 <dev> > ~/iostat_<tier>.txt &      # nvme1n1 = instance store, nvme0n1 = EBS root
python client/ttft_bench.py --tier <tier>
kill %1
```
To check whether a warm run was served from the page cache:
```
find <kvdir> -type f -exec fincore -bn {} + | awk '{r+=$1; s+=$3} END {printf "%.2f of %.2f GB in page cache\n", r/1e9, s/1e9}'
```

## Teardown
Copy `~/results.csv`, the logs and the iostat files to S3, then terminate the instance.
