# TTFT client used for Lab 1 (exact file that ran on the g6.xlarge, md5 400865e4545e41173e61a7e1836bd973 before this header; + --url flag for Lab 2.)
# Sends three prompts (~2K, ~8K, ~16K tokens) twice each: "first" computes and stores KV, "repeat" measures reuse.
# Tiers ending in "-cold" drop the Linux page cache before the repeat. Output: tier,prompt_tokens,run,ttft_ms
import argparse, csv, json, os, time, requests

p = argparse.ArgumentParser()
p.add_argument("--tier", required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--url", default="http://localhost:8000/v1/completions")
p.add_argument("--out", default=os.path.expanduser("~/results.csv"))
args = p.parse_args()
URL = args.url
SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank. "

def make_prompt(tag, repeats):
    return f"Document {tag}.\n" + SENTENCE * repeats + "\nSummarize this in one line."

def measure(prompt):
    body = {"model": args.model, "prompt": prompt, "max_tokens": 16,
            "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first, prompt_tokens = None, None
    with requests.post(URL, json=body, stream=True) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if first is None and chunk.get("choices"):
                first = time.perf_counter()
            if chunk.get("usage"):
                prompt_tokens = chunk["usage"]["prompt_tokens"]
    return (first - t0) * 1000, prompt_tokens

with open(args.out, "a", newline="") as f:
    w = csv.writer(f)
    for repeats in (150, 600, 1150):
        prompt = make_prompt(f"{args.tier}-{repeats}-{time.time()}", repeats)
        for run in ("first", "repeat"):
            if run == "repeat" and args.tier.endswith("-cold"):
                os.system("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null")
            ms, ntok = measure(prompt)
            w.writerow([args.tier, ntok, run, round(ms, 1)])
            f.flush()
            print(f"{args.tier:9} {ntok:6} tokens  {run:6}  TTFT {ms:8.1f} ms")
            time.sleep(3)
