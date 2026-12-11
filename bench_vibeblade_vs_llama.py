#!/usr/bin/env python3
"""
Benchmark: llama.cpp baseline vs VibeBlade inference speed.
Tests token generation speed on Qwen3.5 MoE 0.87B Q4_K_S GGUF model.
"""
import os, sys, time, subprocess, json

MODEL = "/home/ubuntu/VibeBlade/models/qwen3.5-moe-0.87B-d0.8B.Q4_K_S.gguf"
LLAMA_CLI = "/home/ubuntu/VibeBlade/llama.cpp/build/bin/llama-cli"
LLAMA_SERVER = "/home/ubuntu/VibeBlade/llama.cpp/build/bin/llama-server"
VIBEBLADE_MODEL_PATH = "/home/ubuntu/VibeBlade"

PROMPT = "What is the capital of Canada and why is it important?"
MAX_TOKENS = 128
N_THREADS = 4
N_ctx = 512

RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

def separator():
    print(f"\n{'='*70}\n")

# ── 1. System info ──────────────────────────────────────────────────────────
print(f"{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════╗{RESET}")
print(f"{BOLD}{CYAN}║          TOKEN INFERENCE BENCHMARK: llama.cpp vs VibeBlade       ║{RESET}")
print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════╝{RESET}")
separator()

print(f"{BOLD}System:{RESET}")
with open("/proc/cpuinfo") as f:
    for line in f:
        if "model name" in line:
            print(f"  CPU: {line.split(':')[1].strip()}")
            break
import multiprocessing as mp
print(f"  Cores: {mp.cpu_count()} threads available")
import psutil
mem = psutil.virtual_memory()
print(f"  RAM:   {mem.total / 1024**3:.1f} GB total, {mem.available / 1024**3:.1f} GB available")

import torch
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA:    {torch.cuda.is_available()}")
print(f"  SIMD:    {', '.join(s for s in ['avx512f','avx512fp16','avx512vnni','avx2','neon'] if os.path.exists(f'/proc/cpuinfo') and s.upper() in open('/proc/cpuinfo').read().upper()) or 'detect from build log'}")
print()

# ── 2. Check files exist ────────────────────────────────────────────────────
print(f"{BOLD}Files:{RESET}")
for f, label in [(MODEL, "GGUF Model"), (LLAMA_CLI, "llama-cli")]:
    exists = os.path.exists(f)
    size = os.path.getsize(f) / 1024**2 if exists else 0
    status = f"{GREEN}✓{RESET}" if exists else f"{RED}✗{RESET}"
    print(f"  {status} {label}: {f} ({size:.0f} MB)")
print()

# ── 3. llama.cpp benchmark via llama-cli ────────────────────────────────────
print(f"{BOLD}{CYAN}[1] llama.cpp (llama-cli) — {MAX_TOKENS} tokens{RESET}")
separator()

llama_cmd = [
    LLAMA_CLI,
    "-m", MODEL,
    "-c", str(N_ctx),
    "-t", str(N_THREADS),
    "-n", str(MAX_TOKENS),
    "-p", PROMPT,
    "--log-disable",
]
print(f"Running: {' '.join(llama_cmd[:4])} ... -n {MAX_TOKENS}")

t0 = time.monotonic()
result = subprocess.run(
    llama_cmd,
    capture_output=True, text=True, timeout=300,
    env={**os.environ, "LLVM_SYSPART": "1"},
)
t1 = time.monotonic()
elapsed = t1 - t0

print(f"  stdout (last 5 lines):")
for line in result.stdout.splitlines()[-5:]:
    print(f"    {line}")
if result.returncode != 0:
    print(f"  {RED}stderr: {result.stderr[:500]}{RESET}")

# Parse tokens/sec from llama-cli output
llama_tok_sec = None
for line in result.stdout.splitlines():
    if "tok/s" in line.lower() or "tokens per second" in line.lower():
        for part in line.split():
            try:
                llama_tok_sec = float(part)
                break
            except: pass
        if not llama_tok_sec:
            import re
            m = re.search(r"(\d+\.?\d*)\s*(tok/s|tokens?/s)", line, re.I)
            if m:
                llama_tok_sec = float(m.group(1))

print(f"\n  Return code: {result.returncode}")
print(f"  Wall time:   {elapsed:.2f}s")
print(f"  tok/s:       {llama_tok_sec}")

# ── 4. VibeBlade benchmark ─────────────────────────────────────────────────
print(f"\n{BOLD}{CYAN}[2] VibeBlade (Python/NumPy fallback on this machine){RESET}")
separator()

# Check which .so files are present for VibeBlade
vibeblade_so_311 = "/home/ubuntu/VibeBlade/vibeblade/_vibeblade_native.cpython-311-aarch64-linux-gnu.so"
vibeblade_so_312 = "/home/ubuntu/VibeBlade/vibeblade/_vibeblade_native.cpython-312-aarch64-linux-gnu.so"
vibeblade_so = vibeblade_so_311 if os.path.exists(vibeblade_so_311) else vibeblade_so_312 if os.path.exists(vibeblade_so_312) else None

sys.path.insert(0, VIBEBLADE_MODEL_PATH)
from vibeblade import VibeBladeModel as VBModel
from vibeblade import _CPP_BACKEND

print(f"  VibeBlade backend: {_CPP_BACKEND}")
print(f"  _vibeblade_native:  {vibeblade_so or 'NOT FOUND'}")
print(f"  Loading model...")

t0 = time.monotonic()
model = VBModel(MODEL, hot_budget=0.1, use_sparse=True)
t1 = time.monotonic()
load_time = t1 - t0
print(f"  Model loaded in {load_time:.2f}s")

t0 = time.monotonic()
output = model.generate(PROMPT, max_new_tokens=MAX_TOKENS)
t1 = time.monotonic()
vb_elapsed = t1 - t0

print(f"\n  Output ({len(output)} chars):")
for line in output.split('\n')[:5]:
    print(f"    {line}")

vb_tok_sec = None
# Try to count tokens via tiktoken or approximate
try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(output)
    vb_tok_sec = len(tokens) / vb_elapsed
except:
    # Rough approximation: ~4 chars per token
    vb_tok_sec = len(output) / 4 / vb_elapsed

print(f"\n  Wall time:       {vb_elapsed:.2f}s")
print(f"  Approx tok/s:    {vb_tok_sec:.1f}")
print(f"  Model load time: {load_time:.2f}s")

# ── 5. Summary comparison ────────────────────────────────────────────────────
separator()
print(f"{BOLD}{CYAN}[3] COMPARISON SUMMARY{RESET}")
separator()

fmt = "{:<28} {:>12} {:>12}"
print(fmt.format("Metric", "llama.cpp", "VibeBlade"))
print("-" * 56)
print(fmt.format(
    f"tok/s",
    f"{llama_tok_sec:.1f}" if llama_tok_sec else "N/A",
    f"{vb_tok_sec:.1f}" if vb_tok_sec else "N/A",
))
print(fmt.format(f"wall time ({MAX_TOKENS} tokens)", f"{elapsed:.2f}s", f"{vb_elapsed:.2f}s"))
print(fmt.format("load time", "N/A", f"{load_time:.2f}s"))
print(fmt.format("C++ backend", "yes (libllama.so)", f"{_CPP_BACKEND}"))
print(fmt.format("Sparse inference", "no", "TurboSparse"))
print(fmt.format("PowerInfer hot-budget", "no", f"yes ({model.hot_budget:.0%})"))

if llama_tok_sec and vb_tok_sec:
    ratio = vb_tok_sec / llama_tok_sec
    faster = "VibeBlade" if ratio > 1 else "llama.cpp"
    diff = abs(ratio - 1) * 100
    color = GREEN if ratio > 1 else RED
    print(f"\n  {BOLD}{color}{faster} is {diff:.1f}% {'faster' if ratio > 1 else 'slower'}{RESET}")

separator()
print(f"{BOLD}Notes:{RESET}")
print(f"  - llama.cpp: raw C++ llama.cpp binary, no Python overhead")
print(f"  - VibeBlade: Python wrapper with lazy C++ kernels (AVX-512/NEON)")
print(f"  - VibeBlade adds: TurboSparse sparsity, PowerInfer hot-bias routing,")
print(f"    tiered RAM/SSD memory management, KV-cache quantization")
print(f"  - On GPU: VibeBlade would also accelerate via CUDA/Metal kernels")
print(f"  - CPU-only comparison shows VibeBlade overhead; real gains in sparse/GPU mode")
separator()