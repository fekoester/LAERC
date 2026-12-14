# LAERC – Layered Attention-Enhanced Reservoir Language Model

**A GPT-2-tokenized language model with no self-attention: frozen random reservoirs carry the context, and small learned readouts decide what to use.**

[![CI](https://github.com/fekoester/LAERC/actions/workflows/ci.yml/badge.svg)](https://github.com/fekoester/LAERC/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org)
[![arXiv](https://img.shields.io/badge/arXiv-2507.15779-b31b1b.svg)](https://arxiv.org/abs/2507.15779)

<p align="center">
  <img src="results/owt_5m_t4/val_curves.png" width="680" alt="LAERC vs GPT validation loss on OpenWebText">
  <br>
  <em>OpenWebText, GPT-2 BPE, context 1024, ~4.7M non-embedding parameters each, one Kaggle T4. The reservoir model learns
  faster early on; the GPT overtakes it after ~33M tokens. Details in <a href="#results-openwebtext-5m-non-embedding-parameters-context-1024-kaggle-t4-v06">Results</a>.</em>
</p>

LAERC is a small PyTorch language model built from **frozen random reservoirs** and a learned, **content-dependent readout**. There are no self-attention layers. Each layer instead has:
- a fixed random recurrent network (the reservoir) that carries the context
- a learned MLP and gate that decide, token by token, *what* to take from the reservoir state

That readout is the "attention": the model attends to features of a high-dimensional, fading memory of the past, not to individual past tokens.

<p align="center">
  <img src="docs/media/laerc_block.png" width="760" alt="Diagram of one LAERC block">
</p>

**Why:** reservoir computing trains only a readout on top of a fixed dynamical system, which is cheap and works with
physical hardware. This repo tests how far that idea goes as a language model, and how it compares with a GPT of the
same size under identical conditions. It is the code base for the LAERC experiments in Köster & Uchida,
*Reservoir Computing as a Language Model* ([arXiv:2507.15779](https://arxiv.org/abs/2507.15779)).

The repo has a `laerc` package (model, training with validation and resuming, memmapped data) and scripts to:
- tokenize text with the GPT-2 tokenizer
- train
- sample with carried reservoir state
- benchmark against simple baselines

## Quick start

```bash
git clone https://github.com/fekoester/LAERC.git && cd LAERC && pip install -e .
mkdir -p data/raw && curl -L https://raw.githubusercontent.com/fekoester/Shakespeare_Res/main/data/shakespeare.txt -o data/raw/shakespeare.txt
python scripts/prepare_bpe_tokens.py --raw_dir data/raw --out_dir data/shakespeare_bpe1024 --vocab_size 1024
python scripts/train_openwebtext.py --data_dir data/shakespeare_bpe1024 --seq 128 --emb 48 --layers 4 --batch 16 --epochs 10 --steps_per_epoch 1000 --lr 3e-3
```

Full instructions (GPT-2 tokens, sampling, free Kaggle/Colab GPUs, OpenWebText) are in [Installation](#installation) and below.

## The model

Each of the *L* blocks maps the residual stream $x_t \in \mathbb{R}^D$ to a new one:

$$
\begin{aligned}
h_t &= \tanh\!\big(U\,\mathrm{LN}(x_t) + W h_{t-1}\big) && \text{frozen reservoir, } h_t\in\mathbb{R}^{R},\ R = 4D \\
r_t &= e^{s}\,\mathrm{MLP}\big(\mathrm{LN}(h_t)\big) && \text{learned readout of the reservoir state} \\
g_t &= \sigma\big(\mathrm{MLP}(\mathrm{LN}([x_t, r_t]))\big) && \text{content-dependent gate} \\
m_t &= g_t \odot r_t + (1-g_t)\odot x_t \\
y_t &= m_t + \alpha\,\mathrm{FFN}(\mathrm{LN}(m_t)) && \alpha \text{ initialised at 0 (ReZero)}
\end{aligned}
$$

Only $U$ and $W$ are random and frozen. $W$ is scaled to **spectral radius** ρ, which sets how long the reservoir remembers: a perturbation decays like $\rho^t$, so the memory timescale is about $1/\ln(1/\rho)$ tokens. That is roughly 10 tokens at ρ = 0.9 and 100 at ρ = 0.99. Embedding and output weights are tied.

### Multi-timescale reservoir (`--res_leak_min`)

With a single ρ every reservoir unit forgets at about the same rate, so the whole state is spent on one timescale. The leaky variant gives each unit $i$ its own leak rate $a_i$, log-spaced from `res_leak_min` to 1:

$$
h_t = (1-a)\odot h_{t-1} + a \odot \tanh\!\big(U\,\mathrm{LN}(x_t) + W h_{t-1}\big), \qquad a_i \in [a_{\min},\,1]\ \text{log-spaced}
$$

Units with $a\approx 1$ behave like the plain reservoir and keep the last few tokens precisely; units with $a \ll 1$ are near-linear running averages with timescale $\tau\approx 1/a$ that summarise the wider context. Every decade of $\tau$ gets the same number of units. $U$ and $W$ stay frozen and random, and the number of trainable parameters does not change. The recurrence then runs as a Python loop instead of the fused `nn.RNN` kernel, which makes training about 1.8× slower on CPU.

### Geometric depth schedule (`--res_depth_growth`)

Stacking reservoirs makes deeper layers see further back, but only additively. Linearise block $k$ around its operating point as a leaky filter with impulse response $g(t)\propto e^{-t/\tau}$. Each block filters the output of the block below, so the kernels convolve, and block $L$ responds to a token from $t$ steps ago with a gamma kernel:

$$
g_L(t) \;\propto\; t^{\,L-1} e^{-t/\tau}, \qquad \langle t\rangle = L\tau,\quad \sigma_t = \sqrt{L}\,\tau .
$$

So $L$ identical blocks reach about $L\tau$ tokens (500 → 1000 → 1500 …). Block $L$ also mostly holds a band around $L\tau$ rather than everything up to it, while the residual stream keeps the recent tokens. Reaching a context of $T$ tokens this way needs depth that grows linearly in $T$.

`--res_depth_growth g` makes the timescales grow geometrically with depth instead. Block $k$'s leak rates are divided by $g^k$:

$$
a^{(k)}_i = g^{-k}\, a_i, \qquad \tau^{(k)} \in \big[\,g^{k},\; g^{k}/a_{\min}\big]\ \text{tokens},
$$

so the last block reaches about $g^{L-1}/a_{\min}$ tokens, and a context of $T$ needs only $L \approx \log_g T$ blocks. This is the idea behind Clockwork RNNs and dilated convolutions, and, taken to its limit, scale-invariant memories such as HiPPO-LegS and Legendre Memory Units. It combines with `--res_leak_min`: each block keeps its own band of $\log_{10}(1/a_{\min})$ decades, and $g$ shifts that band further back from block to block. Choosing $g \approx 1/a_{\min}$ makes the bands tile without gaps, for example `--res_leak_min 0.1 --res_depth_growth 10`. With `--res_leak_min 1` each block has a single timescale $g^k$, and block 0 stays the fused plain reservoir. Training prints the timescale band of every block, and the default $g = 1$ leaves the model exactly as before.

The effect, measured in a test: perturb the first of 150 tokens in an untrained 4-block model and look at each block's reservoir state at the end.

| block | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| $g = 1$ (plain stack) | 2e-7 | 8e-7 | 1e-6 | 1e-6 |
| $g = 4$ (τ = 1, 4, 16, 64) | 2e-7 | 3e-7 | 5e-3 | 7e-2 |

This makes the *horizon* long, not the *recall* exact. Each block still has a fixed state size $R$, and an echo-state network's linear memory capacity is bounded, $\sum_k \mathrm{MC}_k \le R$. So the further back the context, the coarser the summary: the resolution falls off roughly like $1/t$. Gist and topic survive, but copying an exact token from 50k tokens ago does not. That needs a state that grows with context, such as a KV cache, or a retrieval side channel.

### Linear diagonal reservoir (`--res_mode diag`)

The tanh reservoir has to run one token after another: every step multiplies by the $R\times R$ matrix $W$, and the leaky variant does this in a Python loop. `--res_mode diag` instead uses a frozen **linear** reservoir and writes it directly in its eigenbasis. For a linear reservoir $h_t = W h_{t-1} + U x_t$, diagonalising $W$ gives exactly

$$
\tilde h_t = \lambda \odot \tilde h_{t-1} + \gamma \odot B\,\mathrm{LN}(x_t), \qquad \text{features} = [\,\mathrm{Re}\,\tilde h_t,\ \mathrm{Im}\,\tilde h_t\,] \in \mathbb{R}^{R},
$$

with $R/2$ complex modes. Each mode $\lambda_i = e^{-1/\tau_i + i\theta_i}$ gets a timescale $\tau_i$, log-spaced from 1 token up to $\tau_\rho/a_{\min}$, where $\tau_\rho = 1/\ln(1/\rho)$ and $a_{\min}$ = `res_leak_min`. Under `--res_depth_growth`, block $k$'s whole band is multiplied by $g^k$. (Up to v0.5 the band started at $\tau_\rho$, about 9.5 tokens, so there were no fast modes; see the T4 results below.) The phases are uniform in $[0,\pi]$, and $\gamma_i = \sqrt{1-|\lambda_i|^2}$ gives every mode unit variance however slow it is. $B$, $\lambda$ and $\gamma$ are random and frozen, so the number of trainable parameters is the same as in the tanh model.

Because the recurrence is diagonal and constant, the whole sequence is computed at once (`diag_scan`). Within chunks of 32 tokens it is one small Toeplitz matmul per mode, $\lambda^{\,i-j}$ for $i \ge j$, and a loop over $T/32$ carries chains the chunks. Only non-negative powers of $\lambda$ appear, so it is numerically stable. The work is $O(BTRC)$ with no $R\times R$ matmul at all, compared with $O(BTR^2)$ done sequentially for the tanh reservoir. Incremental generation still carries the state (now complex), and feeding a sequence in pieces gives exactly the same logits.

The trade-off: the reservoir itself is now linear. All the nonlinearity comes from the readout MLP, the gate and the FFN, which is how linear recurrent networks such as S4, LRU and Mamba are built (there with trained rather than frozen dynamics). Linear reservoirs have the largest linear memory capacity, while the tanh reservoir also mixes features nonlinearly. Which of the two matters more for language modelling is an empirical question: `benchmarks/run_benchmark.py` has a `laerc_diag` run.

**Speed.** Measured with `python benchmarks/speed.py` (forward + backward on random tokens). On a 2-core CPU:

| D, L, T, B | FFN only | tanh (fused `nn.RNN`) | tanh leaky (loop) | diag |
|---|---|---|---|---|
| 128, 4, 512, 4 | 16.0k tok/s | 4.7k | 1.5k | 4.6k |
| 64, 4, 1024, 4 | – | 7.4k | 1.7k | 8.9k |

On a CPU, `diag` is 3–5× faster than the leaky reservoir and about as fast as the fused tanh RNN. On a GPU the gap should be much larger, because the tanh path is still $T$ sequential steps per layer while `diag` is a few large parallel kernels. That hasn't been measured yet; `benchmarks/speed.py` prints the numbers for whatever GPU you run it on.

Since everything except the reservoir acts on one token at a time, the model can generate **incrementally**. `sample.py` carries each block's reservoir state forward, so every new token costs one step instead of a pass over the whole sequence (15× faster for 500 tokens on CPU). Feeding a sequence in pieces gives exactly the same logits as feeding it at once, and a test checks this.

## Results: OpenWebText, ~5M non-embedding parameters, context 1024 (Kaggle T4, v0.6)

This uses the same data and tokenizer as the LAERC experiments in Köster & Uchida, *Reservoir Computing as a Language Model* ([arXiv:2507.15779](https://arxiv.org/abs/2507.15779)): OpenWebText with GPT-2 BPE, the full 50,257-token vocabulary. Setup:

- the first 100k documents, 111.8M training tokens and 1.13M validation tokens
- context 1024, batch 8 × 2 accumulation, lr 1e-3 with warmup and cosine decay, fp16 autocast
- 6,000 steps ≈ 98M tokens, about 0.9 epoch, so there is no data repetition
- validation on 40 × 8 windows every 500 steps

Raw logs are in [`results/owt_5m_t4/`](results/owt_5m_t4/).

(Plotted at the top of this page.)

| model | non-embedding params | total (tied embedding) | val loss (nats/token) | val ppl | bits/char | wall time |
|---|---|---|---|---|---|---|
| LAERC `diag`, multiscale leak 0.1…1, geometric depth g = 2 (τ from 1 to 12k tokens over 8 blocks), D = 192, L = 8 | 4.76M | 14.4M | 4.991 | 147 | 1.667 | 69 min |
| GPT, D = 216, L = 8, 4 heads | 4.72M | 15.6M | **4.570** | **96.5** | **1.526** | 62 min |
| *Kaplan et al. 2020, L(N, D) at N = 4.75M, D = 98M* | | | *3.78* | | | |

Bits per character use 4.32 characters per validation token.

- **The LAERC learns faster early on, and the GPT overtakes it after ≈33M tokens.** The LAERC is ahead by 0.12 nats at 8M tokens, and the curves cross at about 33M. From there the GPT keeps improving roughly linearly in log-tokens, while the LAERC flattens out. At 98M tokens the GPT is 0.42 nats ahead. The cheap frozen-reservoir features give fast early gains, and the trained attention wins as data accumulates. That is the same qualitative picture as the paper's comparison.
- **This is not overfitting.** The LAERC's training loss at the end (≈4.90) is close to its validation loss, so it is limited by capacity or representation, not by memorisation as on Shakespeare. The likeliest cause is the linear `diag` reservoir: the leaky tanh multiscale reservoir did better on Shakespeare, but at this size it runs at about 2k tokens/s, which would take about 13 hours here. A fused single-timescale tanh run (≈27k tokens/s) is the cheapest way to tell whether the nonlinearity or the timescale band is what's missing.
- **The Kaplan reference** comes from the scaling law fitted on WebText2, an OpenWebText-like corpus with the same GPT-2 tokenizer and non-embedding N. It assumes large, well-tuned batches and training to convergence. These runs used 16k tokens per step for only 6,000 steps, with no tuning, and both curves are still falling. So the gap to 3.78 mostly reflects the short, small-batch training. The comparison that counts is LAERC versus GPT under identical conditions.
- **Speed:** at T = 1024 and this size, the `diag` LAERC is about 12% slower in wall time than the GPT. The 50k-token output layer dominates both runs.

## Results: Shakespeare, ~200k parameters, 1,024-token BPE

Setup:
- complete works, byte-level BPE with 1,024 tokens trained on the training split (2.4 characters per token)
- D = 48, L = 4, sequence length 128, batch 16, so about 200k trainable parameters *including* the embedding
- 10,000 steps at lr 3e-3, one seed, CPU
- validation on fixed windows of the held-out last 1%; **bits per character** (bpc) is comparable across tokenizers

Reproduce with:

```bash
python scripts/prepare_bpe_tokens.py --raw_dir data/raw --out_dir data/shakespeare_bpe1024 --vocab_size 1024
python benchmarks/run_benchmark.py --data_dir data/shakespeare_bpe1024 --emb 48 --steps 10000 --eval_interval 500 \
    --out results/shakespeare_bpe1024
```

| model | trainable params (all) | non-embedding | best val loss | val perplexity | bits/char |
|---|---|---|---|---|---|
| FFN only (no context) | 153,508 | 104,356 | 4.172 | 64.9 | 2.496 |
| LAERC v0.1 scaling (ρ≈0.47) | 201,512 | 152,360 | 3.628 | 37.6 | 2.171 |
| LAERC, ρ = 0.9 | 201,512 | 152,360 | 3.582 | 35.9 | 2.143 |
| LAERC, ρ = 0.99 | 201,512 | 152,360 | 3.583 | 36.0 | 2.144 |
| **LAERC, multi-timescale** (ρ = 0.9, leak 10⁻³…1) | 201,512 | 152,360 | **3.491** | **32.8** | **2.089** |
| GPT, same width and depth | 168,480 | 119,328 | 3.568 | 35.5 | 2.135 |

![Validation curves, BPE 1024](results/shakespeare_bpe1024/val_curves.png)

- **The multi-timescale reservoir is the best model here:** 2.089 bpc against 2.135 for the GPT and 2.143 for the single-ρ reservoir. It adds 15% to the context gain over the FFN-only model (0.407 vs. 0.353 bpc) and is ahead of every other model at every evaluation from step 1,000 on.
- **Longer memory alone does nothing:** ρ = 0.9 and ρ = 0.99 are identical, and even ρ ≈ 0.47 (about one token of memory) gets most of the way. A plausible reason is capacity: a reservoir with $R$ units holds at most about $R$ dimensions of linearly recoverable history (Jaeger's memory-capacity bound), which with a $D$-dimensional input is only $R/D = 4$ tokens. Raising ρ shifts that budget to older tokens at the expense of recent ones; spreading the leak rates instead divides it over $\log\tau$.
- **The single-ρ LAERC and the GPT are tied** (2.143 vs. 2.135 bpc), and the GPT has 17% fewer parameters.
- **This 200k model beats the 1.56M-parameter one below:** about 2.09–2.14 bpc here against about 2.16 bpc (5.142 nats/token at 3.44 characters per token) for the 20k-vocabulary run, though that run had only 1,200 steps.

Caveats: one seed, the LAERC models have about 20% more trainable parameters than the GPT, and with a 128-token window the slowest units ($\tau \approx 1000$) never reach a steady state. The next checks are more seeds, a parameter-matched GPT and longer sequences.

### Rerun on a GPU (Kaggle T4, v0.5)

The same benchmark and seed, run on a free Kaggle T4 with the two new variants added. The results are in [`results/shakespeare_bpe1024_t4/results.json`](results/shakespeare_bpe1024_t4/results.json). The bpc values use the 2.41 characters per validation token.

| model | best val loss | bits/char | wall time (10k steps) |
|---|---|---|---|
| FFN only | 4.172 | 2.497 | 1.6 min |
| LAERC, ρ = 0.9 (tanh, fused RNN) | 3.581 | 2.143 | 2.8 min |
| LAERC, ρ = 0.99 | 3.583 | 2.144 | 2.8 min |
| **LAERC, multi-timescale** (leak 10⁻³…1) | **3.465** | **2.074** | 31 min |
| LAERC, geometric depth (leak 0.1…1, g = 4) | 3.470 | 2.076 | 31 min |
| LAERC, linear diagonal (`diag`, leak 0.1…1, g = 4) | 3.580 | 2.142 | 3.9 min |
| GPT, same width and depth | 3.569 | 2.136 | 1.2 min |

- **The multi-timescale reservoir is again the best model.** Its margin over the GPT, 0.06 bpc, is slightly larger than on the CPU.
- **Geometric depth is as good as the multi-timescale run, but not better.** With a 128-token window, the per-unit spread up to τ ≈ 1000 already covers all the context there is. Depth scheduling should only matter once the sequence is much longer than one block's timescale band.
- **The linear `diag` reservoir is 8× faster to train than the leaky one, but it loses the multi-timescale gain** and lands where the single-ρ tanh reservoir and the GPT are. A likely cause: under this mapping its fastest mode has τ = τ_ρ ≈ 9.5 tokens, so no mode tracks the last token or two sharply, while the leaky tanh reservoir keeps units with a = 1 that do. Since v0.6 the band starts at τ = 1.
- **The leaky loop leaves the GPU idle.** It ran at 5.4 steps/s, about 10k tiny kernel launches per step. At this size the cost per step barely depends on batch size, so leaky runs on a GPU should use much larger batches.

`benchmarks/speed.py` on the T4 (forward + backward, random tokens, tokens/s):

| D, L, T, B | FFN only | tanh (fused) | tanh leaky (loop) | diag |
|---|---|---|---|---|
| 128, 4, 512, 8 | 188k | 59k | 6k | 107k |
| 256, 8, 1024, 8, fp32 | – | 13k | – | 23k |
| 256, 8, 1024, 8, `--amp` fp16 | 137k | 27k | out of memory | 29k |

`diag` is 18× faster than the leaky loop and 1.7–1.8× faster than the fused tanh RNN in fp32. With fp16 autocast the cuDNN RNN catches up, because `diag` currently keeps its scan in fp32.

### Fixed `diag` and a 5M model at 1024 context (Kaggle T4, v0.6)

**The `diag` fix (#7) works.** With modes starting at τ = 1 token, `laerc_diag` reaches **2.092 bpc** on the 200k / 128-context benchmark, against 2.142 before. That recovers about 70% of the gap to the leaky multiscale reservoir (2.074) at 8× less training time.

**~5M parameters, 1024-token context**, same Shakespeare BPE-1024 data. Both models use batch 16 × 1024, lr 1e-3 and 1,500 steps (≈25M tokens, about 6 passes over the 3.8M training tokens), with validation every 100 steps:

| model | trainable params | best val loss | bits/char | best at step | wall time |
|---|---|---|---|---|---|
| LAERC `diag`, leak 0.1…1, g = 2 (τ from 1 to 12k tokens over 8 blocks), D = 192, L = 8 | 4.95M | 3.560 | 2.130 | 1200, then rising | 14.2 min |
| GPT, D = 216, L = 8 | 4.94M | **3.443** | **2.060** | 1500, still falling | 8.9 min |

- **At this size the corpus is too small for the LAERC, and it overfits.** At step 1200 its training loss is 2.76 nats/token against 3.56 on validation, and validation gets worse from there. The GPT generalises better: it is still improving at step 1500. This is the same pattern as the train–test gap reported in Köster & Uchida, *Reservoir Computing as a Language Model* ([arXiv:2507.15779](https://arxiv.org/abs/2507.15779)). The 5M LAERC is also worse than the 200k one (2.074 bpc), so 3.8M tokens can't support it.
- **Throughput at this size** (`speed.py`, forward + backward, fp32, tokens/s): leaky tanh 2.0k, fused tanh 26.9k, `diag` 31.5k, FFN only 116k. `diag` makes the multiscale and geometric-memory reservoir 16× faster, so a leaky run like this would have taken about 3.5 h instead of 14 min. At T = 1024 the GPT still trains about 1.6× faster in wall time.
- **For reference** (different setups, so read these as orders of magnitude only):
  - The character-level models in the paper above reach 1.67 / 1.73 / 1.81 nats/char, or 2.41 / 2.50 / 2.61 bpc, for transformer / attention-enhanced RC / classic RC. That is at ≤155k parameters, 32-character context, on the same corpus lowercased.
  - nanoGPT's `shakespeare_char` reaches 1.47 nats/char, about 2.12 bpc, with 10.7M parameters on the 1 MB Tiny Shakespeare.

## Results: Shakespeare, GPT-2 vocabulary (v0.2)

Setup:
- complete works (2.7M GPT-2 tokens), compact vocabulary of 20,204 tokens
- D = 64, L = 4, sequence length 128, batch 16
- 1,200 steps at lr 3e-3, one seed, 2 CPU cores, about 9 minutes per model
- validation loss on fixed windows of the held-out last 1%

Reproduce with `python benchmarks/run_benchmark.py --data_dir data/shakespeare_compact`.

| model | trainable non-embedding params (the tied 20,204 × 64 embedding adds 1.29M) | best val loss | val perplexity |
|---|---|---|---|
| FFN only, `--no_reservoir` (no information flows between tokens) | 184k | 5.384 | 217.9 |
| LAERC, v0.1 reservoir scaling (actual ρ ≈ 0.47) | 269k | 5.191 | 179.7 |
| **LAERC, ρ = 0.9** | 269k | **5.142** | **171.0** |
| LAERC, ρ = 0.99 | 269k | 5.145 | 171.5 |
| GPT, same width and depth (4 heads, learned positions) | 208k | 5.295 | 199.2 |

![Validation curves](results/shakespeare/val_curves.png)

- **The reservoirs carry real context.** Going from the context-free FFN to LAERC lowers perplexity from 218 to 171, a 22% reduction.
- **The spectral-radius fix helps:** perplexity drops from 180 to 171. Between ρ = 0.9 and ρ = 0.99 there is no difference at this budget.
- **On this short CPU budget, LAERC beats a small GPT of the same width and depth.** Two caveats: the GPT has about 22% fewer trainable parameters, and its curve is still falling faster at the end. So this is a statement about sample efficiency early in training, not about which architecture wins at scale.

Sample from the ρ = 0.9 model (`--prompt "ROMEO:" --top_p 0.9 --temperature 0.9`):

```text
ROMEO:
[He exits.]

Scene 4
=====

SceneUD  What was all, the people of a world
To see it well to hear thee not.

DUKE, [aside]
Nose man's body, we do in the Duke of the
somes a pertbroius, and the Lord of France.
```

## Installation

```bash
git clone https://github.com/fekoester/LAERC.git && cd LAERC
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e .                      # add ".[openwebtext]" for OpenWebText, ".[dev]" for tests
```

For a CPU-only machine, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first, which is a much smaller download.

## Quick start: Shakespeare

```bash
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/fekoester/Shakespeare_Res/main/data/shakespeare.txt -o data/raw/shakespeare.txt

# tokenize (GPT-2 BPE); --compact_vocab keeps only the ~20k tokens that occur -> 2.5x smaller output layer
python scripts/prepare_gpt2_tokens.py --dataset custom --raw_dir data/raw \
    --out_dir data/shakespeare_compact --val_fraction 0.01 --compact_vocab

# train (validation loss every 500 steps, best.pt kept)
python scripts/train_openwebtext.py --data_dir data/shakespeare_compact \
    --seq 128 --emb 64 --layers 4 --batch 32 --epochs 10 --steps_per_epoch 1000 --lr 3e-3

# sample (best.pt in the run directory, carried reservoir state)
python scripts/sample.py --ckpt_dir checkpoints/laerc_v20204_seq128_d64_L4_R4_RMLP1_FF4 \
    --prompt "ROMEO:" --max_tokens 200 --top_p 0.9 --temperature 0.9
```

For a much smaller model, train a 1,024-token BPE on the text instead of using GPT-2 tokens. The tokenizer is stored in `meta.json` and inside every checkpoint, so `sample.py` decodes it without extra files:

```bash
python scripts/prepare_bpe_tokens.py --raw_dir data/raw --out_dir data/shakespeare_bpe1024 --vocab_size 1024
python scripts/train_openwebtext.py --data_dir data/shakespeare_bpe1024 \
    --seq 128 --emb 48 --layers 4 --batch 16 --epochs 10 --steps_per_epoch 1000 --lr 3e-3 --res_leak_min 1e-3
```

The vocabulary size is read from the dataset's `meta.json`, so `--vocab` doesn't need to be set. The id map travels inside each checkpoint, and `sample.py` uses it to decode compact ids.

A run directory contains:

| file | content |
|---|---|
| `model_step<N>.pt` | checkpoint at the end of each epoch (model, optimizer, scheduler, RNG) |
| `best.pt` | checkpoint with the lowest validation loss |
| `loss_log.csv` | training loss every `--log_interval_steps` |
| `val_log.csv` | validation loss and perplexity every `--eval_interval_steps` |

Continue a run with `--resume path/to/model_stepN.pt`.

### Free GPUs (Kaggle / Colab)

Models with a few million parameters fit easily on the free notebook GPUs, which are a T4 or a P100 with 16 GB. In a Kaggle or Colab notebook with the GPU enabled:

```bash
!git clone https://github.com/fekoester/LAERC.git && cd LAERC && pip install -q -e .
!cd LAERC && python benchmarks/speed.py --emb 256 --layers 8 --seq 1024 --batch 8 --amp
!cd LAERC && mkdir -p data/raw && curl -sL https://raw.githubusercontent.com/fekoester/Shakespeare_Res/main/data/shakespeare.txt -o data/raw/shakespeare.txt
!cd LAERC && python scripts/prepare_bpe_tokens.py --raw_dir data/raw --out_dir data/bpe1024 --vocab_size 1024
!cd LAERC && python scripts/train_openwebtext.py --data_dir data/bpe1024 --amp --res_mode diag \
    --res_leak_min 0.1 --res_depth_growth 4 --emb 256 --layers 8 --seq 512 --batch 32 --epochs 5
```

`--amp` uses bf16 on Ampere and newer GPUs. The T4 and P100 have no bf16, so there it falls back to fp16 with loss scaling; plain bf16 would be emulated and slow on those cards. On Kaggle, write checkpoints under `/kaggle/working` so they survive the session (`--ckpt_dir /kaggle/working/ck`).

## OpenWebText

```bash
python scripts/prepare_gpt2_tokens.py --dataset openwebtext --out_dir data/openwebtext_tokens \
    --val_fraction 0.01 --max_docs 100000
python scripts/train_openwebtext.py --data_dir data/openwebtext_tokens --seq 128 --emb 64 --layers 8 \
    --batch 64 --epochs 5 --steps_per_epoch 2000 --amp      # --amp: bf16 autocast on CUDA
```

Tokens are streamed to disk, so 100k documents (about 113M tokens) need little RAM. Documents are separated by GPT-2's end-of-text token.

## Options

`scripts/train_openwebtext.py --help` lists everything. The main options:

| group | flags |
|---|---|
| data | `--data_dir`, `--seq`, `--vocab` (taken from `meta.json` when present) |
| model | `--emb`, `--layers`, `--resv_mult` (R = mult·D), `--res_mlp_mult`, `--ffn_mult`, `--res_radius`, `--res_scale {radius,norm}`, `--res_leak_min` (< 1: multi-timescale), `--res_depth_growth` (> 1: geometric depth schedule), `--res_mode {tanh,diag}`, `--no_reservoir` |
| optimization | `--batch`, `--accum`, `--lr`, `--weight_decay`, `--grad_clip`, `--beta2`, `--epochs`, `--steps_per_epoch` |
| schedule | `--no_sched`, `--warmup_frac`, `--hold_frac`, `--min_lr_ratio` |
| evaluation | `--eval_interval_steps`, `--eval_batches`, `--resume` |
| hardware | `--amp` (bf16 on Ampere+, fp16 with loss scaling on T4/P100), `--compile` |

Sampling options are `--temperature`, `--top_k`, `--top_p`, `--seed` and `--num_samples`.

## Changes in 0.6

- **`diag` timescales now start at 1 token:** τ runs from 1 to τ_ρ/a_min, times g^k with depth. Before, the band started at τ_ρ ≈ 9.5 tokens, so there were no fast modes.

## Changes in 0.5

- **New: `--res_mode diag`**, a frozen linear reservoir in complex-diagonal form that is computed in parallel over the sequence. On a CPU it is 3–5× faster than the leaky reservoir. It works with `--res_leak_min` and `--res_depth_growth`, and the benchmark has a `laerc_diag` run (results on a T4 above).
- **Faster training loop:** the loss is accumulated on the GPU and read back only every `--log_interval_steps`, instead of syncing on every micro-batch.
- **`--amp` on T4/P100:** it now uses fp16 with loss scaling, because bf16 is only emulated before Ampere. TF32 matmuls are enabled on Ampere and newer.
- **New: `benchmarks/speed.py`** for throughput, and a section on free Kaggle/Colab GPUs.

## Changes in 0.4

- **New: geometric depth schedule.** `--res_depth_growth g` multiplies block *k*'s reservoir timescales by $g^k$, so depth grows like $\log T$ instead of $T$. It is off by default ($g = 1$), and checkpoints that lack the key load unchanged. Training prints the per-block timescales. The benchmark has a `laerc_depth` run (leak 0.1…1, $g = 4$), with results on a T4 above.
- Run names include `leak…` and `G…` when those options are set, so runs with different options no longer share a checkpoint directory.

## Changes in 0.3

- **New: multi-timescale reservoir.** `--res_leak_min` gives each reservoir unit its own leak rate, log-spaced up to 1. U and W stay frozen. It is the best model in the 200k-parameter benchmark above. Feeding a sequence in pieces still gives exactly the same logits, and a test checks this.
- **New: `scripts/prepare_bpe_tokens.py`** trains a small byte-level BPE (e.g. 1,024 tokens) on the training text. The tokenizer travels in `meta.json` and in the checkpoints. The output layer and embedding shrink by 20×.
- **New in the benchmark:** bits per character (comparable across tokenizers), total trainable parameters, a `laerc_multi` run and a plot title that names the tokenizer.
- `tokenizers` is now a dependency, and benchmark checkpoints (`results/*/ckpt/`) are git-ignored.

## Changes in 0.2

- **Fixed: the reservoir's spectral radius.** v0.1 scaled the *spectral norm* to 0.9, which for a random Gaussian matrix leaves a spectral radius of only about 0.47 (memory of about 1.3 tokens). The radius is now scaled exactly. `--res_scale norm` reproduces v0.1, and a test checks this against the original code.
- **Fixed: validation.** `val.bin` was never evaluated. There is now validation loss and perplexity during training, `best.pt` and `--resume`.
- **Fixed: `--beta2` was ignored.**
- **Fixed: checkpoints from `--compile` couldn't be loaded** because of the `_orig_mod.` prefix. Both old and new checkpoints now load.
- **Fixed: data preparation** now separates documents with end-of-text tokens and streams to disk instead of building one Python list.
- **New:**
  - incremental generation with carried reservoir state, plus top-p sampling
  - `--compact_vocab`
  - bf16 autocast on CUDA
  - `tiktoken` added to the requirements
- **New:** pyproject, a benchmark against an FFN-only model and a small GPT, tests and CI.

## Citation

If you use this code, please cite:

```bibtex
@article{koester2026reservoir,
  title   = {Reservoir Computing as a Language Model},
  author  = {K{\"o}ster, Felix and Uchida, Atsushi},
  journal = {Physical Review Applied},
  volume  = {26},
  pages   = {024051},
  year    = {2026},
  doi     = {10.1103/sd11-x3ny},
  note    = {arXiv:2507.15779}
}
```

## Related projects

- [Shakespeare_Res](https://github.com/fekoester/Shakespeare_Res): reservoirs vs. attention-enhanced reservoirs vs. transformers on character-level Shakespeare (the paper's small-scale comparison).
- [AERes](https://github.com/fekoester/AERes): PyTorch library for attention-enhanced reservoir computing (arXiv:2312.16503).
- [Causal-Convolution-Transformer-CCT](https://github.com/fekoester/Causal-Convolution-Transformer-CCT): a GPT with a causal-convolution path in every block.
- [latent-class-priors-lm](https://github.com/fekoester/latent-class-priors-lm): do word-class priors help LM embeddings? A full, partly negative research record.
- [MC_calc](https://github.com/fekoester/MC_calc): nonlinear memory capacity of a reservoir.

## Licence

MIT, see [LICENSE](LICENSE).
