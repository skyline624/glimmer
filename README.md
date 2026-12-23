<p align="center">
  <img src="docs/assets/banner.svg" alt="Glimmer: a 30-billion-parameter AI, and a whole team of agents, on one graphics card" width="100%">
</p>

<p align="center">
  <img alt="C# / .NET 10" src="https://img.shields.io/badge/C%23-.NET%2010-512BD4">
  <img alt="GPU: RTX 3090, 24 GB" src="https://img.shields.io/badge/GPU-RTX%203090%20·%2024%20GB-76B900">
  <img alt="API: OpenAI compatible" src="https://img.shields.io/badge/API-OpenAI%20compatible-0A7EA4">
  <img alt="Context: 262,144 tokens" src="https://img.shields.io/badge/context-262%2C144%20tokens-F59E0B">
</p>

**Glimmer runs a capable AI assistant entirely on your own computer.** It reads, writes, reasons and looks at images, on a single
gaming graphics card. Nothing you type is sent to a cloud service.

It was also built for a job most local AI software finds hard: **answering many requests at once**. One card can serve dozens of AI
agents, or put a team of them to work on one difficult question.

## Why it matters

| | |
|---|---|
| 🔒 **Private** | The model runs on your machine. The server never fetches anything from the internet. |
| ⚡ **Fast** | Up to **169 tokens per second** for one conversation. A token is a piece of a word, so that is far faster than you can read. |
| 👥 **Made for crowds** | **717 tokens per second** shared by 32 agents, against 188 for llama.cpp in the same test. |
| 📚 **Long memory** | Up to **262,144 tokens** in one conversation, roughly two novels of text. |
| 👁️ **Sees images** | Photos, screenshots and documents. A Full HD picture is read in about one second. |
| 🧠 **Thinks as a team** | Several agents work on the same question, compare answers and argue until they agree. |

## How fast is it?

<p align="center">
  <img src="docs/assets/throughput.svg" alt="Tokens per second. 1 agent: llama.cpp 60, Glimmer 78. 8 agents: 131 and 413. 32 agents: 188 and 717." width="100%">
</p>

Same RTX 3090, same model, real requests over HTTP. llama.cpp (`50283ac0e`) ran with speculative decoding for one agent and
without it, its faster setting, for eight; everything else was left at its defaults, so tuning could narrow the gap.

<details>
<summary><b>More measurements</b></summary>

<br>

Measured directly in the engine, on a warm card limited to 250 W (a stock RTX 3090 is allowed 350 W):

| Simultaneous requests | Total tokens/s | With speculative decoding |
|---:|---:|---:|
| 1 | 51 | **169** |
| 4 | 199 | **380** |
| 8 | 396 | **601** |
| 16 | 708 | **766** |
| 32 | **1,151** | not used |
| 128 | **1,712** | not used |

- **Reading speed:** 2,260 tokens/s on ordinary prompts, 596 tokens/s when filling a 261,120-token context.
- **Accuracy:** picks the same next token as llama.cpp 98 to 99 % of the time over 1,536 positions. Nearly all the differences are near-ties.
- **Processor use:** 0.1 to 0.2 of one CPU core. The graphics card does the work.

Speculative decoding gains depend on the text: predictable text goes faster. Every figure, method and failed experiment is in the
[engineering journal](docs/journal.md) (in French).

</details>

## A team of agents behind one question

Ask an AI a hard question twice and you may get two different answers. Glimmer turns that into an advantage.

```mermaid
flowchart LR
    Q([Your question]) --> S[3 scouts<br/>work separately]
    S -->|they agree| A([One answer])
    S -->|they disagree| T[8 agents search<br/>on their own]
    T --> D[They compare,<br/>challenge, correct]
    D --> A
```

An agent cannot simply follow the crowd: **a change of mind only counts if it names the mistake it found.** You send one request
and get one answer. Simple questions skip the team and are answered directly.

In a first trial on 8 hard maths problems, the team solved **8**, and a single agent solved **6**. It used 4 to 5 times more
tokens to do so. Eight problems are far too few to prove anything, and the method was adjusted using those same problems: take it as
encouraging, not as a benchmark.

The idea was sparked by Hugging Face's [Legion](https://github.com/huggingface/legion). Here it lives inside the engine, so agents
share the memory of the conversation instead of each reading it again.

## Get started

**You need**

- Linux and an NVIDIA RTX 3090. Other 24 GB cards of the same generation or newer may work, but are untested.
- A recent NVIDIA driver. The CUDA toolkit is not needed.
- The [.NET SDK 10.0.400](https://dotnet.microsoft.com/download/dotnet/10.0) and about 20 GB of disk space.

**1. Get the code and build it**

```bash
git clone https://github.com/skyline624/glimmer.git
cd glimmer
./build.sh
```

**2. Download the model** (19 GB, free, no account needed)

```bash
pip install -U huggingface_hub
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF --local-dir models \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

**3. Start it**

```bash
GLIMMER_TIMEOUT=infinity ./run.sh serve
```

**4. Say hello**

```bash
curl http://127.0.0.1:8130/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer",
  "messages": [{"role": "user", "content": "Explain black holes to a ten-year-old."}]
}'
```

To call in the team, use the model name `muse-glimmer-swarm`. Any app that lets you set an OpenAI-compatible address can connect to
`http://127.0.0.1:8130/v1`.

> [!WARNING]
> The server has no password. Keep it on your own machine, and do not expose it to the internet.

## For developers

<details>
<summary><b>API and options</b></summary>

<br>

**Routes:** `/v1/chat/completions` (streaming, parallel tool calls, reasoning in `reasoning_content`, `reasoning_effort`, `logprobs`),
`/v1/completions`, `/v1/models`, `/tokenize`, `/health`, `/ready`, `/metrics`.

**Images:** `image_url` parts as `data:image/...;base64,...` in JPEG, PNG, WebP, GIF (first frame) or BMP. Web addresses are refused on purpose.

**Team:** add `"swarm": true`, a number of agents, or `{"agents", "rounds", "max_tokens", "quorum"}` to a chat request. Progress streams
through `reasoning_content`, and a summary comes back in `swarm`.

| `serve` option | Default | Purpose |
|---|---|---|
| `--model` | `models/…Q4_K.gguf` | model file; the `GLIMMER_MODEL` variable also works |
| `--url` | `http://127.0.0.1:8130` | listening address |
| `--slots` | 128 | simultaneous conversations |
| `--max-context` | 262144 | tokens per conversation |
| `--mixed` | 192 | tokens per pass while answers are streaming: higher reads prompts faster, lower streams more smoothly |
| `--no-draft` | | turns off speculative decoding, frees 1.9 GiB: better above 16 constant agents |
| `--no-vision` | | turns off images, frees 2.3 GiB |
| `--image-tokens` | 4096 | maximum detail per image |

`run.sh` uses the first GPU (`GLIMMER_GPU=1` for the second) and stops after 600 seconds unless `GLIMMER_TIMEOUT` says otherwise.

</details>

<details>
<summary><b>How it works</b></summary>

<br>

- **No AI framework.** No PyTorch, no CUDA toolkit, no C++. The GPU programs (PTX) are generated in C# and compiled by the NVIDIA driver.
  The only third-party library in the engine, SkiaSharp, opens image files.
- **One path for everything.** Each pass mixes prompts and answers from any conversations, so nobody has to wait for someone else's answer to finish.
- **Shared beginnings.** Conversations that start with the same text share its memory without copying it.
- **Compact memory.** The attention cache is stored in INT4 and INT8, following the way Meta trained the model: 130,000 tokens fit in 568 MiB.
- **Exact speculation.** A small draft model proposes several tokens at a time. A proposal is kept only if the main model picks the same token.
- **Checked against others.** Text results are compared with llama.cpp, image results with an independent full-precision calculation.

</details>

<details>
<summary><b>Project layout</b></summary>

<br>

| Path | Contents |
|---|---|
| `src/Glimmer` | engine: GPU kernels, memory, scheduler, tokenizer, vision |
| `src/Glimmer.Cli` | server, agent team, benchmarks and accuracy checks |
| `tests/Glimmer.Tests` | unit tests |
| `docs/journal.md` | design notes, measurements and failures (in French) |

</details>

## Current limits

- One model, [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), on one kind of card.
- No video.
- JSON formats are requested from the model, not enforced.
- Like any AI, it can be confidently wrong. Check what matters.

## License and credits

The model is made by Meta and released under Apache 2.0, with its own
[usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md). It is downloaded separately and is not part of this
repository. This is an independent project, not affiliated with Meta, NVIDIA or Hugging Face.

No open-source license has been chosen for this code yet: you are welcome to read it, but please ask before reusing it.
