# SanRemes Video Studio — free video generation

**Live:** https://santhoshkumar020.github.io/sanremes-video-studio/

Idea → 6-shot storyboard → downloadable video, ₹0, no sign-up.

## What is actually inside (honest)

| Layer | What it is | Limit |
|---|---|---|
| Director LLM | Trained **from scratch** in `train_llm.py` (word-trigram + backoff, original cinematography corpus, 202,637 tokens, held-out perplexity 2.06). Ships as 64KB `llm-model.json`, sampled in-browser. | Tiny specialist, not ChatGPT. Paired with a deterministic cinematography engine so storyboards are always usable. |
| Transformer LLM | `llm_transformer/` — our full decoder-transformer stack from scratch (BPE, RoPE/RMSNorm/SwiGLU, manual NumPy backprop, SFT, server). Train it on the director corpus: `python3 train_llm.py --export-corpus` | Needs GPU + far more data for quality text. Not the shipped in-browser model. |
| In-browser video | Canvas procedural animation (character, parallax, kinetic captions, camera zoom, music) recorded via MediaRecorder → downloadable WebM/MP4. Runs on any CPU. | Animated style, **not photoreal**. |
| Photoreal pipeline | `pipeline/generate_diffusers.py` (Wan2.1-T2V-1.3B / LTX-Video / CogVideoX via diffusers) + `pipeline/comfyui-wan-workflow.json`. All open-source/open-licence. | Needs a GPU. Free Colab/Kaggle T4 works for Wan 1.3B. CPU-only = hours per second. |

## Techniques used
6-shot structure (hook→problem→solution→proof→offer→CTA), verbatim identity
block per shot for character consistency, camera/lens/lighting grammar,
negative prompts, burned captions, last-frame→first-frame chaining advice,
ffmpeg assembly, approval-first dialogue (nothing sends without a human).

## Retrain the Director LLM
```bash
python3 train_llm.py            # regenerates llm-model.json + prints perplexity
python3 train_llm.py --export-corpus   # corpus for llm_transformer training
```

Built by SanRemes AI Solutions. Free tools only; no paid APIs, no copied models.
