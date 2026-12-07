# Local RAG Knowledge Base and Qwen2.5 LoRA Fine-Tuning Pipeline

Two pieces of a fully local LLM workflow, built during my AI internship at Business-intelligence of Oriental Nations Corporation Ltd. (东方国信), Jun–Aug 2025, and cleaned up for public release. Everything runs on your own machine: no documents or prompts leave it.

| Part | What it does | Stack |
| --- | --- | --- |
| [`rag/`](rag/) | Turns TXT, PDF and DOCX files into a searchable knowledge base and answers questions with the source passages shown | LangChain, FAISS, Ollama, Qwen2.5, Streamlit |
| [`finetune/`](finetune/) | Supervised fine-tuning of Qwen2.5-Instruct with LoRA, from data preparation to evaluation, inference and weight merging | PyTorch, Transformers, TRL, PEFT, W&B / TensorBoard |

> This repository contains the scripts only, with no company documents or data. Supply your own documents and training set.

## Part 1: Local RAG knowledge base

```
document (txt/pdf/docx) → load → split (500 chars, 50 overlap) → embed (Ollama) → FAISS index
question → embed → top-3 passages → Qwen2.5 via Ollama → answer + source passages
```

```bash
cd rag
pip install -r requirements.txt
ollama pull qwen2.5              # local model served at http://localhost:11434
python ingest.py                 # asks for a document path, builds data/faiss_index
python qa_chain.py               # command-line Q&A
streamlit run web_app.py         # web interface
```

The same `qwen2.5` model is used for embeddings and generation to keep setup to one download. A dedicated embedding model such as `nomic-embed-text` usually retrieves better; change it in all three scripts, then rebuild the index.

## Part 2: Qwen2.5 LoRA fine-tuning

| Script | Purpose |
| --- | --- |
| `scripts/data_prep.py` | Cleans chat-format JSONL (drops empty or incomplete turns) and makes a seeded train/validation split |
| `scripts/sft_train.py` | SFT with LoRA (r=16, α=32, all attention and MLP projections) or 4-bit QLoRA; logs loss, token accuracy and perplexity to W&B and TensorBoard |
| `scripts/eval_report.py` | Greedy generation on the validation set; exact match, BLEU and ROUGE-1/2/L, with an offline fallback (sacrebleu + rouge-score); writes `metrics.json`, `preds.csv` and `overview.md` |
| `scripts/infer.py` | Single-turn or interactive chat with the base model plus adapter, optional streaming |
| `scripts/merge_lora.py` | Merges the adapter into the base weights for standalone deployment |

Data format, one example per line:

```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

```bash
cd finetune
pip install -r requirements.txt
python scripts/data_prep.py --input data/your_data.jsonl
python scripts/sft_train.py --model Qwen/Qwen2.5-0.5B-Instruct --output_dir outputs/lora-0_5b --epochs 1 --grad_accum 8
python scripts/eval_report.py --base Qwen/Qwen2.5-0.5B-Instruct --val_file data/val.jsonl                                  # baseline
python scripts/eval_report.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/lora-0_5b --val_file data/val.jsonl      # fine-tuned
python scripts/infer.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/lora-0_5b --prompt "What is self-attention?"
```

Start with the 0.5B model to check the pipeline, then move to 1.5B. On Windows, skip `--qlora`, as bitsandbytes support there is limited.

### Troubleshooting notes from the original setup

- **Training data saved as "UTF-8 with BOM"** breaks JSON parsing. `data_prep.py` reads with `utf-8-sig`; save other files as plain UTF-8.
- **Model downloads cut off** (WinError 10054 / SSL errors): download once with `huggingface_hub.snapshot_download` and pass the local folder to `--model` / `--base`.
- **`SFTConfig` argument names change between TRL versions** (`evaluation_strategy` → `eval_strategy`, `max_seq_length` → `max_length`, `tokenizer` → `processing_class`). `sft_train.py` checks the installed version.
- **W&B waits for input**: set `WANDB_MODE=offline` (sync later with `wandb sync`) or `WANDB_DISABLED=true`.
- **"pytorch_model.bin not found" during evaluation**: the `--adapter` folder is not a LoRA folder; it must contain `adapter_config.json` and `adapter_model.safetensors`.

## Status

Both parts run end to end. The fine-tuning pipeline was verified on a two-example sample (`finetune/data/sample.jsonl`), which is enough to test the code path but not to measure improvement, so no benchmark results are reported here yet.

Fixes made for this release: evaluation now scores only the generated answer (it previously included the prompt template); evaluation uses the offline metric fallback it already defined; training stops with a clear message when the dataset is too small for a single optimizer step, which would otherwise save an unchanged adapter; imports updated for current LangChain and TRL.
