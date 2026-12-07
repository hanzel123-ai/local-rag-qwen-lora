# -*- coding: utf-8 -*-
"""
sft_train.py — Qwen2.5 SFT (LoRA/QLoRA) with W&B & TensorBoard
Transformers 4.55.x / TRL 0.21.x / PEFT 0.17.x
"""
import os, math, argparse, inspect, torch, wandb
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType

def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple): logits = logits[0]
    return logits.argmax(dim=-1)

def compute_token_acc(eval_preds):
    pred_ids, labels = eval_preds
    mask = labels != -100
    correct = (pred_ids[mask] == labels[mask]).sum()
    total = mask.sum()
    return {"eval/token_acc": (correct / total).item() if hasattr(correct,"item") else float(correct/total)}

class PPLCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            try: kwargs["trainer"].log({"eval/perplexity": math.exp(metrics["eval_loss"])})
            except Exception: pass

def render_to_text(ex, tok):
    text = tok.apply_chat_template(ex["messages"], add_generation_prompt=False, tokenize=False)
    return {"text": text}

def main(a):
    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "run_started.txt"), "w", encoding="utf-8") as f: f.write("training started\n")
    print(">> write to:", a.output_dir)

    wandb.init(project=os.getenv("WANDB_PROJECT","qwen25-finetune"), job_type="train",
               config={"model":a.model,"epochs":a.epochs,"bsz":a.bsz,"eval_bsz":a.eval_bsz,
                       "grad_accum":a.grad_accum,"lr":a.lr,"max_len":a.max_len,
                       "lora_r":a.lora_r,"lora_alpha":a.lora_alpha,"lora_dropout":a.lora_dropout,"qlora":a.qlora})

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)

    kw = dict(device_map="auto")
    if a.qlora:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    else:
        kw["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    mdl = AutoModelForCausalLM.from_pretrained(a.model, **kw)

    train = load_dataset("json", data_files=a.train_file, split="train").map(lambda ex: render_to_text(ex, tok))
    val   = load_dataset("json", data_files=a.val_file,   split="train").map(lambda ex: render_to_text(ex, tok))

    peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                          bias="none", task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

    # ---- SFTConfig version-adaptive ----
    params = set(inspect.signature(SFTConfig).parameters)
    cfg = dict(output_dir=a.output_dir, num_train_epochs=a.epochs,
               per_device_train_batch_size=a.bsz, per_device_eval_batch_size=a.eval_bsz,
               gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
               lr_scheduler_type="cosine", warmup_ratio=a.warmup,
               logging_steps=a.logging_steps, eval_strategy="steps", eval_steps=a.eval_steps,
               save_strategy="steps", save_steps=a.save_steps, save_total_limit=2,
               fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
               gradient_checkpointing=not a.no_gc, report_to=["wandb","tensorboard"],
               logging_dir=os.path.join(a.output_dir,"runs"))
    if "max_seq_length" in params: cfg["max_seq_length"]=a.max_len
    elif "max_length" in params:   cfg["max_length"]=a.max_len
    if "packing" in params: cfg["packing"]=True
    if "dataset_text_field" in params: cfg["dataset_text_field"]="text"
    sft_cfg = SFTConfig(**cfg)

    # ---- Trainer ----
    # Guard: with too few samples for one optimizer step, LoRA B stays at its zero init and nothing is learned
    steps = math.floor(len(train) * a.epochs / (a.bsz * a.grad_accum))
    if steps < 1:
        raise SystemExit(f"Only {len(train)} training samples: {a.epochs} epoch(s) with bsz={a.bsz} x grad_accum={a.grad_accum} "
                         "gives 0 optimizer steps, so the adapter would not change. Add data or lower --grad_accum.")

    # TRL >= 0.12 renamed `tokenizer` to `processing_class`
    tok_key = "processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer"
    tkw = dict(model=mdl, peft_config=peft_cfg,
               train_dataset=train, eval_dataset=val, args=sft_cfg,
               compute_metrics=compute_token_acc, preprocess_logits_for_metrics=preprocess_logits_for_metrics)
    tkw[tok_key] = tok
    if "packing" not in params: tkw["packing"]=True
    if "dataset_text_field" not in params: tkw["dataset_text_field"]="text"
    if "max_seq_length" not in params and "max_length" not in params: tkw["max_seq_length"]=a.max_len
    trainer = SFTTrainer(**tkw)
    trainer.add_callback(PPLCallback())

    # warm save: 即使训练崩了也能留下结构
    try: trainer.model.save_pretrained(a.output_dir)
    except Exception: pass

    try:
        trainer.train()
    finally:
        trainer.save_model(a.output_dir)  # 必定落盘 LoRA：adapter_config.json / adapter_model.safetensors

    try:
        art = wandb.Artifact(name=os.path.basename(a.output_dir), type="model")
        art.add_dir(a.output_dir); wandb.log_artifact(art)
    except Exception as e:
        print("wandb artifact skipped:", e)
    wandb.finish()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train_file", default="data/train.jsonl")
    ap.add_argument("--val_file",   default="data/val.jsonl")
    ap.add_argument("--output_dir", default="outputs/lora-qwen25")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--eval_bsz", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--no_gc", action="store_true")
    main(ap.parse_args())
