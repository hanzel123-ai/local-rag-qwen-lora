# -*- coding: utf-8 -*-
import os, re, json, argparse
from pathlib import Path
import torch, pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s
def compute_bleu_rouge(preds, refs):
    # 优先用 evaluate；失败则用 sacrebleu + rouge_score（本地）
    try:
        import evaluate
        bleu = evaluate.load("bleu").compute(
            predictions=preds, references=[[r] for r in refs]
        )["bleu"]
        rouge = evaluate.load("rouge").compute(predictions=preds, references=refs)
        return {
            "BLEU": round(bleu, 4),
            "ROUGE-1": round(rouge.get("rouge1", 0.0), 4),
            "ROUGE-2": round(rouge.get("rouge2", 0.0), 4),
            "ROUGE-L": round(rouge.get("rougeL", 0.0), 4),
        }
    except Exception:
        # --- 离线 fallback ---
        from sacrebleu import corpus_bleu
        from rouge_score import rouge_scorer

        # sacrebleu 返回 0~100，转成 0~1 以对齐 evaluate
        bleu = corpus_bleu(preds, [refs]).score / 100.0

        scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)
        r1 = r2 = rl = 0.0
        for p, r in zip(preds, refs):
            sc = scorer.score(r, p)  # 注意：参考在前、预测在后
            r1 += sc["rouge1"].fmeasure
            r2 += sc["rouge2"].fmeasure
            rl += sc["rougeL"].fmeasure
        n = max(1, len(preds))
        return {
            "BLEU": round(bleu, 4),
            "ROUGE-1": round(r1/n, 4),
            "ROUGE-2": round(r2/n, 4),
            "ROUGE-L": round(rl/n, 4),
        }

def _generate(model, tok, messages, max_new=256):
    ids = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
    # Decode only the newly generated tokens, not the prompt/chat template
    return tok.decode(out[0, ids.shape[-1]:], skip_special_tokens=True).strip()

def load_with_adapter(base, adapter=None, dtype=None):
    base_m = AutoModelForCausalLM.from_pretrained(
        base, device_map="auto",
        torch_dtype=dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    )
    if not adapter:
        return base_m
    p = Path(adapter)
    if p.exists():
        # 本地：LoRA 目录 or 合并后的整模目录
        if (p/"adapter_config.json").exists():
            return PeftModel.from_pretrained(base_m, str(p))
        else:
            # 直接当整模载入（比如 merge 过的目录）
            return AutoModelForCausalLM.from_pretrained(str(p), device_map="auto",
                       torch_dtype=dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32))
    else:
        # 远程仓库名
        return PeftModel.from_pretrained(base_m, adapter)

def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base, use_fast=True)
    model = load_with_adapter(a.base, a.adapter)

    ds = load_dataset("json", data_files=a.val_file, split="train")
    if a.limit and a.limit > 0:
        ds = ds.select(range(min(a.limit, len(ds))))

    preds, refs, qs = [], [], []
    for ex in ds:
        ref = next((m["content"].strip() for m in ex["messages"][::-1] if m["role"]=="assistant"), "")
        # Prompt = everything before the reference answer; the generation prompt adds the assistant header
        user_turn = [m for m in ex["messages"] if m["role"]!="assistant"]
        pred = _generate(model, tok, user_turn, a.max_new)
        preds.append(pred); refs.append(ref)
        qs.append(next((m["content"] for m in ex["messages"] if m["role"]=="user"), ""))

    # 指标
    # compute_bleu_rouge falls back to sacrebleu + rouge-score when evaluate cannot download its metrics
    em = sum(int(_norm(p) == _norm(r)) for p, r in zip(preds, refs)) / max(1, len(preds))
    metrics = {"Accuracy(ExactMatch)": round(em, 4), **compute_bleu_rouge(preds, refs), "num_samples": len(preds)}

    # 保存产物
    with open(os.path.join(a.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"user": qs, "reference": refs, "prediction": preds})\
      .to_csv(os.path.join(a.out_dir, "preds.csv"), index=False, encoding="utf-8")
    with open(os.path.join(a.out_dir, "overview.md"), "w", encoding="utf-8") as f:
        f.write("# Eval Overview\n\n")
        for k,v in metrics.items(): f.write(f"- **{k}**: {v}\n")
        f.write("\n---\n**Examples**\n\n")
        for i in range(min(5, len(preds))):
            f.write(f"**Q:** {qs[i]}\n\n**Ref:** {refs[i]}\n\n**Pred:** {preds[i]}\n\n---\n")

    # 可选：W&B
    if a.wandb:
        import wandb
        wandb.init(project=os.getenv("WANDB_PROJECT","qwen25-finetune"), job_type="eval",
                   config={"base": a.base, "adapter": a.adapter, "val_file": a.val_file})
        wandb.log({f"eval/{k}": v for k,v in metrics.items()})
        wandb.log({"eval/preds": wandb.Table(dataframe=pd.DataFrame({"Q":qs,"Ref":refs,"Pred":preds}))})
        wandb.finish()

    print("== metrics =="); print(metrics)
    print(f"Saved → {a.out_dir}/metrics.json, preds.csv, overview.md")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="如 Qwen/Qwen2.5-1.5B-Instruct 或本地路径")
    ap.add_argument("--adapter", default=None, help="LoRA 目录 / 合并整模目录 / 远程repo；可不填")
    ap.add_argument("--val_file", required=True)
    ap.add_argument("--out_dir", default="reports")
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)   # 抽样评测
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(); main(a)
