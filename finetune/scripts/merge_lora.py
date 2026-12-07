# -*- coding: utf-8 -*-
import argparse, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main(a):
    tok = AutoTokenizer.from_pretrained(a.base, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, device_map="auto")
    peft = PeftModel.from_pretrained(base, a.adapter)
    merged = peft.merge_and_unload()  # 把 LoRA 权重合入基座
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("Merged model saved to:", a.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)      # 例：Qwen/Qwen2.5-1.5B-Instruct 或本地路径
    ap.add_argument("--adapter", required=True)   # 你的 outputs\lora-... 目录
    ap.add_argument("--out", default="outputs/merged-qwen25-1b5")
    main(ap.parse_args())
