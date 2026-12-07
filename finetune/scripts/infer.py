# -*- coding: utf-8 -*-
import argparse, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel

def load_model(base, adapter=None):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(base, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(base, device_map="auto", torch_dtype=dtype)
    if adapter:
        # 传的是 LoRA 目录 → 叠加适配器
        model = PeftModel.from_pretrained(model, adapter)
    # pad_token 安全兜底
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    model.eval()
    return tok, model

def chat_once(tok, model, prompt, system=None, max_new=256, temperature=0.7, top_p=0.9, do_sample=True, stream=False):
    messages = []
    if system:
        messages.append({"role":"system","content":system})
    messages.append({"role":"user","content":prompt})

    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    gen_kwargs = dict(
        max_new_tokens=max_new, temperature=temperature, top_p=top_p, do_sample=do_sample,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id
    )

    if stream:
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        import threading
        th = threading.Thread(target=model.generate, kwargs=dict(inputs=inputs, **gen_kwargs))
        th.start()
        text = ""
        for chunk in streamer:
            print(chunk, end="", flush=True)
            text += chunk
        print()
        return text
    else:
        with torch.no_grad():
            out = model.generate(inputs, **gen_kwargs)
        # 只取新生成部分
        gen = out[0, inputs.shape[-1]:]
        return tok.decode(gen, skip_special_tokens=True)

def main(a):
    tok, model = load_model(a.base, a.adapter)
    if a.prompt:
        ans = chat_once(tok, model, a.prompt, a.system, a.max_new, a.temperature, a.top_p, not a.no_sample, a.stream)
        print("\nAssistant:", ans)
        return
    # 交互 REPL
    print("Loaded. Type ':q' to quit.")
    while True:
        try:
            q = input("\n>>> ")
        except EOFError:
            break
        if not q or q.strip() in {":q", ":quit", "exit"}:
            break
        ans = chat_once(tok, model, q, a.system, a.max_new, a.temperature, a.top_p, not a.no_sample, a.stream)
        print("Assistant:", ans)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="基座模型或合并后的整模目录")
    ap.add_argument("--adapter", default=None, help="LoRA 目录（可选；若传合并整模则不要传）")
    ap.add_argument("--prompt", default=None, help="单轮问答；不传则进入交互模式")
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--no_sample", action="store_true", help="关闭采样，走贪心/确定性生成")
    ap.add_argument("--stream", action="store_true", help="流式打印生成内容")
    main(ap.parse_args())
