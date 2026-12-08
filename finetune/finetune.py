#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune.py — فاین‌تیون SLM برای تولید PDDL (LoRA/QLoRA) + استنتاج + ارزیابی.

سه حالت:
    --mode train    آموزش روی data/train.jsonl (اعتبارسنجی روی data/val.jsonl)
    --mode predict  تولید پیش‌بینی روی data/test.jsonl (خروجی: predictions.jsonl)
    --mode all      اول آموزش، بعد پیش‌بینی

طراحی برای Google Colab (T4 16GB) با QLoRA 4-bit.
هیچ مقدار مدلی در این فایل هاردکد نشده که مخصوص یک دامنه باشد؛ مدل پایه با
--model قابل تغییر است و پرامپت‌ها از همان قالب build_dataset.py می‌آیند.

اجرا (Colab):
    !pip install -q transformers peft datasets accelerate bitsandbytes trl
    !pip install -q fast-downward           # برای ارزیابی واقعی (اختیاری، اما توصیه‌شده)
    !python finetune.py --mode all --smoke   # با ۸ نمونه: فقط تست سالم بودن مسیر

اجرا (واقعی):
    !python finetune.py --mode all --epochs 3 --out-dir runs/qwen3b-lora
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# --------------------------------------------------------------- پیش‌فرض‌ها

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEQ_LEN = 3072  # اندازه‌گیری‌شده با قالب چت: میانگین ۱۹۰۶، بیشینه ۲۳۰۳ توکن

SYSTEM_PROMPT_FALLBACK = "تو یک متخصص برنامه‌ریزی نظامی و زبان PDDL هستی."


# --------------------------------------------------------------- ابزار


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"فایل پیدا نشد: {path} — اول build_dataset.py را اجرا کنید.")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_tokenizer_and_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    print(f"⏳ بارگذاری مدل پایه: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant if not args.no_4bit else None,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return tok, model


def encode_example(tok, sample: dict, max_len: int) -> dict:
    """توکنایز کردن با ماسک‌گذاری روی بخش پاسخ (فقط پاسخ مدل آموزش داده می‌شود)."""
    msgs = sample["messages"]
    full_text = tok.apply_chat_template(msgs, tokenize=False)
    prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

    full = tok(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    prompt = tok(prompt_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

    labels = [-100] * min(len(prompt), len(full)) + full[len(prompt) :]
    labels = labels[: len(full)]
    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full)}


# --------------------------------------------------------------- آموزش


def mode_train(args):
    import torch
    from transformers import Trainer, TrainingArguments

    train_rows = read_jsonl(Path(args.data_dir) / "train.jsonl")
    val_rows = read_jsonl(Path(args.data_dir) / "val.jsonl")
    if args.smoke:
        train_rows, val_rows = train_rows[:args.smoke_n], val_rows[:1]
        print(f"🔬 حالت smoke test: train={len(train_rows)} val={len(val_rows)}")

    tok, model = build_tokenizer_and_model(args)

    class DS(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return encode_example(tok, self.rows[i], args.max_len)

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for b in batch:
            n = maxlen - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [pad] * n)
            out["labels"].append(b["labels"] + [-100] * n)
            out["attention_mask"].append(b["attention_mask"] + [0] * n)
        return {k: torch.tensor(v) for k, v in out.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = max(1, len(train_rows) // max(1, args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs

    # ── سازگاری نسخه‌ها ────────────────────────────────────────────────
    # transformers 5.x پارامترهای `warmup_ratio` و `evaluation_strategy` را حذف کرده و
    # چند آرگومان دیگر تغییر نام داده‌اند. به‌جای فرض نسخه، آرگومان‌های پشتیبانی‌شده
    # را از خودِ TrainingArguments می‌پرسیم و در صورت نبود، معادل را می‌سازیم.
    import inspect
    from transformers import TrainingArguments as _TA

    _accepted = set(inspect.signature(_TA.__init__).parameters)
    # نسخه‌های قدیمی‌تر امضا ندارند؛ در آن حالت همه را بپذیر
    if not _accepted or _accepted == {"self"}:
        _accepted = set(getattr(_TA, "__dataclass_fields__", {}))

    def _pick(**candidates):
        """اولین کلیدِ پشتیبانی‌شده را برمی‌گرداند."""
        for key, val in candidates.items():
            if key in _accepted:
                return {key: val}
        return {}

    # نسبت warmup → گام، تا در نسخه‌های بدون warmup_ratio هم همان اثر حفظ شود
    _warmup_ratio = 0.05
    _warmup_kwargs = _pick(warmup_ratio=_warmup_ratio, warmup_steps=max(1, int(total_steps * _warmup_ratio)))

    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit",
        report_to=[],
        seed=args.seed,
        **_warmup_kwargs,
        **_pick(
            eval_strategy=("epoch" if val_rows else "no"),
            evaluation_strategy=("epoch" if val_rows else "no"),
        ),
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=DS(train_rows),
        eval_dataset=DS(val_rows) if val_rows else None,
        data_collator=collate,
    )

    print(f"▶️ شروع آموزش: {len(train_rows)} نمونه، {args.epochs} epoch، ~{total_steps} گام")
    t0 = time.time()
    try:
        result = trainer.train()
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda error" in msg:
            raise SystemExit(
                "⛔ حافظهٔ GPU تمام شد. سه راه حل به ترتیب سادگی:\n"
                "  ۱) --max-len 2560 --batch-size 1 --grad-accum 16\n"
                "  ۲) --lora-r 8   (پارامترهای کمتر قابل آموزش = حافظهٔ کمتر)\n"
                "  ۳) --no-4bit را برندارید و مطمئن شوید bitsandbytes نصب است"
            ) from e
        raise
    took = time.time() - t0

    trainer.save_model(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))

    log = {
        "model": args.model,
        "epochs": args.epochs,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_runtime_sec": round(took, 1),
        "train_loss_final": result.training_loss,
        "log_history": trainer.state.log_history,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "max_len": args.max_len,
        "smoke": bool(args.smoke),
    }
    (out_dir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ آموزش تمام شد در {took/60:.1f} دقیقه — ذخیره در {out_dir/'adapter'}")
    print(f"   final loss = {result.training_loss:.4f}")
    return log


# --------------------------------------------------------------- پیش‌بینی


def mode_predict(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = Path(args.out_dir) / "adapter"
    base = str(adapter) if (adapter / "adapter_config.json").exists() else args.model
    tok = AutoTokenizer.from_pretrained(str(adapter) if (adapter / "tokenizer_config.json").exists() else args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    if (adapter / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(adapter))
        print(f"✅ آداپتر بارگذاری شد: {adapter}")
    else:
        print("⚠️ آداپتر پیدا نشد — پیش‌بینی با مدل پایه (baseline) انجام می‌شود")
    model.eval()

    rows = read_jsonl(Path(args.data_dir) / "test.jsonl")
    if args.smoke:
        rows = rows[:args.smoke_n]
    out_path = Path(args.out_dir) / "predictions.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"▶️ پیش‌بینی روی {len(rows)} نمونه")
    with out_path.open("w", encoding="utf-8") as f, torch.no_grad():
        for i, row in enumerate(rows):
            prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            t0 = time.time()
            gen = model.generate(
                **ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            text = tok.decode(gen[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
            f.write(json.dumps({"meta": row["meta"], "prediction": text,
                                "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            print(f"  [{i+1}/{len(rows)}] {row['meta'].get('domain')} → {len(text)} کاراکتر")
    print(f"✅ خروجی: {out_path}")
    print("   گام بعد: python evaluate_pddl.py " + str(out_path))
    return out_path


# --------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description="فاین‌تیون SLM برای تولید PDDL")
    ap.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="runs/model")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=MAX_SEQ_LEN)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--no-4bit", action="store_true", help="خاموش‌کردن کوانتیزاسیون (نیازمند حافظهٔ بیشتر)")
    ap.add_argument("--smoke", action="store_true", help="اجرای آزمایشی روی چند نمونه")
    ap.add_argument("--smoke-n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("=" * 70)
    print(f"مدل: {args.model} | حالت: {args.mode} | max_len: {args.max_len}")
    for mod in ("torch", "transformers", "peft", "datasets", "bitsandbytes", "accelerate"):
        try:
            m = __import__(mod)
            print(f"  {mod:12s} {getattr(m, '__version__', '?')}")
        except Exception:  # noqa: BLE001
            print(f"  {mod:12s} نصب نیست")
    try:
        import torch as _t
        if _t.cuda.is_available():
            print(f"  GPU          {_t.cuda.get_device_name(0)} | "
                  f"{_t.cuda.get_device_properties(0).total_memory/1e9:.1f} GB | bf16={_t.cuda.is_bf16_supported()}")
        else:
            print("  GPU          در دسترس نیست (CPU)")
    except Exception:  # noqa: BLE001
        pass
    print("=" * 70)

    if args.mode in ("train", "all"):
        mode_train(args)
    if args.mode in ("predict", "all"):
        mode_predict(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
