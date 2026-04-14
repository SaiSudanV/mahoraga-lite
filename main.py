"""
LiquidFormer — Main Entry Point.

CLI for all operations:
  - test:     Quick model validation
  - prepare:  Download data + train tokenizer + preprocess
  - train:    Train the model
  - generate: Generate text from a trained model
  - nsu:      Run Neural Schema Update (self-improvement review)
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cmd_test():
    """Quick validation test with tiny model."""
    import torch
    from config import get_small_config
    from architecture import LiquidFormer

    print("=" * 60)
    print("LiquidFormer — Quick Validation Test")
    print("=" * 60)

    config = get_small_config()
    cfg = config.model
    print(f"\nConfig: d_model={cfg.d_model}, layers={cfg.n_layers}")

    # Build and test
    model = LiquidFormer.from_config(cfg)

    batch, seq = 2, 32
    ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    targets = torch.randint(0, cfg.vocab_size, (batch, seq))

    logits, loss, kv = model(ids, targets=targets)
    print(f"  Logits: {logits.shape}, Loss: {loss.item():.4f}")

    loss.backward()
    print(f"  Gradients: OK")

    # KV-cache test
    model.eval()
    with torch.no_grad():
        tok = torch.randint(0, cfg.vocab_size, (1, 1))
        _, _, kv = model(tok)
        _, _, kv = model(tok, kv_caches=kv)
    print(f"  KV-cache: OK")

    # LTC stats
    stats = model.get_ltc_stats()
    print(f"  LTC layers: {len(stats)}, tau_mean: {stats[0]['tau_bias_mean']:.3f}")

    print("\n ALL TESTS PASSED!")


def cmd_prepare(max_samples=None):
    """Download data, train tokenizer, preprocess."""
    from data.downloader import download_datasets, text_iterator
    from tokenizer.trainer import train_tokenizer
    from tokenizer.tokenizer import LiquidTokenizer
    from data.preprocessing import prepare_training_data
    from config import LiquidFormerConfig

    config = LiquidFormerConfig()

    # Step 1: Download data
    print("\n[1/3] Downloading data...")
    result = download_datasets(
        data_dir=config.data.data_dir,
        max_samples=max_samples,
    )
    all_files = result["conversation"] + result["code"]

    # Step 2: Train tokenizer
    print("\n[2/3] Training tokenizer...")
    tok_path = config.data.tokenizer_path
    texts = text_iterator(all_files)
    train_tokenizer(
        data_iterator=texts,
        vocab_size=config.model.vocab_size,
        save_path=tok_path,
    )

    # Step 3: Preprocess data
    print("\n[3/3] Preprocessing data...")
    tokenizer = LiquidTokenizer(tok_path)
    prepare_training_data(
        data_files=all_files,
        tokenizer=tokenizer,
        max_length=config.model.context_len,
        output_dir=os.path.join(config.data.data_dir, "processed"),
    )

    print("\n Data preparation complete!")


def cmd_train(data_path="data/processed", resume=None, small=False):
    """Train the model."""
    from training_scripts.trainer import train_model
    from config import get_small_config, get_phase1_config

    if small:
        config = get_small_config()
        config.training.max_steps = 100
        config.training.eval_interval = 50
        config.training.save_interval = 50
        config.training.log_interval = 5
    else:
        config = get_phase1_config()

    train_model(config=config, data_path=data_path, resume_from=resume)


def cmd_generate(checkpoint="checkpoints/best", prompt="Hello", temp=0.8):
    """Generate text from a trained model."""
    from architecture import LiquidFormer
    from inference.generator import TextGenerator
    from tokenizer.tokenizer import LiquidTokenizer

    print("Loading model...")
    model = LiquidFormer.from_pretrained(checkpoint)
    tokenizer = LiquidTokenizer()
    generator = TextGenerator(model, tokenizer)

    print(f"\nPrompt: {prompt}\n")
    print("Response: ", end="")
    
    # Auto-format as instruction if it's not a story completion
    formatted = f"[USER] {prompt}\n[ASSISTANT]"
    
    response = generator.generate(prompt=formatted, stream=True, max_new_tokens=256, temperature=temp)


def cmd_nsu(mode="full"):
    """Neural Schema Update — self-improvement review system."""
    from self_improvement.neural_schema_update import NeuralSchemaUpdate

    nsu = NeuralSchemaUpdate()

    if mode == "full":
        nsu.run_full_cycle()
    elif mode == "analyze":
        nsu.analyze_only()
    elif mode == "pending":
        nsu.review_pending()
    elif mode == "history":
        nsu.show_history()
    else:
        print(f"Unknown NSU mode: {mode}")


def cmd_serve(checkpoint="checkpoints/best", prompt="Hello"):
    """Optimized inference for GTX 1650."""
    from inference.optimized import load_optimized
    from tokenizer.tokenizer import LiquidTokenizer

    engine = load_optimized(checkpoint)
    tokenizer = LiquidTokenizer()

    max_ctx = engine.get_max_context_length()
    mem = engine.memory_report()
    print(f"\nMax context: {max_ctx} tokens")
    print(f"Memory: {mem}")

    print(f"\nPrompt: {prompt}\nResponse: ", end="")
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    generated = engine.generate(
        ids, max_new_tokens=256,
        callback=lambda t: print(tokenizer.decode([t]), end="", flush=True),
    )
    print()


def cmd_info():
    """Show model configurations for all phases."""
    from config import get_small_config, get_phase1_config, get_phase3_config

    configs = [
        ("Test (tiny)", get_small_config()),
        ("Phase 1 (~85M)", get_phase1_config()),
        ("Phase 3 (~0.5-1B)", get_phase3_config()),
    ]

    for name, cfg in configs:
        m = cfg.model
        # Estimate params
        embed = m.vocab_size * m.d_model
        attn = m.n_layers * (m.d_model * (m.n_heads + 2 * m.n_kv_heads) * m.d_model // m.n_heads * 2)
        ltc = m.n_layers * (m.d_model * m.ltc_hidden * 4)
        total = embed + attn + ltc
        print(f"\n  {name}:")
        print(f"    d_model={m.d_model}, layers={m.n_layers}, heads={m.n_heads}Q/{m.n_kv_heads}KV")
        print(f"    LTC hidden={m.ltc_hidden}, steps={m.ltc_steps}")
        print(f"    context={m.context_len}, vocab={m.vocab_size}")
        print(f"    ~{total/1e6:.0f}M estimated params")


def main():
    parser = argparse.ArgumentParser(
        description="LiquidFormer — LNN-Based Language Model with Self-Improvement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  test       Quick model validation
  prepare    Download data + train tokenizer + preprocess
  train      Train the model
  generate   Generate text from a trained model
  serve      Optimized inference for GTX 1650
  nsu        Neural Schema Update — self-improvement review
  info       Show model configurations
        """,
    )
    sub = parser.add_subparsers(dest="command", help="Command to run")

    # test
    sub.add_parser("test", help="Quick model validation")

    # prepare
    p = sub.add_parser("prepare", help="Download data + train tokenizer")
    p.add_argument("--max-samples", type=int, default=None, help="Limit samples (for testing)")

    # train
    p = sub.add_parser("train", help="Train the model")
    p.add_argument("--data", default="data/processed", help="Processed data path")
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    p.add_argument("--small", action="store_true", help="Use small config")

    # generate
    p = sub.add_parser("generate", help="Generate text")
    p.add_argument("--checkpoint", default="checkpoints/best", help="Model checkpoint")
    p.add_argument("--prompt", default="Hello", help="Input prompt")
    p.add_argument("--temp", type=float, default=0.8, help="Creativity vs Strictness (0.1 = flawless basic code, 0.8 = creative)")

    # serve (optimized for GTX 1650)
    p = sub.add_parser("serve", help="Optimized inference for GTX 1650")
    p.add_argument("--checkpoint", default="checkpoints/best", help="Model checkpoint")
    p.add_argument("--prompt", default="Hello", help="Input prompt")

    # nsu (Neural Schema Update)
    p = sub.add_parser("nsu", help="Neural Schema Update — self-improvement review")
    p.add_argument("--mode", default="full",
                   choices=["full", "analyze", "pending", "history"],
                   help="NSU mode: full cycle, analyze only, pending review, or history")

    # info
    sub.add_parser("info", help="Show model configurations for all phases")

    args = parser.parse_args()

    if args.command == "test":
        cmd_test()
    elif args.command == "prepare":
        cmd_prepare(max_samples=args.max_samples)
    elif args.command == "train":
        cmd_train(data_path=args.data, resume=args.resume, small=args.small)
    elif args.command == "generate":
        cmd_generate(checkpoint=args.checkpoint, prompt=args.prompt, temp=args.temp)
    elif args.command == "serve":
        cmd_serve(checkpoint=args.checkpoint, prompt=args.prompt)
    elif args.command == "nsu":
        cmd_nsu(mode=args.mode)
    elif args.command == "info":
        cmd_info()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

