"""Command line interface: inspect a HuggingFace causal LM without a script."""
from __future__ import annotations

import argparse
import sys
from itertools import islice
from pathlib import Path

from nndbg._version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nndbg", description="Diagnose and interpret neural networks.")
    parser.add_argument("--version", action="version", version=f"nndbg {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("model", help="HuggingFace model id or local folder")
    model.add_argument("--device", help="e.g. cpu, cuda, cuda:1 (default: cuda if available)")
    model.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    model.add_argument("--batch-size", type=int, default=16)

    output = argparse.ArgumentParser(add_help=False)
    output.add_argument(
        "-o", "--output", type=Path, action="append", default=[], metavar="FILE",
        help="save the result as .json or .pt, or its figure as .png, .svg or .pdf (repeatable)",
    )
    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--target", help="token to follow, e.g. ' Paris' (default: the model's prediction)")

    commands.add_parser("planes", help="list the available analyses, plugins included")
    commands.add_parser("summary", parents=[model], help="show the model's size and structure")
    p = commands.add_parser("layers", parents=[model], help="list layer names")
    p.add_argument("--pattern", default="", help="only names matching this regex")

    p = commands.add_parser("lens", parents=[model, target, output], help="show what each layer predicts")
    p.add_argument("prompt")
    p.add_argument("--jacobian", type=Path, metavar="FILE", help="use this fitted Jacobian lens (.pt)")

    p = commands.add_parser("attribute", parents=[model, target, output], help="score each input token")
    p.add_argument("prompt")
    p.add_argument(
        "--method", default="integrated_gradients",
        choices=["saliency", "gradient_x_input", "smoothgrad", "integrated_gradients"],
    )

    p = commands.add_parser("trace", parents=[model, target, output], help="patch a clean run into a corrupted one")
    p.add_argument("clean")
    p.add_argument("corrupted", help="must have as many tokens as the clean prompt")
    p.add_argument("--foil", help="competing token, for --metric logit_diff")
    p.add_argument("--metric", default="logit")
    p.add_argument("--by", choices=["position", "head"], default="position")
    p.add_argument("--fast", action="store_true", help="gradient approximation (attribution patching)")
    p.add_argument("--direction", choices=["denoise", "noise"], default="denoise")

    p = commands.add_parser(
        "train-sae", parents=[model], help="train a sparse autoencoder or transcoder on your own text"
    )
    p.add_argument("data", help="a .txt file (one text per line) or a HuggingFace dataset id")
    p.add_argument("--layer", type=int, required=True, help="block to train on, counting from 0")
    p.add_argument("-o", "--output", type=Path, required=True, metavar="FILE", dest="save_to", help="where to save it (.pt)")
    p.add_argument("--transcoder", action="store_true", help="learn what the block's MLP computes instead")
    p.add_argument("--features", type=int, help="number of features (default: 8x the layer's width)")
    p.add_argument("--activation", help="topk:<k>, batchtopk:<k> or relu (default: topk:32)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--tokens-per-step", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--resume", type=Path, metavar="FILE", help="continue training a saved model")
    p.add_argument("--report", type=Path, metavar="FILE", help="also write an HTML page explaining the top features")
    p.add_argument("--held-out", type=int, default=200, help="texts kept aside to measure quality (default: 200)")
    p.add_argument("--dataset-config", help="configuration of a HuggingFace dataset")
    p.add_argument("--split", default="train", help="split of a HuggingFace dataset")
    p.add_argument("--text-column", default="text")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, RuntimeError, OSError, IndexError) as exc:
        print(f"nndbg: error: {exc}", file=sys.stderr)
        return 1


def _run(args) -> int:
    for path in getattr(args, "output", []):
        if path.suffix not in (".json", ".pt", ".png", ".svg", ".pdf"):
            raise ValueError(f"Cannot save {path.name!r}: use .json, .pt, .png, .svg or .pdf.")

    if args.command == "planes":
        from nndbg.core.planes import planes

        for plane in planes().values():
            print(f"{plane.name:<12} {plane.description}")
        return 0

    inspector = _load(args)
    if args.command == "summary":
        inspector.summary()
        return 0
    if args.command == "layers":
        print("\n".join(inspector.find_layers(args.pattern)))
        return 0

    if args.command == "train-sae":
        return _train_sae(inspector, args)

    if args.command == "lens":
        if args.jacobian:
            from nndbg.core.results import load_result

            result = inspector.lens.jacobian(args.prompt, load_result(args.jacobian), target=args.target)
        else:
            result = inspector.lens.logit(args.prompt, target=args.target)
        target = inspector.tokenizer.decode([result.target])
        print(f"{'layer':<24} {'top prediction':<18} {'prob':>6}   {'rank of ' + repr(target)}")
        ranks = result.target_rank[:, -1].tolist()
        for (layer, token, prob), rank in zip(result.predictions(), ranks):
            print(f"{layer:<24} {token!r:<18} {prob:>6.3f}   {rank + 1}")
    elif args.command == "attribute":
        result = getattr(inspector.attribution, args.method)(args.prompt, target=args.target)
        print(f"{args.method} for {inspector.tokenizer.decode([result.target])!r}")
        for token, score in zip(result.tokens, result.scores.tolist()):
            print(f"{token:<18} {score:>+9.4f}")
    else:
        options = {
            "target": args.target, "foil": args.foil, "metric": args.metric, "direction": args.direction,
        }
        patching = inspector.patching
        if args.fast:
            result = patching.attribution_patching(args.clean, args.corrupted, by=args.by, **options)
        elif args.by == "head":
            result = patching.heads(args.clean, args.corrupted, **options)
        else:
            result = patching.causal_trace(args.clean, args.corrupted, **options)
        print(
            f"{result.metric} for {inspector.tokenizer.decode([result.target])!r}: "
            f"clean {result.clean_value:.3f}, corrupted {result.corrupted_value:.3f}"
        )
        for layer, column, score in result.top_cells(10):
            name = result.tokens[column] if result.columns == "position" else ""
            print(f"{layer:<32} {result.columns} {column:<4} {name:<16} {score:>+7.3f}")

    for path in args.output:
        _save(result, path)
        print(f"saved {path}")
    return 0


def _train_sae(inspector, args) -> int:
    held_out, training = _split_corpus(args)
    train = inspector.sae.train_transcoder if args.transcoder else inspector.sae.train
    model = train(
        training, layer=args.layer, n_features=args.features, activation=args.activation, resume=args.resume,
        steps=args.steps, batch_size=args.tokens_per_step, lr=args.lr, checkpoint=args.save_to,
    )
    print(model)
    print(f"saved {args.save_to}")
    if held_out:
        print(inspector.sae.evaluate(model, held_out))
    if args.report:
        inspector.sae.explain(model, held_out or list(islice(training, 200))).to_html(args.report)
        print(f"saved {args.report}")
    return 0


class _Skip:
    """A dataset without its first ``n`` texts, readable more than once."""

    def __init__(self, rows, n: int) -> None:
        self.rows, self.n = rows, n

    def __iter__(self):
        return islice(iter(self.rows), self.n, None)


def _split_corpus(args):
    if Path(args.data).is_file():
        from nndbg.training.data import _TextFile

        rows, text = _TextFile(args.data), lambda row: row
    else:
        if args.data.endswith((".txt", ".text")):
            raise FileNotFoundError(f"No such text file: {args.data}")
        try:
            from datasets import load_dataset
        except ImportError:
            raise RuntimeError("Reading a HuggingFace dataset needs: pip install datasets") from None
        rows = load_dataset(args.data, args.dataset_config, split=args.split, streaming=True)
        if args.text_column not in next(iter(rows)):
            raise ValueError(f"No column {args.text_column!r}; choose --text-column from {list(next(iter(rows)))}.")

        def text(row):
            return row[args.text_column]

        rows = rows.select_columns([args.text_column]).map(lambda row: {"text": row[args.text_column]})
    held_out = [text(row) for row in islice(iter(rows), args.held_out)]
    if next(iter(_Skip(rows, args.held_out)), None) is None:
        raise ValueError(f"The data has only {len(held_out)} texts, all kept aside. Lower --held-out.")
    return held_out, _Skip(rows, args.held_out)


def _load(args):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nndbg import Inspector, InspectorConfig

    version = tuple(int(part) for part in transformers.__version__.split(".")[:2])
    dtype_key = "dtype" if version >= (4, 56) else "torch_dtype"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, **{dtype_key: args.dtype})
    return Inspector(model, tokenizer, device=args.device, config=InspectorConfig(batch_size=args.batch_size))


def _save(result, path: Path) -> None:
    if path.suffix in (".json", ".pt"):
        result.save(path)
        return
    import matplotlib

    matplotlib.use("Agg")
    ax = result.plot()
    ax.figure.savefig(path, bbox_inches="tight", dpi=150)
