import argparse
import json
from pathlib import Path

from .analysis import analyze_checkpoint, suggested_config
from .inspection import inspect_checkpoint


def _analyze(args):
    if args.top < 1:
        raise ValueError("--top must be positive")
    if args.report and args.output and args.report.resolve() == args.output.resolve():
        raise ValueError("Use separate paths for --report and --output")
    for path in (args.report, args.output):
        if path and (path.exists() or not path.parent.is_dir()):
            raise ValueError(f"Choose a new file in an existing directory: {path}")
    report = analyze_checkpoint(args.directory, prefix=args.prefix)
    ranked = report["ranked"]
    flagged = sum(row["flagged"] for row in ranked)
    print(f"Checkpoint: {report['checkpoint']} (static weight screening)")
    print(f"Ranked: {len(ranked)}  Too few peers: {len(report['unscored'])}  "
          f"Flagged: {flagged} (score >= {report['threshold']:g})")
    print("Rank    Score    Peer    Projection")
    for row in ranked[:max(args.top, flagged)]:
        peer = f"{row['peer_rank']}/{row['peer_count']}"
        marker = "*" if row["flagged"] else " "
        print(f"{row['rank']:4} {row['score']:8.3f} {peer:>7}  {marker} {row['name']}")
    print("* Review candidate only. Static scores do not measure training sensitivity.")
    for path, data in ((args.report, report), (args.output, suggested_config(report))):
        if path:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")


def main():
    parser = argparse.ArgumentParser(prog="python -m hybrid_muon")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Preview groups from a local safetensors checkpoint")
    inspect.add_argument("directory", help="Directory containing model.safetensors or its shard index")
    inspect.add_argument("--verbose", action="store_true", help="List every tensor name and shape")
    inspect.add_argument("--config", type=Path, help="JSON file of HybridMuonAdamW options")
    analyze = commands.add_parser("analyze", help="Screen checkpoint weights for static outliers on CPU")
    analyze.add_argument("directory", help="Local safetensors checkpoint directory")
    analyze.add_argument("--prefix", default="", help="Limit scanning to this parameter name prefix")
    analyze.add_argument("--top", type=int, default=10, help="Rows to display, plus any other flagged rows")
    analyze.add_argument("--report", type=Path, help="Save all scores and unscored matrices as JSON")
    analyze.add_argument("--output", type=Path, help="Save candidate AdamW overrides as optimizer JSON")
    args = parser.parse_args()
    try:
        if args.command == "analyze":
            _analyze(args)
            return
        options = {}
        if args.config is not None:
            options = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if not isinstance(options, dict):
                raise ValueError("Expected a JSON object of optimizer options")
        print(inspect_checkpoint(args.directory, verbose=args.verbose, **options))
    except ModuleNotFoundError as exc:
        if exc.name != "safetensors":
            raise
        parser.exit(1, "Checkpoint tools require safetensors. Run: python -m pip install safetensors\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot {args.command} checkpoint: {exc}\n")


if __name__ == "__main__":
    main()
