import argparse
import json
from pathlib import Path

from .inspection import inspect_checkpoint


def main():
    parser = argparse.ArgumentParser(prog="python -m hybrid_muon")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Preview groups from a local safetensors checkpoint")
    inspect.add_argument("directory", help="Directory containing model.safetensors or its shard index")
    inspect.add_argument("--verbose", action="store_true", help="List every tensor name and shape")
    inspect.add_argument("--config", type=Path, help="JSON file of HybridMuonAdamW options")
    args = parser.parse_args()
    try:
        options = {}
        if args.config is not None:
            options = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if not isinstance(options, dict):
                raise ValueError("Expected a JSON object of optimizer options")
        print(inspect_checkpoint(args.directory, verbose=args.verbose, **options))
    except ModuleNotFoundError as exc:
        if exc.name != "safetensors":
            raise
        parser.exit(1, "Checkpoint inspection requires safetensors. Run: python -m pip install safetensors\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot inspect checkpoint: {exc}\n")


if __name__ == "__main__":
    main()
