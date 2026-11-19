from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from gauda.config import apply_overrides, load_experiment
from gauda.factories import build_data, build_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train a GAUDA paper component")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    parser.add_argument("--data", required=True, help="Dataset root")
    parser.add_argument("--output", default="results", help="Output root")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        help="Configuration override in section.key=value form",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_experiment(args.config)
    config["data"]["root"] = args.data
    config = apply_overrides(config, args.overrides)
    run_name = config.get("name", Path(args.config).stem)
    timestamp = datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    output_dir = Path(args.output) / run_name / timestamp
    data = build_data(config["data"], config["training"])
    trainer = build_trainer(config, data, output_dir, args.devices)
    trainer.train()


if __name__ == "__main__":
    main()

