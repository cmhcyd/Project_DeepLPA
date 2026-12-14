"""Train a reconstruction objective on a temporary synthetic ROOT TTree."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import awkward as ak
import numpy as np
import torch
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strategy import build_strategy, validate_strategy_config


def _toy_config(config):
    config = validate_strategy_config(config)
    if config["strategy"] != "masked_pretrain":
        raise ValueError("the reconstruction demo requires strategy=masked_pretrain")
    return config


def run(config):
    strategy = build_strategy(_toy_config(config))
    torch.manual_seed(12)
    rng = np.random.default_rng(12)
    # Deliberately correlated synthetic values make reconstruction learnable.
    z = rng.normal(size=128).astype(np.float32)
    lengths = rng.integers(0, 4, size=len(z))
    tracks = ak.Array([[float(z[i] * (j + 1)) for j in range(n)] for i, n in enumerate(lengths)])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "toy.root"
        with uproot.recreate(path) as output:
            output.mktree("Events", {"scalar": z, "tracks": tracks})
        with uproot.open(path) as root:
            arrays = root["Events"].arrays(["scalar", "tracks"], library="ak")
            lens = np.minimum(ak.to_numpy(ak.num(arrays.tracks)), 3)
            padded = ak.to_numpy(ak.fill_none(ak.pad_none(arrays.tracks, 3, clip=True), 0)).astype(np.float32)
            features = torch.from_numpy(np.column_stack((ak.to_numpy(arrays.scalar), padded)).astype(np.float32))
            valid = torch.from_numpy(np.column_stack((np.ones(len(lens), dtype=bool), np.arange(3)[None, :] < lens[:, None])))
    batch = {"features": features, "valid_mask": valid}
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    # Evaluate the same corruption pattern before and after training.
    def evaluate():
        return strategy.compute_loss(model, batch, generator=torch.Generator().manual_seed(99)).item()
    initial = evaluate()
    generator = torch.Generator().manual_seed(42)
    for _ in range(100):
        optimizer.zero_grad()
        loss = strategy.compute_loss(model, batch, generator=generator)
        loss.backward()
        optimizer.step()
    final = evaluate()
    print(f"synthetic ROOT reconstruction loss: {initial:.6f} -> {final:.6f}")
    return initial, final


def _json_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=Path(__file__).with_name("ssl_toy_config.json"),
                        help="JSON file, or - to read stdin")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true", help="validate without running or submitting")
    mode.add_argument("--submit", action="store_true", help="validate and submit the toy run via Slurm")
    args = parser.parse_args(argv)
    try:
        text = sys.stdin.read() if args.config == "-" else Path(args.config).read_text(encoding="utf-8")
        config = _toy_config(json.loads(text, object_pairs_hook=_json_object))
    except (OSError, ValueError) as exc:
        parser.error(f"invalid strategy config: {exc}")
    if args.check_config:
        return
    if args.submit:
        # Submit the validated payload, not a path that could change before the worker starts.
        payload = shlex.quote(json.dumps(config, allow_nan=False))
        runner = shlex.join([sys.executable, str(Path(__file__).resolve()), "-"])
        try:
            subprocess.run(["sbatch", "--wrap", f"printf '%s' {payload} | {runner}"], check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"Slurm submission failed: {exc}\n")
    else:
        run(config)


if __name__ == "__main__":
    main()
