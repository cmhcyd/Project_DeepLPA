"""Run a synthetic CPU-only train and independent unlabeled inference smoke test."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import awkward as ak
import numpy as np
import torch
import uproot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.MLP import MLP
from utils.group_split import split_event_groups


def run():
    with tempfile.TemporaryDirectory(prefix="deeplpa-supervised-") as tmp:
        base = Path(tmp)
        train_dir = base / "training" / "train"
        infer_dir = base / "independent" / "infer"
        train_dir.mkdir(parents=True)
        infer_dir.mkdir(parents=True)
        for part in range(2):
            event = np.arange(16, dtype=np.int64) + part * 8
            signal = event % 2 == 0
            with uproot.recreate(train_dir / f"{part}.root") as output:
                output.mktree("Tree1", {"runno": np.ones(16, dtype=np.int64), "evtno": event,
                                       "feature": event.astype(np.float32),
                                       "tracks": ak.Array([[float(x), float(x + 1)] if x % 2 else [float(x)] for x in event]),
                                       "is_sig": signal.astype(np.int32), "is_bkg": (~signal).astype(np.int32)})
        for part in range(2):
            event = np.arange(part * 4, part * 4 + 4, dtype=np.int64)
            with uproot.recreate(infer_dir / f"{part}.root") as output:
                output.mktree("Tree1", {"file_id": np.full(4, part, dtype=np.int32), "entry_id": np.arange(4, dtype=np.int32),
                                       "feature": event.astype(np.float32),
                                       "tracks": ak.Array([[float(x)] if x % 2 == 0 else [float(x), float(x + 1)] for x in event])})
        ckpt, scaler = base / "model.pt", base / "scaler.npz"
        common = [sys.executable, str(ROOT / "main.py"), "--tree_name", "Tree1", "--scalar_branches", "feature",
                  "--array_spec", "[tracks,2]", "--target_branches", "is_sig,is_bkg", "--num_classes", "2",
                  "--pos_class", "0", "--model_class", "model.MLP.MLP", "--model_args", '{"hidden_dim":8,"dropout":0}',
                  "--loss_class", "torch.nn.CrossEntropyLoss", "--device", "cpu", "--batch_size", "8", "--ckpt", str(ckpt)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
        subprocess.run(common + ["--data_dir", str(base / "training"), "--mode", "train", "--epochs", "1",
                                 "--group_branches", "runno,evtno", "--normalize", "--save_scaler", str(scaler),
                                 "--save_pred", str(base / "training_output.root"), "--store_root"], check=True, cwd=ROOT, env=env)
        assert ckpt.is_file() and scaler.is_file()
        files = sorted(train_dir.glob("*.root"))
        labels = np.array([int(x % 2 != 0) for part in range(2) for x in range(part * 8, part * 8 + 16)])
        train, val = split_event_groups(files, "Tree1", "runno,evtno", 0.5, 42, 32,
                                        labels=labels, num_classes=2, pos_class=0)
        features = np.array([[float(x), float(x), float(x + 1) if x % 2 else 0.] for part in range(2) for x in range(part * 8, part * 8 + 16)], dtype=np.float32)
        with np.load(scaler) as stats:
            np.testing.assert_allclose(stats["mean"], features[train].mean(axis=0, keepdims=True))
            mean, std = stats["mean"].copy(), stats["std"].copy()
        assert not set(train) & set(val)
        with uproot.open(base / "training_output_train.root") as result:
            tree = result["Tree1"]
            mask = tree["is_train"].array(library="np").astype(bool)
            event_keys = tree["evtno"].array(library="np")
            np.testing.assert_array_equal(np.flatnonzero(mask), np.sort(train))
            assert not set(event_keys[mask]) & set(event_keys[~mask])
        output = base / "prediction.root"
        subprocess.run(common + ["--data_dir", str(base / "independent"), "--mode", "infer", "--scaler_file", str(scaler),
                                 "--save_pred", str(output), "--pred_prob", "--store_root"], check=True, cwd=ROOT, env=env)
        model = MLP(in_dim=3, hidden_dim=8, num_classes=2, dropout=0)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        x = np.array([[float(i), float(i), float(i + 1) if i % 2 else 0.] for i in range(8)], dtype=np.float32)
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy((x - mean) / std)), dim=1).numpy()
        with uproot.open(base / "prediction_infer.root") as result:
            tree = result["Tree1"]
            np.testing.assert_array_equal(tree["file_id"].array(library="np"), np.repeat([0, 1], 4))
            np.testing.assert_array_equal(tree["entry_id"].array(library="np"), np.tile(np.arange(4), 2))
            assert ak.to_list(tree["tracks"].array()) == [[float(i)] if i % 2 == 0 else [float(i), float(i + 1)] for i in range(8)]
            np.testing.assert_allclose(tree["pred_prob_1"].array(library="np"), probs[:, 0], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(tree["pred_prob_2"].array(library="np"), probs[:, 1], rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(tree["pred_class"].array(library="np"), probs.argmax(axis=1))
        print("PASS: class 0 = signal (is_sig,is_bkg); pred_prob_1 = signal probability")


if __name__ == "__main__":
    run()
