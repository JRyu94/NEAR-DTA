import math

import numpy as np

import torch

from torch import nn

CONFIG = {
    "seed": 20261204,
    "epochs": 200,
    "batch_drugs": 64,
    "hidden": [512, 256],
    "dropout": 0.20,
    "learning_rate": 0.001,
    "final_learning_rate": 0.00003,
    "weight_decay": 0.001,
    "target_mean_prior_observations": 16.0,
    "input": "unscaled concatenated Morgan and path fingerprint bits",
    "loss": "squared residual per observed TRAIN cell, common scale across targets",
    "selection": "last epoch; zero-observation targets return the pooled TRAIN mean",
}

def fit_predict(x, ys, train_mask, device):
    """Return [drug, target] float32 native-unit predictions, fitted to TRAIN cells only.

    A Boolean row mask admits finite measurements in the selected drug rows.
    A Boolean cell mask admits only the individual measurements it marks.
    Nonfinite labels inside the declared training mask are missing observations.
    """
    x = np.asarray(x, dtype=np.float32)
    ys = np.asarray(ys)
    train_mask = np.asarray(train_mask)
    if ys.ndim != 2 or x.ndim != 2 or x.shape[0] != ys.shape[0]:
        raise ValueError("Expected two matrices sharing a drug axis.")
    if train_mask.dtype != np.bool_:
        raise ValueError("TRAIN membership must be Boolean.")
    if train_mask.shape == (len(ys),):
        train_mask = np.broadcast_to(train_mask[:, None], ys.shape)
    elif train_mask.shape != ys.shape:
        raise ValueError("TRAIN mask must match the drug axis or the complete label matrix.")
    if not np.isfinite(x).all():
        raise ValueError("Ligand fingerprints contain nonfinite values.")

    rows, targets = np.nonzero(train_mask)
    values = np.asarray(ys[rows, targets], dtype=np.float64)
    finite = np.isfinite(values)
    rows, targets, values = rows[finite], targets[finite], values[finite]
    if not len(values):
        raise ValueError("No finite TRAIN observations.")
    represented_rows, local_rows = np.unique(rows, return_inverse=True)
    target_count = np.bincount(targets, minlength=ys.shape[1])
    pooled_mean = values.mean()
    prior = CONFIG["target_mean_prior_observations"]
    sums = np.bincount(targets, weights=values, minlength=ys.shape[1])
    target_mean = (sums + prior * pooled_mean) / (target_count + prior)
    residuals = values - target_mean[targets]
    scale = max(float(np.sqrt(np.mean(residuals ** 2))), 1e-6)

    shape = (len(represented_rows), ys.shape[1])
    y_train = np.zeros(shape, dtype=np.float32)
    observed = np.zeros(shape, dtype=np.bool_)
    y_train[local_rows, targets] = residuals / scale
    observed[local_rows, targets] = True
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected a CPU or CUDA device.")
    cuda_devices = []
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        device = torch.device("cuda", index)
        cuda_devices = [index]
    x_train = torch.as_tensor(x[represented_rows], dtype=torch.float32, device=device)
    y_train = torch.as_tensor(y_train, device=device)
    observed = torch.as_tensor(observed, device=device)
    batch = CONFIG["batch_drugs"]
    steps = math.ceil(len(represented_rows) / batch)
    # A common denominator gives each measured cell the same coefficient, including
    # cells in sparse rows and in the short final minibatch.
    obs_per_batch = len(values) / steps
    h1, h2 = CONFIG["hidden"]
    seed = CONFIG["seed"]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        for index in cuda_devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        order_rng = torch.Generator(device="cpu").manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], h1), nn.LayerNorm(h1), nn.GELU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.GELU(),
            nn.Dropout(CONFIG["dropout"]), nn.Linear(h2, ys.shape[1]),
        ).to(device)
        optim = torch.optim.AdamW(net.parameters(), lr=CONFIG["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=CONFIG["epochs"], eta_min=CONFIG["final_learning_rate"])
        for _ in range(CONFIG["epochs"]):
            order = torch.randperm(len(represented_rows), generator=order_rng).to(device)
            for subset in order.split(batch):
                prediction = net(x_train[subset])
                loss = ((prediction - y_train[subset]).square() * observed[subset]).sum() / obs_per_batch
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            scheduler.step()
        net.eval()
        with torch.inference_mode():
            predictions = np.empty(ys.shape, dtype=np.float32)
            for start in range(0, len(x), batch):
                stop = min(start + batch, len(x))
                xb = torch.as_tensor(x[start:stop], dtype=torch.float32, device=device)
                predictions[start:stop] = net(xb).cpu().numpy() * scale + target_mean
    predictions[:, target_count == 0] = pooled_mean
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Nonfinite masked multitask predictions.")
    return predictions
