"""
Dummy PyTorch training loop with Weights and Biases logging and GPU access check

Usage:
    before the first run: uv run wandb login

    uv run src/test_scripts/wandb_gpu_test.py               normal run. Logs to wandb
    uv run src/test_scripts/wandb_gpu_test.py --offline     offline mode. Sync later with: uv run wandb sync wandb/offline-run-*
    uv run src/test_scripts/wandb_gpu_test.py --no-wandb    skip wandb entirely
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

def check_gpu() -> torch.device:
    """Verify GPU access and print a summary, can fall back to CPU"""
    print("=" * 60)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU OK: {props.name}")
        print(f" -  CUDA version : {torch.version.cuda}")
        print(f" -  VRAM         : {props.total_memory / 1024**3:.1f} GB")
        print(f" -  Device count : {torch.cuda.device_count()}")
        # run a real tensor operation on GPU
        a = torch.randn(1000,1000, device=device)
        b = a @ a
        torch.cuda.synchronize()
        print(f" - torch version: {torch.__version__}")
    else:
        device = torch.device("cpu")
        print("WARNING: no GPU detected. Running on CPU.")
        print(f" - torch version: {torch.__version__}")
    print("=" * 60)
    return device

def make_dummy_data(n_samples: int = 2048, n_features: int = 32):
    """Synthetic regression problem: y=X @ w + noise"""
    X = torch.randn(n_samples, n_features)
    true_w = torch.randn(n_features, 1)
    y = X @ true_w + 0.1 * torch.randn(n_samples, 1)
    return TensorDataset(X, y)

class TinyModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--project", type=str, default="thesis_test")
    parser.add_argument("--offline", action="store_true", help="Log locally, sync later")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb entirely")
    args = parser.parse_args()

    device = check_gpu()

    # Wandb setup
    use_wandb = WANDB_AVAILABLE and not args.no_wandb
    run = None
    if use_wandb:
        run = wandb.init(
            project=args.project,
            mode="offline" if args.offline else None,
            config={
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "device": str(device),
                "torch_version": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
            },
        )
        print(f"W&B run: {run.url}")
    elif not WANDB_AVAILABLE:
        print("NOTE: wandb not installed. Continues without logging.")

    # test training loop
    dataset = make_dummy_data()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = TinyModel(in_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)

        epoch_loss /= len(dataset)
        if use_wandb:
            wandb.log({"epoch": epoch, "train/loss": epoch_loss})
        print(f"Epoch {epoch:3d} | loss {epoch_loss:.4f}")

    if use_wandb:
        # final log item
        wandb.summary["final_loss"] = epoch_loss
        run.finish()
        if args.offline:
            # To be tested!!!!
            print("Offline run saved under wandb/. Sync with wandb sync wandb/offline-run-*")
    print("Done")

if __name__ == "__main__":
    main()
