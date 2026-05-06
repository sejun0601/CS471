import argparse
import json
import math
import random
from pathlib import Path

from tft_gnn.data import boards_to_graph_splits
from tft_gnn.data import build_vocab
from tft_gnn.data import load_boards
from tft_gnn.data import save_json
from tft_gnn.data import vocab_sizes


ROOT = Path(__file__).resolve().parent


def require_torch():
    try:
        import torch
        from torch.utils.data import DataLoader
        from torch.utils.data import Dataset
        from tft_gnn.model import HeteroTFTGNN
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return torch, Dataset, DataLoader, HeteroTFTGNN


def set_seed(torch, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True


def collate_graphs(batch):
    return batch


def scalar_tensor(torch, value, device):
    if hasattr(value, "to"):
        return value.to(device).float().reshape(())
    return torch.tensor(float(value), device=device)


def scalar_float(value):
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def labels(torch, graphs, device):
    placement = torch.stack([scalar_tensor(torch, graph["placement"], device) for graph in graphs])
    top4 = torch.stack([scalar_tensor(torch, graph["top4"], device) for graph in graphs])
    placement_norm = (placement - 1.0) / 7.0
    return placement, placement_norm, top4


def train_epoch(torch, model, loader, optimizer, device, rank_weight):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for graphs in loader:
        _, placement_norm, top4 = labels(torch, graphs, device)
        rank_logit, top4_logit = model(graphs)
        rank_pred = torch.sigmoid(rank_logit)

        rank_loss = torch.nn.functional.smooth_l1_loss(rank_pred, placement_norm)
        top4_loss = torch.nn.functional.binary_cross_entropy_with_logits(top4_logit, top4)
        loss = rank_weight * rank_loss + top4_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach()) * len(graphs)
        total_samples += len(graphs)

    return total_loss / max(1, total_samples)


def sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def auroc(labels, scores):
    positives = sum(1 for label in labels if label == 1)
    negatives = sum(1 for label in labels if label == 0)
    if positives == 0 or negatives == 0:
        return None

    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        avg_rank = (index + 1 + end) / 2.0
        rank_sum += avg_rank * sum(1 for _, label in pairs[index:end] if label == 1)
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def metrics(y_rank, pred_rank, y_top4, prob_top4):
    count = len(y_rank)
    mae = sum(abs(a - b) for a, b in zip(y_rank, pred_rank)) / count
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_rank, pred_rank)) / count)
    pred_top4 = [1 if prob >= 0.5 else 0 for prob in prob_top4]
    acc = sum(int(a == b) for a, b in zip(y_top4, pred_top4)) / count

    tp = sum(int(a == 1 and b == 1) for a, b in zip(y_top4, pred_top4))
    fp = sum(int(a == 0 and b == 1) for a, b in zip(y_top4, pred_top4))
    fn = sum(int(a == 1 and b == 0) for a, b in zip(y_top4, pred_top4))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = auroc(y_top4, prob_top4)

    return {
        "samples": count,
        "placement_mae": round(mae, 4),
        "placement_rmse": round(rmse, 4),
        "top4_accuracy": round(acc, 4),
        "top4_f1": round(f1, 4),
        "top4_auroc": round(auc, 4) if auc is not None else None,
    }


def evaluate(torch, model, loader, device):
    model.eval()
    y_rank = []
    pred_rank = []
    y_top4 = []
    prob_top4 = []
    rows = []

    with torch.no_grad():
        for graphs in loader:
            placement, _, top4 = labels(torch, graphs, device)
            rank_logit, top4_logit = model(graphs)
            rank = torch.sigmoid(rank_logit) * 7.0 + 1.0
            prob = torch.sigmoid(top4_logit)

            y_rank.extend(float(value) for value in placement.cpu())
            pred_rank.extend(float(value) for value in rank.cpu())
            y_top4.extend(int(value) for value in top4.cpu())
            prob_top4.extend(float(value) for value in prob.cpu())

            for graph, rank_value, prob_value in zip(graphs, rank.cpu(), prob.cpu()):
                rows.append(
                    {
                        "sample_id": graph["sample_id"],
                        "match_id": graph["match_id"],
                        "placement_true": scalar_float(graph["placement"]),
                        "placement_pred": round(float(rank_value), 6),
                        "top4_true": scalar_float(graph["top4"]),
                        "top4_prob": round(float(prob_value), 6),
                        "top4_pred": int(float(prob_value) >= 0.5),
                    }
                )

    return metrics(y_rank, pred_rank, y_top4, prob_top4), rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a minimal PyTorch heterogeneous TFT GNN.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed/dataset.pt")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/riot/matches")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=471)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def load_or_build_dataset(torch, args):
    if args.dataset.exists():
        dataset = torch.load(args.dataset, map_location="cpu", weights_only=False)
        return dataset["graphs"], dataset["vocab"], dataset["vocab_sizes"]

    boards = load_boards(args.raw_dir)
    if not boards:
        raise SystemExit(f"No valid boards found under {args.raw_dir}")

    vocab = build_vocab(boards)
    graphs = boards_to_graph_splits(boards, vocab, torch, seed=args.seed)
    return graphs, vocab, vocab_sizes(vocab)


def main():
    args = parse_args()
    torch, Dataset, DataLoader, HeteroTFTGNN = require_torch()
    set_seed(torch, args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but torch.cuda.is_available() is false.")

    if device.type == "cuda":
        print(f"using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("using CPU")

    graph_splits, vocab, sizes = load_or_build_dataset(torch, args)

    loaders = {}
    for split_name, graphs in graph_splits.items():
        loaders[split_name] = DataLoader(
            graphs,
            batch_size=args.batch_size,
            shuffle=(split_name == "train"),
            collate_fn=collate_graphs,
        )

    model = HeteroTFTGNN(
        sizes,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_state = None
    best_val = None
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            torch,
            model,
            loaders["train"],
            optimizer,
            device,
            args.rank_weight,
        )
        val_metrics, _ = evaluate(torch, model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6), "val": val_metrics})

        score = val_metrics["placement_mae"] + (1.0 - val_metrics["top4_accuracy"])
        if best_val is None or score < best_val:
            best_val = score
            best_state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "args": vars(args),
            }

        print(
            f"epoch {epoch:03d} "
            f"loss={train_loss:.4f} "
            f"val_mae={val_metrics['placement_mae']:.4f} "
            f"val_top4={val_metrics['top4_accuracy']:.4f}"
        )

    model.load_state_dict(best_state["model"])
    final_metrics = {}
    for split_name, loader in loaders.items():
        final_metrics[split_name], predictions = evaluate(torch, model, loader, device)
        write_jsonl(args.out_dir / f"predictions_{split_name}.jsonl", predictions)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.out_dir / "model.pt")
    save_json(args.out_dir / "vocab.json", vocab)
    save_json(
        args.out_dir / "metrics.json",
        {
            "best_epoch": best_state["epoch"],
            "device": str(device),
            "metrics": final_metrics,
            "history": history,
            "samples": {name: len(value) for name, value in graph_splits.items()},
            "vocab_sizes": sizes,
        },
    )

    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    print(f"wrote outputs: {args.out_dir}")


if __name__ == "__main__":
    main()
