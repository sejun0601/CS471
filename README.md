# TFT Heterogeneous GNN

Minimal PyTorch implementation for TFT final-board prediction.

One raw Riot match JSON produces up to 8 graph samples. Each graph represents
one player's final board.

## Structure

```text
data/raw/riot/matches/   local Riot match JSON files
data/processed/dataset.pt PyTorch-ready graph dataset
tft_gnn/data.py          raw JSON parser, vocab, split helpers
tft_gnn/model.py         pure PyTorch heterogeneous GNN
collect.py               high-tier Riot data collection and .pt build
train.py                 train/evaluate entry point
outputs/                 metrics, vocab, predictions, checkpoint
```

## Model

Node types:

```text
player
unit
trait
item
augment
```

Edge/message types:

```text
player <-> unit
player <-> trait
unit   <-> item
player <-> augment
```

The player node is used as the graph representation after message passing.
The model predicts:

```text
placement: 1..8 regression
top4: binary classification
```

## Run

```powershell
conda activate tft-gnn
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python collect.py --tier challenger --players 5 --matches-per-player 20 --max-matches 100
python train.py --device cuda
```

This project uses the CUDA 12.8 PyTorch wheel by default. `train.py` uses
CUDA automatically when `torch.cuda.is_available()` is true. Use
`python train.py --device cuda` if you want the run to fail instead of falling
back to CPU.

Outputs are written to `outputs/`.
