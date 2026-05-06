# Commands

Install dependency:

```powershell
conda create -n tft-gnn python=3.11 -y
conda activate tft-gnn
pip install -r requirements.txt
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Set Riot API key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Collect high-tier data and build PyTorch dataset:

```powershell
python collect.py --tier challenger --players 5 --matches-per-player 20 --max-matches 100
```

Main generated file:

```text
data/processed/dataset.pt
```

Train the heterogeneous GNN:

```powershell
python train.py --device cuda
```

Force GPU:

```powershell
python train.py --device cuda
```

Useful smaller debug run:

```powershell
python train.py --device cuda --epochs 3 --hidden-dim 64
```
