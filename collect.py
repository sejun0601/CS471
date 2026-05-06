i port argparse
import json
import os
import random
import time
from pathlib import Path
from urllib.parse import quote
from urllib.error import HTTPError
from urllib.request import Request
from urllib.request import urlopen

from tft_gnn.data import boards_to_graph_splits
from tft_gnn.data import build_vocab
from tft_gnn.data import load_boards
from tft_gnn.data import save_json
from tft_gnn.data import vocab_sizes


ROOT = Path(__file__).resolve().parent


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed. Run: pip install -r requirements.txt") from exc
    return torch


def load_env():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class RiotApi:
    def __init__(self, api_key, platform, region, delay):
        if not api_key:
            raise SystemExit("RIOT_API_KEY is missing. Put it in .env or environment variables.")
        self.api_key = api_key
        self.platform = platform
        self.region = region
        self.delay = delay
        self.last_call = 0.0

    def get(self, url):
        wait = self.delay - (time.monotonic() - self.last_call)
        if wait > 0:
            time.sleep(wait)

        request = Request(url, headers={"X-Riot-Token": self.api_key})
        try:
            with urlopen(request, timeout=30) as response:
                self.last_call = time.monotonic()
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429:
                retry_after = int(exc.headers.get("Retry-After", "5"))
                print(f"rate limited, wait {retry_after}s")
                time.sleep(retry_after)
                return self.get(url)
            if 500 <= exc.code < 600:
                print(f"server error {exc.code}, wait 5s")
                time.sleep(5)
                return self.get(url)
            raise

    def ladder_entries(self, tier):
        url = f"https://{self.platform}.api.riotgames.com/tft/league/v1/{tier}"
        return self.get(url).get("entries", [])

    def puuid_from_entry(self, entry):
        if entry.get("puuid"):
            return entry["puuid"]

        summoner_id = quote(entry["summonerId"], safe="")
        url = (
            f"https://{self.platform}.api.riotgames.com"
            f"/tft/summoner/v1/summoners/{summoner_id}"
        )
        return self.get(url)["puuid"]

    def recent_match_ids(self, puuid, count):
        url = (
            f"https://{self.region}.api.riotgames.com"
            f"/tft/match/v1/matches/by-puuid/{puuid}/ids?start=0&count={count}"
        )
        return self.get(url)

    def match(self, match_id):
        url = f"https://{self.region}.api.riotgames.com/tft/match/v1/matches/{match_id}"
        return self.get(url)


def save_match(raw_dir, match_id, match):
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{match_id}.json"
    if path.exists():
        return False

    path.write_text(json.dumps(match, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def unique(values):
    seen = set()
    out = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def collect_matches(api, args):
    entries = api.ladder_entries(args.tier)
    random.Random(args.seed).shuffle(entries)
    entries = entries[: args.players]

    print(f"selected {len(entries)} {args.tier} players")
    puuids = [api.puuid_from_entry(entry) for entry in entries]

    match_ids = []
    for index, puuid in enumerate(puuids, start=1):
        print(f"fetch match ids {index}/{len(puuids)}")
        match_ids.extend(api.recent_match_ids(puuid, args.matches_per_player))
    match_ids = unique(match_ids)[: args.max_matches]
 
    saved = 0
    skipped = 0
    for index, match_id in enumerate(match_ids, start=1):
        path = args.raw_dir / f"{match_id}.json"
        if path.exists():
            skipped += 1
            print(f"[{index}/{len(match_ids)}] skip {match_id}")
            continue

        print(f"[{index}/{len(match_ids)}] fetch {match_id}")
        if save_match(args.raw_dir, match_id, api.match(match_id)):
            saved += 1

    return {"planned": len(match_ids), "saved": saved, "skipped": skipped}


def make_dataset(torch, raw_dir, out_path, seed):
    boards = load_boards(raw_dir)
    if not boards:
        raise SystemExit(f"No usable boards found in {raw_dir}")

    vocab = build_vocab(boards)
    graphs = boards_to_graph_splits(boards, vocab, torch, seed=seed)
    dataset = {
        "graphs": graphs,
        "vocab": vocab,
        "vocab_sizes": vocab_sizes(vocab),
        "samples": {split: len(items) for split, items in graphs.items()},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, out_path)
    save_json(out_path.with_suffix(".summary.json"), dataset["samples"] | {"vocab": dataset["vocab_sizes"]})
    return dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Collect high-tier TFT matches and build dataset.pt.")
    parser.add_argument("--tier", choices=["challenger", "grandmaster", "master"], default="challenger")
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--matches-per-player", type=int, default=20)
    parser.add_argument("--max-matches", type=int, default=100)
    parser.add_argument("--platform", default="kr")
    parser.add_argument("--region", default="asia")
    parser.add_argument("--delay", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=471)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/riot/matches")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/dataset.pt")
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    torch = require_torch()
    load_env()

    if not args.skip_download:
        api = RiotApi(os.getenv("RIOT_API_KEY"), args.platform, args.region, args.delay)
        print(json.dumps(collect_matches(api, args), ensure_ascii=False, indent=2))

    dataset = make_dataset(torch, args.raw_dir, args.out, args.seed)
    print(f"wrote {args.out}")
    print(json.dumps(dataset["samples"] | {"vocab": dataset["vocab_sizes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
