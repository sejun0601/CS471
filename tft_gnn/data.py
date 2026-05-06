import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


SPECIAL_TOKENS = ["<PAD>", "<UNK>"]


@dataclass
class Board:
    sample_id: str
    match_id: str
    placement: int
    top4: int
    level: int
    gold_left: int
    units: list
    traits: list
    items: list
    augments: list


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_match(path):
    match = read_json(path)
    metadata = match.get("metadata") or {}
    info = match.get("info") or {}
    match_id = metadata.get("match_id") or path.stem

    boards = []
    for participant_index, participant in enumerate(info.get("participants") or []):
        placement = participant.get("placement")
        if placement not in range(1, 9):
            continue

        units = []
        items = []
        for unit_index, unit in enumerate(participant.get("units") or []):
            item_names = unit.get("itemNames") or []
            units.append(
                {
                    "name": unit.get("character_id") or "<UNK>",
                    "tier": int(unit.get("tier") or 0),
                    "rarity": int(unit.get("rarity") or 0),
                    "num_items": len(item_names),
                }
            )
            for item in item_names:
                items.append({"name": item, "unit_index": unit_index})

        traits = []
        for trait in participant.get("traits") or []:
            traits.append(
                {
                    "name": trait.get("name") or "<UNK>",
                    "num_units": int(trait.get("num_units") or 0),
                    "tier_current": int(trait.get("tier_current") or 0),
                    "style": int(trait.get("style") or 0),
                }
            )

        board = Board(
            sample_id=f"{match_id}_{participant_index}",
            match_id=match_id,
            placement=placement,
            top4=int(placement <= 4),
            level=int(participant.get("level") or 0),
            gold_left=int(participant.get("gold_left") or 0),
            units=units,
            traits=traits,
            items=items,
            augments=list(participant.get("augments") or []),
        )
        boards.append(board)

    return boards


def load_boards(raw_dir):
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw directory not found: {raw_dir}")

    boards = []
    for path in sorted(raw_dir.glob("*.json")):
        boards.extend(parse_match(path))

    return [board for board in boards if board.units and board.traits]


def make_mapping(counter, min_count=1):
    tokens = [
        token
        for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        if count >= min_count
    ]
    id_to_token = SPECIAL_TOKENS + tokens
    return {token: index for index, token in enumerate(id_to_token)}, id_to_token


def build_vocab(boards, min_count=1):
    unit_counts = Counter()
    trait_counts = Counter()
    item_counts = Counter()
    augment_counts = Counter()

    for board in boards:
        for unit in board.units:
            unit_counts[unit["name"]] += 1
        for trait in board.traits:
            trait_counts[trait["name"]] += 1
        for item in board.items:
            item_counts[item["name"]] += 1
        for augment in board.augments:
            augment_counts[str(augment)] += 1

    vocab = {}
    for name, counter in [
        ("unit", unit_counts),
        ("trait", trait_counts),
        ("item", item_counts),
        ("augment", augment_counts),
    ]:
        token_to_id, id_to_token = make_mapping(counter, min_count)
        vocab[name] = {
            "token_to_id": token_to_id,
            "id_to_token": id_to_token,
        }
    return vocab


def token_id(vocab_section, token):
    return vocab_section["token_to_id"].get(str(token), 1)


def split_by_match(boards, seed=471, train_ratio=0.7, val_ratio=0.15):
    match_ids = sorted({board.match_id for board in boards})
    if len(match_ids) < 3:
        raise ValueError("need at least 3 matches for train/val/test split")

    rng = random.Random(seed)
    rng.shuffle(match_ids)

    train_end = max(1, int(len(match_ids) * train_ratio))
    val_end = max(train_end + 1, int(len(match_ids) * (train_ratio + val_ratio)))
    val_end = min(val_end, len(match_ids))

    match_split = {}
    for index, match_id in enumerate(match_ids):
        if index < train_end:
            split = "train"
        elif index < val_end:
            split = "val"
        else:
            split = "test"
        match_split[match_id] = split

    splits = {"train": [], "val": [], "test": []}
    for board in boards:
        splits[match_split[board.match_id]].append(board)
    return splits


def vocab_sizes(vocab):
    return {
        "unit": len(vocab["unit"]["id_to_token"]),
        "trait": len(vocab["trait"]["id_to_token"]),
        "item": len(vocab["item"]["id_to_token"]),
        "augment": len(vocab["augment"]["id_to_token"]),
    }


def board_to_graph(board, vocab, torch):
    player_x = torch.tensor(
        [
            board.level / 10.0,
            board.gold_left / 100.0,
            len(board.units) / 12.0,
            len(board.traits) / 20.0,
            sum(1 for trait in board.traits if trait["tier_current"] > 0) / 20.0,
            len(board.items) / 30.0,
            len(board.augments) / 4.0,
        ],
        dtype=torch.float32,
    )

    unit_id = torch.tensor(
        [token_id(vocab["unit"], unit["name"]) for unit in board.units],
        dtype=torch.long,
    )
    unit_x = torch.tensor(
        [
            [unit["tier"] / 3.0, unit["rarity"] / 10.0, unit["num_items"] / 3.0]
            for unit in board.units
        ],
        dtype=torch.float32,
    )

    trait_id = torch.tensor(
        [token_id(vocab["trait"], trait["name"]) for trait in board.traits],
        dtype=torch.long,
    )
    trait_x = torch.tensor(
        [
            [
                trait["num_units"] / 10.0,
                trait["tier_current"] / 5.0,
                trait["style"] / 5.0,
            ]
            for trait in board.traits
        ],
        dtype=torch.float32,
    )

    item_id = torch.tensor(
        [token_id(vocab["item"], item["name"]) for item in board.items],
        dtype=torch.long,
    )
    item_unit_index = torch.tensor(
        [item["unit_index"] for item in board.items],
        dtype=torch.long,
    )
    augment_id = torch.tensor(
        [token_id(vocab["augment"], augment) for augment in board.augments],
        dtype=torch.long,
    )

    return {
        "sample_id": board.sample_id,
        "match_id": board.match_id,
        "player_x": player_x,
        "unit_id": unit_id,
        "unit_x": unit_x,
        "trait_id": trait_id,
        "trait_x": trait_x,
        "item_id": item_id,
        "item_unit_index": item_unit_index,
        "augment_id": augment_id,
        "placement": torch.tensor(float(board.placement), dtype=torch.float32),
        "top4": torch.tensor(float(board.top4), dtype=torch.float32),
    }


def boards_to_graph_splits(boards, vocab, torch, seed=471):
    board_splits = split_by_match(boards, seed=seed)
    return {
        split: [board_to_graph(board, vocab, torch) for board in split_boards]
        for split, split_boards in board_splits.items()
    }


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
