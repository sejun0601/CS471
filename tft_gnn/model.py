import torch
from torch import nn
import torch.nn.functional as F


def mean_or_zero(x, hidden_dim):
    if x.numel() == 0:
        return x.new_zeros(hidden_dim)
    return x.mean(dim=0)


def aggregate_mean(src, dst_index, dst_count, hidden_dim):
    if src.numel() == 0 or dst_count == 0:
        return src.new_zeros((dst_count, hidden_dim))

    out = src.new_zeros((dst_count, hidden_dim))
    count = src.new_zeros((dst_count, 1))
    out.index_add_(0, dst_index, src)
    count.index_add_(0, dst_index, src.new_ones((src.size(0), 1)))
    return out / count.clamp_min(1.0)


class HeteroLayer(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(dropout)

        self.player_self = nn.Linear(hidden_dim, hidden_dim)
        self.unit_self = nn.Linear(hidden_dim, hidden_dim)
        self.trait_self = nn.Linear(hidden_dim, hidden_dim)
        self.item_self = nn.Linear(hidden_dim, hidden_dim)
        self.augment_self = nn.Linear(hidden_dim, hidden_dim)

        self.player_to_unit = nn.Linear(hidden_dim, hidden_dim)
        self.player_to_trait = nn.Linear(hidden_dim, hidden_dim)
        self.player_to_augment = nn.Linear(hidden_dim, hidden_dim)

        self.unit_to_player = nn.Linear(hidden_dim, hidden_dim)
        self.trait_to_player = nn.Linear(hidden_dim, hidden_dim)
        self.item_to_player = nn.Linear(hidden_dim, hidden_dim)
        self.augment_to_player = nn.Linear(hidden_dim, hidden_dim)

        self.item_to_unit = nn.Linear(hidden_dim, hidden_dim)
        self.unit_to_item = nn.Linear(hidden_dim, hidden_dim)

        self.player_norm = nn.LayerNorm(hidden_dim)
        self.unit_norm = nn.LayerNorm(hidden_dim)
        self.trait_norm = nn.LayerNorm(hidden_dim)
        self.item_norm = nn.LayerNorm(hidden_dim)
        self.augment_norm = nn.LayerNorm(hidden_dim)

    def forward(self, player, unit, trait, item, augment, item_unit_index):
        hidden_dim = self.hidden_dim

        player_msg = self.player_self(player)
        player_msg = player_msg + mean_or_zero(self.unit_to_player(unit), hidden_dim)
        player_msg = player_msg + mean_or_zero(self.trait_to_player(trait), hidden_dim)
        player_msg = player_msg + mean_or_zero(self.item_to_player(item), hidden_dim)
        player_msg = player_msg + mean_or_zero(self.augment_to_player(augment), hidden_dim)

        if unit.size(0):
            item_msg_to_unit = aggregate_mean(
                self.item_to_unit(item),
                item_unit_index,
                unit.size(0),
                hidden_dim,
            )
            unit_msg = self.unit_self(unit)
            unit_msg = unit_msg + self.player_to_unit(player).unsqueeze(0)
            unit_msg = unit_msg + item_msg_to_unit
            unit = self.unit_norm(unit + self.dropout(F.relu(unit_msg)))

        if trait.size(0):
            trait_msg = self.trait_self(trait)
            trait_msg = trait_msg + self.player_to_trait(player).unsqueeze(0)
            trait = self.trait_norm(trait + self.dropout(F.relu(trait_msg)))

        if item.size(0):
            owner_unit = unit[item_unit_index]
            item_msg = self.item_self(item) + self.unit_to_item(owner_unit)
            item = self.item_norm(item + self.dropout(F.relu(item_msg)))

        if augment.size(0):
            augment_msg = self.augment_self(augment)
            augment_msg = augment_msg + self.player_to_augment(player).unsqueeze(0)
            augment = self.augment_norm(augment + self.dropout(F.relu(augment_msg)))

        player = self.player_norm(player + self.dropout(F.relu(player_msg)))
        return player, unit, trait, item, augment


class HeteroTFTGNN(nn.Module):
    def __init__(self, vocab_sizes, hidden_dim=128, layers=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.unit_embedding = nn.Embedding(vocab_sizes["unit"], hidden_dim)
        self.trait_embedding = nn.Embedding(vocab_sizes["trait"], hidden_dim)
        self.item_embedding = nn.Embedding(vocab_sizes["item"], hidden_dim)
        self.augment_embedding = nn.Embedding(vocab_sizes["augment"], hidden_dim)

        self.player_encoder = nn.Linear(7, hidden_dim)
        self.unit_num_encoder = nn.Linear(3, hidden_dim)
        self.trait_num_encoder = nn.Linear(3, hidden_dim)

        self.layers = nn.ModuleList(
            HeteroLayer(hidden_dim, dropout) for _ in range(layers)
        )

        self.rank_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.top4_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_graph(self, graph):
        device = next(self.parameters()).device

        player = self.player_encoder(graph["player_x"].to(device))
        unit = self.unit_embedding(graph["unit_id"].to(device))
        unit = unit + self.unit_num_encoder(graph["unit_x"].to(device))

        trait = self.trait_embedding(graph["trait_id"].to(device))
        trait = trait + self.trait_num_encoder(graph["trait_x"].to(device))

        item = self.item_embedding(graph["item_id"].to(device))
        augment = self.augment_embedding(graph["augment_id"].to(device))
        item_unit_index = graph["item_unit_index"].to(device)

        for layer in self.layers:
            player, unit, trait, item, augment = layer(
                player,
                unit,
                trait,
                item,
                augment,
                item_unit_index,
            )

        return player

    def forward(self, graphs):
        graph_embeddings = torch.stack([self.encode_graph(graph) for graph in graphs])
        rank_logit = self.rank_head(graph_embeddings).squeeze(-1)
        top4_logit = self.top4_head(graph_embeddings).squeeze(-1)
        return rank_logit, top4_logit
