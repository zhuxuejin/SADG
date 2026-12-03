"""Pure-PyTorch implementation of instruction/CFG/FCG SADG computation."""
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from .graph import compute_prior, induced_edges


# These execution limits do not alter the architecture or saved configuration.
# A function is indivisible so that block/function attention retains its complete
# normalization domain; an unusually large function can exceed the soft limit.
_INFERENCE_MAX_FUNCTIONS = 128
_INFERENCE_MAX_INSTRUCTIONS = 8192


def _inference_function_batches(graph, active, max_functions, max_instructions):
    """Partition active function IDs in order, without dropping any instructions."""
    if max_functions < 1 or max_instructions < 1:
        raise ValueError("Inference batch limits must be positive")
    start, instructions = 0, 0
    for position, function_id in enumerate(active):
        count = sum(len(block) for block in graph.functions[int(function_id)].blocks)
        if position > start and (position - start >= max_functions or
                                 instructions + count > max_instructions):
            yield active[start:position]
            start, instructions = position, 0
        instructions += count
    if start < len(active):
        yield active[start:]


def segment_softmax(values, groups, size):
    """Stable differentiable softmax within segments, including empty segments."""
    if values.numel() == 0:
        return values
    maximum = values.new_full((size,), -torch.inf)
    maximum.scatter_reduce_(0, groups, values, reduce="amax", include_self=True)
    numerator = (values - maximum[groups]).exp()
    denominator = values.new_zeros(size).index_add(0, groups, numerator)
    return numerator / denominator[groups].clamp_min(torch.finfo(values.dtype).tiny)


class AdditiveScorer(nn.Module):
    def __init__(self, dim, hidden, bias=True):
        super().__init__()
        self.project = nn.Linear(dim, hidden, bias=bias)
        self.vector = nn.Linear(hidden, 1, bias=False)

    def forward(self, values):
        return self.vector(torch.tanh(self.project(values))).squeeze(-1)


class CFGLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.neighbor = nn.Linear(dim, dim, bias=False)
        self.self_projection = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, states, edges, nodewise=False):
        message = torch.zeros_like(states)
        if edges.numel() and not nodewise:
            src, dst = edges.unbind(1)
            message.index_add_(0, dst, self.neighbor(states)[src])
            degree = torch.bincount(dst, minlength=len(states)).clamp_min(1)
            message = message / degree[:, None]
        return self.norm(states + self.self_projection(states) + message)


class FunctionEncoder(nn.Module):
    """Batch chunks across functions, retain all instruction states for pooling.

    Hash features are mean-composed into an instruction vector. GRU state resets
    at contiguous chunk boundaries, but attention normalizes over every actual
    instruction in the complete block. Padding never enters that normalization.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim = 2 * config.gru_hidden
        self.embedding = nn.Embedding(config.feature_buckets, config.token_dim, padding_idx=0)
        self.gru = nn.GRU(config.token_dim, config.gru_hidden, batch_first=True, bidirectional=True)
        self.bag_projection = nn.Linear(config.token_dim, dim)
        self.block_score = AdditiveScorer(dim, config.score_dim, bias=False)
        self.cfg_layers = nn.ModuleList([CFGLayer(dim) for _ in range(config.cfg_layers)])
        self.function_score = AdditiveScorer(dim, config.score_dim, bias=True)
        self.dropout = nn.Dropout(config.dropout)

    def _chunk_vectors(self, chunks, masked):
        device = self.embedding.weight.device
        flattened = [feature for chunk in chunks for instruction in chunk for feature in (instruction or [0])]
        sizes = [len(instruction or [0]) for chunk in chunks for instruction in chunk]
        ids = torch.tensor(flattened, dtype=torch.long, device=device)
        offsets = torch.tensor(np.cumsum([0] + sizes[:-1]), dtype=torch.long, device=device)
        composed = F.embedding_bag(ids, self.embedding.weight, offsets, mode="mean", padding_idx=0)
        sequences = list(composed.split([len(chunk) for chunk in chunks]))
        padded = pad_sequence(sequences, batch_first=True)
        keep_content = torch.tensor([not value for value in masked], dtype=padded.dtype, device=device)
        padded = padded * keep_content[:, None, None]
        lengths = torch.tensor([len(chunk) for chunk in chunks], dtype=torch.long)
        if self.config.block_mode == "gru":
            packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
            encoded, _ = self.gru(packed)
            result, _ = pad_packed_sequence(encoded, batch_first=True)
        else:
            result = padded
        valid = torch.arange(result.shape[1], device=device)[None, :] < lengths.to(device)[:, None]
        return result[valid]

    def forward(self, graph, active, mask_functions=None):
        cfg = self.config
        device = self.embedding.weight.device
        masked_set = set() if mask_functions is None else {int(i) for i in mask_functions}
        blocks, block_function, cfg_edges = [], [], []
        chunks, chunk_owner, chunk_masked = [], [], []
        for local_id, original_id in enumerate(active):
            function = graph.functions[int(original_id)]
            if not function.blocks:
                raise ValueError(f"Function {function.function_id} has no basic blocks")
            offset = len(blocks)
            block_function.extend([local_id] * len(function.blocks))
            blocks.extend(function.blocks)
            edges = np.asarray(function.edges, dtype=np.int64).reshape(-1, 2)
            if edges.size and (edges.min() < 0 or edges.max() >= len(function.blocks)):
                raise ValueError("CFG endpoint outside the function's basic-block range")
            cfg_edges.extend((edges + offset).tolist())
            for local_block, instructions in enumerate(function.blocks):
                for start in range(0, len(instructions), cfg.chunk_length):
                    chunk = instructions[start:start + cfg.chunk_length]
                    chunks.append(chunk)
                    chunk_owner.append(offset + local_block)
                    chunk_masked.append(int(original_id) in masked_set)
        state_dim = 2 * cfg.gru_hidden if cfg.block_mode == "gru" else cfg.token_dim
        state_parts, owner_parts = [], []
        for start in range(0, len(chunks), cfg.encoding_batch_size):
            end = start + cfg.encoding_batch_size
            batch = chunks[start:end]
            state_parts.append(self._chunk_vectors(batch, chunk_masked[start:end]))
            owner_parts.extend([owner for chunk, owner in zip(batch, chunk_owner[start:end])
                                for _ in chunk])
        if state_parts:
            states = torch.cat(state_parts, dim=0)
            owners = torch.tensor(owner_parts, dtype=torch.long, device=device)
            if cfg.block_mode == "gru":
                attention = segment_softmax(self.block_score(states), owners, len(blocks))
                block_states = states.new_zeros((len(blocks), state_dim)).index_add(
                    0, owners, attention[:, None] * states)
            else:
                block_states = states.new_zeros((len(blocks), state_dim)).index_add(0, owners, states)
                counts = torch.bincount(owners, minlength=len(blocks)).clamp_min(1)
                block_states = block_states / counts[:, None]
        else:
            block_states = self.embedding.weight.new_zeros((len(blocks), state_dim))
        if cfg.block_mode == "bag":
            block_states = self.bag_projection(block_states)
        edges = torch.tensor(cfg_edges, dtype=torch.long, device=device).reshape(-1, 2)
        for layer in self.cfg_layers:
            block_states = self.dropout(layer(block_states, edges, nodewise=cfg.cfg_mode == "nodewise"))
        groups = torch.tensor(block_function, dtype=torch.long, device=device)
        if cfg.function_pool == "attention":
            weight = segment_softmax(self.function_score(block_states), groups, len(active))
        else:
            weight = 1. / torch.bincount(groups, minlength=len(active))[groups].to(block_states.dtype)
        return block_states.new_zeros((len(active), 2 * cfg.gru_hidden)).index_add(
            0, groups, weight[:, None] * block_states)


class EdgeAttentionHead(nn.Module):
    def __init__(self, dim, score_dim, floor):
        super().__init__()
        self.source_score = nn.Linear(dim, score_dim, bias=False)
        self.target_score = nn.Linear(dim, score_dim, bias=False)
        self.attention_vector = nn.Linear(2 * score_dim, 1, bias=False)
        self.message = nn.Linear(dim, dim, bias=False)
        self.self_projection = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.gate_intercept = nn.Parameter(torch.zeros(()))
        self.gate_slope = nn.Parameter(torch.zeros(()))
        self.floor = floor

    def gate(self, strengths):
        return self.floor + (1. - self.floor) * torch.sigmoid(
            self.gate_intercept + F.softplus(self.gate_slope) * strengths)

    def forward(self, states, edges, strengths, mode="both"):
        incoming = torch.zeros_like(states)
        if edges.numel():
            src, dst = edges.unbind(1)
            content = torch.cat((self.source_score(states)[src], self.target_score(states)[dst]), dim=-1)
            score = F.leaky_relu(self.attention_vector(content).squeeze(-1), negative_slope=.2)
            gate = (torch.ones_like(strengths) if mode == "none" else
                    self.gate(torch.ones_like(strengths) if mode == "constant" else strengths))
            if mode in {"both", "normalization", "constant", "permuted"}:
                score = score + gate.log()
            attention = segment_softmax(score, dst, len(states))
            if mode in {"both", "amplitude", "constant", "permuted"}:
                attention = attention * gate
            incoming.index_add_(0, dst, attention[:, None] * self.message(states)[src])
        return self.norm(states + self.self_projection(states) + incoming)


class FCGAttentionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([EdgeAttentionHead(config.graph_dim, config.graph_score_dim,
                                                     config.gate_floor) for _ in range(config.heads)])

    def forward(self, states, edges, strengths, mode):
        return torch.stack([head(states, edges, strengths, mode) for head in self.heads]).mean(0)


class EdgeWeightedGCNLayer(nn.Module):
    """Directed degree-normalized edge-weighted control, with learned self path."""
    def __init__(self, dim):
        super().__init__()
        self.message = nn.Linear(dim, dim, bias=False)
        self.self_projection = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, states, edges, strengths):
        incoming = torch.zeros_like(states)
        if edges.numel():
            src, dst = edges.unbind(1)
            outgoing_degree = strengths.new_zeros(len(states)).index_add(0, src, strengths)
            incoming_degree = strengths.new_zeros(len(states)).index_add(0, dst, strengths)
            coefficient = strengths / (outgoing_degree[src] * incoming_degree[dst]).sqrt().clamp_min(1e-12)
            incoming.index_add_(0, dst, coefficient[:, None] * self.message(states)[src])
        return self.norm(states + self.self_projection(states) + incoming)


class SADG(nn.Module):
    def __init__(self, config):
        super().__init__()
        options = {"block_mode": {"gru", "bag"}, "cfg_mode": {"graph", "nodewise"},
                   "function_pool": {"attention", "mean"},
                   "fcg_mode": {"eagat", "nodewise", "gat", "gcn", "none"},
                   "gate_mode": {"both", "none", "normalization", "amplitude", "constant", "permuted"}}
        for name, valid in options.items():
            if getattr(config, name) not in valid:
                raise ValueError(f"Invalid {name}: {getattr(config, name)}")
        if config.chunk_length < 1 or config.encoding_batch_size < 1 or config.heads < 1:
            raise ValueError("chunk_length, encoding_batch_size and heads must be positive")
        if not 0 < config.gate_floor < 1:
            raise ValueError("gate_floor must lie in (0,1)")
        self.config = config
        self.encoder = FunctionEncoder(config)
        self.input_projection = nn.Linear(2 * config.gru_hidden, config.graph_dim)
        factory = ((lambda: EdgeWeightedGCNLayer(config.graph_dim)) if config.fcg_mode == "gcn"
                   else (lambda: FCGAttentionLayer(config)))
        self.graph_layers = nn.ModuleList([factory() for _ in range(config.graph_layers)])
        self.dropout = nn.Dropout(config.dropout)
        self.readout_score = nn.Linear(config.graph_dim, 1, bias=False)
        self.classifier = nn.Sequential(nn.Linear(config.graph_dim, config.score_dim), nn.ReLU(),
                                        nn.Dropout(config.dropout), nn.Linear(config.score_dim, 1))

    def encode_functions(self, graph, active=None, mask_functions=None):
        active = self._active(graph, active)
        # CFGs have no inter-function edges. In inference we can release all
        # instruction/CFG intermediates after each function batch and retain only
        # the pooled function vectors. The subsequent FCG and readout still use
        # every active node together. Do not change training/dropout execution,
        # including eval-mode calls made with gradients for attribution.
        if (self.training or torch.is_grad_enabled() or not len(active) or
                any(module.training for module in self.encoder.modules())):
            return self.encoder(graph, active, mask_functions)
        masks = None if mask_functions is None else tuple(mask_functions)
        parts = [self.encoder(graph, batch, masks) for batch in
                 _inference_function_batches(graph, active, _INFERENCE_MAX_FUNCTIONS,
                                             _INFERENCE_MAX_INSTRUCTIONS)]
        return torch.cat(parts, dim=0)

    @staticmethod
    def _active(graph, active):
        return np.arange(len(graph.functions), dtype=np.int64) if active is None else np.asarray(active, dtype=np.int64)

    def forward_from_features(self, graph, features, active=None, prior=None):
        active = self._active(graph, active)
        local_edges, edge_ids = induced_edges(graph, active)
        prior = compute_prior(graph, self.config) if prior is None else prior
        if len(prior.w) != len(graph.functions) or len(prior.e) != len(graph.edges):
            raise ValueError("Pass frozen full-APK priors, not a recomputed sampled prior")
        if features.shape != (len(active), 2 * self.config.gru_hidden):
            raise ValueError("Function feature matrix has an incompatible shape")
        device = features.device
        edges = torch.as_tensor(local_edges, dtype=torch.long, device=device)
        full_strengths = prior.e
        if self.config.gate_mode == "permuted":
            # Permute before subsetting, so a sampled-edge replay keeps its control.
            identity = graph.apk_id + "\0" + "\0".join(f.function_id for f in graph.functions)
            seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "little")
            full_strengths = np.random.default_rng(seed).permutation(full_strengths)
        strengths = torch.as_tensor(full_strengths[edge_ids], dtype=features.dtype, device=device)
        states = self.input_projection(features)
        mode = self.config.fcg_mode
        for layer in self.graph_layers if mode != "none" else []:
            if mode == "gcn":
                states = layer(states, edges, strengths)
            else:
                gate_mode = "none" if mode in {"gat", "nodewise"} else self.config.gate_mode
                layer_edges = edges[:0] if mode == "nodewise" else edges
                states = layer(states, layer_edges, strengths, gate_mode)
            states = self.dropout(states)
        scores = self.readout_score(states).squeeze(-1)
        if self.config.readout_prior:
            weights = torch.as_tensor(prior.w[active], dtype=states.dtype, device=device)
            scores = scores + self.config.delta * (weights - 1.)
        omega = scores.softmax(dim=0)
        graph_vector = (omega[:, None] * states).sum(dim=0)
        logit = self.classifier(graph_vector).reshape(())
        return {"logit": logit, "probability": logit.sigmoid(), "omega": omega,
                "active": active, "function_ids": [graph.functions[i].function_id for i in active],
                "graph_vector": graph_vector, "node_states": states}

    def forward(self, graph, active=None, prior=None, mask_functions=None):
        active = self._active(graph, active)
        # Validate before indexing function objects or spending encoder work.
        induced_edges(graph, active)
        features = self.encode_functions(graph, active, mask_functions)
        return self.forward_from_features(graph, features, active, prior)
