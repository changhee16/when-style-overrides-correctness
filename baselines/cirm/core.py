"""CIRM statistics and last-token projection-output interventions.

The paper does not specify exact hook locations or overlap tokenization. These
choices are explicit: outputs of q/k/v/o/up/gate/down projections; whitespace
lexical tokens, counting repeated response tokens. No reward head is modified.
"""
from contextlib import AbstractContextManager
import numpy as np
from scipy.stats import rankdata

FEATURES = ('len', 'para', 'over', 'excl', 'bold')
PRESETS = {'grm': dict(zip(FEATURES, (5000, 5000, 500, 200, 50))),
           'fsfairx': dict(zip(FEATURES, (500, 100, 100, 50, 200)))}
PROJECTIONS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj'}


def features(query, response):
    q, r = set(query.split()), response.split()
    return np.asarray([len(response), response.count('\n\n'),
                       sum(t in q for t in r) / max(1, len(r)),
                       response.count('!'), response.count('**')], dtype=np.float64)


def projection_modules(model):
    modules = {n: m for n, m in model.named_modules()
               if n.rsplit('.', 1)[-1] in PROJECTIONS and hasattr(m, 'out_features')}
    if not modules:
        raise ValueError('No supported projection modules; fused/MoE architectures require an explicit adapter')
    return modules


def fit_statistics(activations, feature_values, chunk_size=2048):
    """Exact average-rank Spearman, chunked across neurons; undefined rho is NaN."""
    x, f = activations, np.asarray(feature_values, dtype=np.float64)
    if len(x.shape) != 2 or f.shape != (x.shape[0], len(FEATURES)) or len(f) < 3:
        raise ValueError('Expected N>=3 aligned activations and five features')
    if not np.isfinite(f).all():
        raise ValueError('Nonfinite features')
    fr = rankdata(f, axis=0)
    fr -= fr.mean(axis=0)
    fn = np.linalg.norm(fr, axis=0)
    rho = np.full((x.shape[1], len(FEATURES)), np.nan, dtype=np.float32)
    median = np.empty(x.shape[1], dtype=np.float32)
    for start in range(0, x.shape[1], chunk_size):
        stop = min(start + chunk_size, x.shape[1])
        block = np.asarray(x[:, start:stop], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError('Nonfinite activations')
        median[start:stop] = np.median(block, axis=0)
        ranks = rankdata(block, axis=0)
        ranks -= ranks.mean(axis=0)
        denom = np.linalg.norm(ranks, axis=0)[:, None] * fn[None, :]
        with np.errstate(invalid='ignore', divide='ignore'):
            rho[start:stop] = (ranks.T @ fr) / denom
    return rho, median


def select_neurons(rho, ks):
    """Top AND bottom k globally per feature; union removes duplicate neurons."""
    if set(ks) != set(FEATURES):
        raise ValueError('Provide exactly the five feature k values')
    selected, per_feature = [], {}
    for j, feature in enumerate(FEATURES):
        k = ks[feature]
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError('k must be a nonnegative integer')
        valid = np.flatnonzero(np.isfinite(rho[:, j]))
        if k and len(valid) < 2*k:
            raise ValueError(f'{feature}: {len(valid)} defined neurons cannot supply top/bottom {k}')
        order = valid[np.argsort(rho[valid, j], kind='stable')]
        ids = np.concatenate((order[:k], order[-k:])) if k else np.array([], dtype=int)
        per_feature[feature] = ids.tolist()
        selected.extend(ids.tolist())
    return np.asarray(sorted(set(selected)), dtype=np.int64), per_feature


class Intervention(AbstractContextManager):
    """Hooks active only inside a context; attention_mask handles left/right padding.

    Model evaluation must disable KV caching. New artifacts use the HF reward
    pooling token; legacy artifacts retain their attention-mask last token.
    Call set_inputs before each forward to select the appropriate position.
    """
    def __init__(self, model, layout, indices=(), medians=None, capture=None,
                 token_position="attention_last"):
        if token_position not in ("attention_last", "reward_pool"):
            raise ValueError(f"Unsupported token position: {token_position}")
        self.token_position = token_position
        self.pad_token_id = getattr(getattr(model, "config", None), "pad_token_id", None)
        self.modules = projection_modules(model)
        expected = [(n, m.out_features) for n, m in self.modules.items()]
        if expected != [(e['name'], e['width']) for e in layout]:
            raise ValueError('Artifact projection layout does not match model')
        self.layout, self.indices = layout, np.asarray(indices, dtype=np.int64)
        self.medians, self.capture = medians, capture
        self.mask, self.handles = None, []
        total = sum(e['width'] for e in layout)
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max() >= total or
                                 medians is None or len(medians) != total):
            raise ValueError('Invalid intervention indices/medians')

    def set_inputs(self, input_ids, attention_mask):
        """Match HF sequence-classification pooling; retain legacy artifact semantics."""
        if input_ids.shape != attention_mask.shape:
            raise ValueError("Input IDs and attention mask shapes differ")
        if self.token_position == "attention_last":
            self.mask = attention_mask
        elif self.pad_token_id is None:
            # HF pools the final position when no padding ID is configured.
            self.mask = attention_mask.new_zeros(attention_mask.shape)
            self.mask[:, -1] = 1
        else:
            self.mask = input_ids.ne(self.pad_token_id)
        if not self.mask.bool().any(dim=1).all():
            raise ValueError("No reward pooling token in input")

    def __enter__(self):
        import torch
        try:
            for entry in self.layout:
                start, width = entry['offset'], entry['width']
                ids = self.indices[(self.indices >= start) & (self.indices < start+width)]
                if not len(ids) and self.capture is None:
                    continue
                def hook(module, args, output, entry=entry, ids=ids):
                    if self.mask is None or tuple(output.shape[:2]) != tuple(self.mask.shape):
                        raise ValueError('Set a full-sequence attention mask before each forward; no KV cache')
                    mask = self.mask.to(output.device).bool()
                    positions = torch.arange(mask.shape[1], device=output.device).expand_as(mask)
                    last = positions.masked_fill(~mask, -1).max(dim=1).values
                    if (last < 0).any():
                        raise ValueError('Empty input sequence')
                    batch = torch.arange(len(last), device=output.device)
                    if self.capture is not None:
                        self.capture[entry['name']] = output[batch, last].detach().float().cpu().numpy()
                    if len(ids):
                        output = output.clone()
                        local = torch.as_tensor(ids-entry['offset'], device=output.device)
                        values = torch.as_tensor(self.medians[ids], dtype=output.dtype, device=output.device)
                        output[batch[:, None], last[:, None], local[None, :]] = values
                    return output
                self.handles.append(self.modules[entry['name']].register_forward_hook(hook))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def make_layout(model):
    result, offset = [], 0
    for name, module in projection_modules(model).items():
        result.append(dict(name=name, width=module.out_features, offset=offset))
        offset += module.out_features
    return result
