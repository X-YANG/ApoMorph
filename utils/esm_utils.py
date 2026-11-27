import torch
import numpy as np
from typing import List, Dict, Any, Tuple



class ESMEmbedder:
    def __init__(self, device: str = 'cpu', model_name: str = 'esm2_t33_650M_UR50D'):
        self.device = device
        try:
            model_fn = getattr(__import__('esm').pretrained, model_name)
        except AttributeError:
            raise ValueError(f"Unknown ESM model: {model_name}")
        self.model, self.alphabet = model_fn()
        self.model.eval().to(self.device)
        self.batch_converter = self.alphabet.get_batch_converter()

    @torch.no_grad()
    def embed(self, seq: str) -> np.ndarray:
        if len(seq) == 0:
            raise ValueError("Empty sequence for ESM embedding")
        data = [("chain", seq)]
        _, _, batch_tokens = self.batch_converter(data)
        results = self.model(batch_tokens.to(self.device),
                             repr_layers=[33],
                             return_contacts=False)
        reps = results["representations"][33][0, 1:-1, :].detach().cpu().numpy().astype(np.float32)
        if reps.shape[0] != len(seq):
            raise RuntimeError(f"ESM output length mismatch: {reps.shape[0]} vs {len(seq)}")
        return reps  # (L,1280)


def map_residue_embedding_to_atoms(esm_res_emb: np.ndarray,
                                   residue_keys: List[Tuple[str, int, str]],
                                   atom_res_keys: List[Tuple[str, int, str]]) -> np.ndarray:
    key_to_idx = {k: i for i, k in enumerate(residue_keys)}
    D = esm_res_emb.shape[1]
    out = np.zeros((len(atom_res_keys), D), dtype=np.float32)
    for i, k in enumerate(atom_res_keys):
        if k not in key_to_idx:
            raise ValueError(f"Pocket residue key {k} not found in ESM residue_keys")
        out[i] = esm_res_emb[key_to_idx[k]]
    return out  # (N_atom,1280)




