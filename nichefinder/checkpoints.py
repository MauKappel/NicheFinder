"""Load fold checkpoints saved with or without a trainer wrapper."""

import os

import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


def load_fold_checkpoint(model: torch.nn.Module, path: str, device) -> None:
    """Restore every model parameter and buffer, rejecting incompatible states."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Fold checkpoint missing: {path}. Check --checkpoint-root and --models."
        )
    state = torch.load(path, map_location=device, weights_only=True)
    expected_keys = set(model.state_dict())
    # AMPTrainer historically saved its wrapper's state_dict(), which adds
    # 'model.' to every key. Preserve metadata when removing wrapper prefixes.
    while state and set(state) != expected_keys:
        prefix = next(
            (p for p in ("model.", "module.") if all(k.startswith(p) for k in state)),
            None,
        )
        if prefix is None:
            break
        consume_prefix_in_state_dict_if_present(state, prefix)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Incompatible fold checkpoint {path}. Use the model and encoder settings "
            f"from training. Evaluation aborted.\n{exc}"
        ) from exc
    model.eval()
    print(f"Loaded fold checkpoint: {path} ({len(state)} state entries; strict match)")
