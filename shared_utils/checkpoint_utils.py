"""Shared checkpoint utilities.

`strip_model` drops the training data embedded in a labcompass model before it is pickled, so that a
checkpoint carries only what inference needs (about 1 GB instead of over 100 GB for a forward model).
Used by scripts/data/slim_checkpoints.py (post-hoc copies of existing checkpoints) and by the training
script when `callbacks.slim_checkpoint=true` (slim checkpoints written directly at the end of training).
"""

from types import SimpleNamespace


def strip_model(model) -> list[str]:
    """Drops everything that exists only for training. Returns what was cleared.

    The training arrays are reachable from several attributes at once
    (`train_data`, `data_manager.adata`, and the dataloaders), and cloudpickle
    keeps the data alive if *any* of them still points at it, so all must go.
    `predict` falls back to `validation_dataloader.batch_size`, so each
    dataloader is replaced by a stand-in carrying just that.
    """
    cleared = []

    # The pipeline reads three things out of the "training" data:
    #   adata.uns  -> z-normalisation params (get_forward_model)
    #   adata.obs  -> cell-type labels (every inverse entry point)
    #   data.perturbation_covariates -> the condition key (loss guidance)
    # Those are metadata; the cell matrices are the bulk and are what goes.
    train_data = getattr(model, "train_data", None)
    if train_data is not None:
        adata = getattr(train_data, "adata", None)
        if adata is not None:
            import anndata as ad

            # only the label columns are ever read (obs[cell_type_column]);
            # the numeric protocol columns are bulk and are published with the data
            labels = adata.obs.select_dtypes(exclude="number")
            train_data.adata = ad.AnnData(obs=labels.copy(), uns=dict(adata.uns))
            cleared.append(
                f"train_data.adata X/obsm/layers/numeric-obs "
                f"(kept {len(labels.columns)} label cols of {len(adata.obs.columns)}, {adata.n_obs} rows)"
            )

        inner = getattr(train_data, "data", None)
        for field in list(vars(train_data)):
            if field in ("adata", "data"):
                continue
            value = getattr(train_data, field, None)
            if value is None:
                continue
            # `perturbation_covariates` is derived from this dict's keys, so the
            # keys stay and only the arrays go
            if field == "perturbation_data" and isinstance(value, dict):
                setattr(train_data, field, {k: None for k in value})
                cleared.append(f"train_data.{field} values (kept {len(value)} keys)")
            else:
                setattr(train_data, field, None)
                cleared.append(f"train_data.{field}")

        if inner is not None:
            inner_adata = getattr(inner, "adata", None)
            if inner_adata is not None:
                inner.adata = None
                cleared.append("train_data.data.adata")
            for field in list(vars(inner)):
                if field in ("adata", "perturbation_covariates"):
                    continue
                value = getattr(inner, field, None)
                if value is None:
                    continue
                if field == "perturbation_data" and isinstance(value, dict):
                    setattr(inner, field, {k: None for k in value})
                    cleared.append(f"train_data.data.{field} values (kept {len(value)} keys)")
                else:
                    setattr(inner, field, None)
                    cleared.append(f"train_data.data.{field}")

    validation = getattr(model, "validation_data", None)
    if validation:
        model.validation_data = {} if isinstance(validation, dict) else None
        cleared.append("validation_data")

    manager = getattr(model, "data_manager", None)
    if manager is not None:
        # the manager and each of its schemas hold their own reference to the
        # same AnnData; every one of them has to go or the data stays pickled
        holders = [("data_manager", manager)]
        holders += [(f"data_manager.{n}", getattr(manager, n, None)) for n in vars(manager)]
        for label, holder in holders:
            if holder is not None and getattr(holder, "adata", None) is not None:
                holder.adata = None
                cleared.append(f"{label}.adata")

    for name in list(vars(model)):
        value = getattr(model, name, None)
        if value is None:
            continue
        if "dataloader" in name:
            # keep batch_size, which predict() reads when none is passed
            setattr(model, name, SimpleNamespace(batch_size=getattr(value, "batch_size", None)))
            cleared.append(f"{name} (kept batch_size)")
        elif "trainer" in name:
            setattr(model, name, None)
            cleared.append(name)

    # the weights are unpickled onto the CPU, so the declared device and the networks are moved there
    # (post-hoc slimming loads onto the CPU already; a model slimmed right after training is still on
    # the GPU); move_model puts it back on a GPU when it is used
    cleared += move_model(model, "cpu")
    return cleared


def move_model(model, device) -> list[str]:
    """Moves a labcompass model to `device`: its declared device (`device`, `device_id`) and every network
    attribute. Returns what was changed. A slim checkpoint is on the CPU; this puts it back on a GPU."""
    import torch

    device = torch.device(device)
    changed = []
    if getattr(model, "device_id", None) is not None and str(model.device_id) != str(device):
        model.device_id = str(device)
        changed.append(f"device_id -> {device}")
    if getattr(model, "device", None) is not None and str(model.device) != str(device):
        model.device = device
        changed.append(f"device -> {device}")
    for name in list(vars(model)):
        value = getattr(model, name, None)
        if isinstance(value, torch.nn.Module):
            tensors = list(value.parameters()) + list(value.buffers())
            if any(t.device != device for t in tensors):
                value.to(device)
                changed.append(f"{name} weights -> {device}")
    return changed
