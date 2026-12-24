from datetime import datetime
import os
import logging
import sys
import traceback
import uuid

import anndata as ad
import hydra
import matplotlib
matplotlib.use("Agg")                      # <-- ADDED (headless)
import matplotlib.pyplot as plt            # <-- ADDED
from omegaconf import DictConfig
import pandas as pd                        # <-- ADDED
from sklearn.preprocessing import LabelEncoder
import torch
from tqdm import tqdm
import numpy as np

from pathlib import Path

from labcompass.utils import set_reproducibility

REPO_ROOT = Path("/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/collab-goettgens-SFC/shared_utils")
DATA_ROOT = "/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/output"
os.environ["REPO_ROOT"] = str(REPO_ROOT)
os.environ["DATA_ROOT"] = DATA_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] - %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

DEVICE = "cuda"
DTYPE = torch.float32


@hydra.main(
    version_base=None,
    config_path="/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/collab-goettgens-SFC/forward/direct_pheno_prediction/config",
    config_name="linear"
)
def main(config: DictConfig) -> float:
    sys.path.insert(0, "/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/collab-goettgens-SFC/shared_utils")
    from experiment_utils import get_unique_conditions_and_phenotype

    # Create run id 
    run_id = uuid.uuid4().hex[:8]
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_id = f"{ts}_{run_id}"

    # Set reproducibility
    set_reproducibility(config.random_seed)

    # Read adata
    adata = ad.read_h5ad(config.adata_path)

    # Prepare label encoder for cell types
    ct_le = LabelEncoder()
    ct_values = adata.obs[config.ct_col].values
    ct_le.fit(ct_values)
    classes = ct_le.classes_.tolist()[:-1]

    # Prepare data
    X_np, Y_np = get_unique_conditions_and_phenotype(adata, config.protocol_columns, classes)
    X_torch = torch.from_numpy(X_np).to(device=DEVICE, dtype=DTYPE)
    Y_torch = torch.from_numpy(Y_np).to(device=DEVICE, dtype=DTYPE)

    n0, d = X_torch.shape
    _, k = Y_torch.shape

    # Prepare model and optimizer
    model = torch.nn.Linear(d, k).to(dtype=DTYPE, device=DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # Training loop
    pbar = tqdm(range(config.n_steps))
    for step in pbar:
        Y_logits = model(X_torch)
        loss = -(Y_torch*torch.nn.functional.log_softmax(Y_logits, dim=-1)).sum(-1).mean()

        optim.zero_grad()
        loss.backward()
        optim.step()

        if (step + 1)%100 == 0:
            pbar.set_description(f"Loss {loss.item()}")

    # ---- Persist model + metadata (dict format the loading scripts expect) ----
    dump_dir = Path(config.dump_dir) / run_id
    dump_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_features": model.in_features,
            "out_features": model.out_features,
            "classes": classes,
            "protocol_cols": config.protocol_columns,
        },
        dump_dir / "model.pt",
    )

    # ---- Validation on test set (same logic as notebook) ----
    adata_test = ad.read_h5ad(config.test_adata_path)
    X_test_np, Y_test_np = get_unique_conditions_and_phenotype(
        adata_test, config.protocol_columns, classes
    )
    X_test_torch = torch.from_numpy(X_test_np).to(device=DEVICE, dtype=DTYPE)

    with torch.no_grad():
        Y_test_probs = torch.nn.functional.softmax(model(X_test_torch), dim=-1).cpu().numpy()

    pd.DataFrame(Y_test_probs, columns=classes).to_csv(
        dump_dir / "test_predicted_proportions.csv", index=False
    )
    pd.DataFrame(Y_test_np, columns=classes).to_csv(
        dump_dir / "test_observed_proportions.csv", index=False
    )

    # Barplot: observed vs predicted per test condition
    fig, axes = plt.subplots(
        len(Y_test_probs), 1, figsize=(15, 3 * len(Y_test_probs)), sharex=True
    )
    if len(Y_test_probs) == 1:
        axes = [axes]
    x = np.arange(len(classes))
    for i, ax in enumerate(axes):
        ax.bar(x - 0.2, Y_test_np[i],    0.4, label="observed")
        ax.bar(x + 0.2, Y_test_probs[i], 0.4, label="predicted")
        ax.set_title(f"test condition {i}")
        ax.set_ylabel("Proportion")
        if i == 0:
            ax.legend()
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(classes, rotation=90)
    fig.tight_layout()
    fig.savefig(dump_dir / "test_predictions_barplot.png", dpi=150)
    plt.close(fig)

    logger.info(f"Run {run_id}: artifacts written to {dump_dir}")
    return float(loss.item())


if __name__ == "__main__":
    main()
