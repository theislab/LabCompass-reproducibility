#!/bin/bash
#SBATCH -J R11_paperfig
#SBATCH -p cpu_p
#SBATCH --qos cpu_normal
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --nice=10000
#SBATCH -o /ictstr01/home/icb/alessandro.palma/environment/collab-goettgens-SFC/project_folder/revisions/R1.1_donors/job_logs/R11_paperfig_%j.out
#SBATCH -e /ictstr01/home/icb/alessandro.palma/environment/collab-goettgens-SFC/project_folder/revisions/R1.1_donors/job_logs/R11_paperfig_%j.err
set -euo pipefail
REPO_ROOT=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'WorkDir=\K.*')
cd "$REPO_ROOT"
source /home/icb/alessandro.palma/miniconda3/etc/profile.d/conda.sh
conda activate sc_exp_design_12
python scripts/revisions/R1.1_paper_figures.py
