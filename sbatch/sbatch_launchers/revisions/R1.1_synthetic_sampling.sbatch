#!/bin/bash
#SBATCH -J R11_syn
#SBATCH -p gpu_p
#SBATCH --qos gpu_normal
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=200G
#SBATCH -t 06:00:00
#SBATCH --nice=10000
#SBATCH -o /ictstr01/home/icb/alessandro.palma/environment/collab-goettgens-SFC/project_folder/revisions/R1.1_donors/job_logs/R11_syn_%j.out
#SBATCH -e /ictstr01/home/icb/alessandro.palma/environment/collab-goettgens-SFC/project_folder/revisions/R1.1_donors/job_logs/R11_syn_%j.err
set -euo pipefail
REPO_ROOT=$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'WorkDir=\K.*')
cd "$REPO_ROOT"
source /home/icb/alessandro.palma/miniconda3/etc/profile.d/conda.sh
conda activate sc_exp_design_12
python scripts/revisions/R1.1_synthetic_sampling.py "$@"
