#!/bin/bash
#SBATCH --job-name=vort2npy
#SBATCH --partition=astro2_short
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --mem=80G
#SBATCH --account=astro
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=fout/vort2npy-%j.out
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK


srun /groups/astro/rsx187/miniconda3/bin/python -u vorticity_json_to_npy.py
