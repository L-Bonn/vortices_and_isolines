#!/bin/bash
#SBATCH --job-name=vorticity_j
#SBATCH --partition=astro3_short
#SBATCH --nodes=1
#SBATCH --mem=40G
#SBATCH --account=astro
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH -o binaryfieldout/slurm-%j.out

NWORKERS=$((SLURM_CPUS_PER_TASK - 1))

srun julia --project=@vorticity --procs=$NWORKERS vorticity_maker_julia.jl "$@"
