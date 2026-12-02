#!/bin/bash
#SBATCH --job-name=ANALref
#SBATCH --account=astro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=sleout/refined-%A_%a.out
# array job, one folder per task; partition, cpus, memory, time and array range are given to sbatch:
# sbatch -p astro2_short --cpus-per-task=32 --mem=60G --time=12:00:00 --array=0-25 \
#   run_runANALYSIS_refined.sh runlists/refined_high_c0.txt high link,lp,drive,correlation
# args: folder list file, saddle rule (high/centre), comma separated steps (see runANALYSIS_refined.py)
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
# one thread per Pool worker, otherwise numexpr (zipper) and numpy oversubscribe the cores
export NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

LIST=$1
RULE=$2
STEPS=$3
shift 3 # anything after LIST RULE STEPS goes to runANALYSIS_refined.py, e.g. --drive-maxloops 1000 --t-max 5000

echo "starting now: task $SLURM_ARRAY_TASK_ID of $LIST, rule $RULE, steps $STEPS, extra args: $*, $SLURM_CPUS_PER_TASK cpus"

srun /groups/astro/rsx187/miniconda3/bin/python runANALYSIS_refined.py --folders $LIST --index $SLURM_ARRAY_TASK_ID --saddle-rule $RULE --steps $STEPS "$@"
