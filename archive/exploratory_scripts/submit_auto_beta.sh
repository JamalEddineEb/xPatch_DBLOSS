#!/encs/bin/tcsh

#SBATCH --partition=pt
#SBATCH --account=hamza
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=AutoBeta_ETT
#SBATCH --output=slurm-%j.out

conda activate /speed-scratch/j_elbeti/myconda

python -u auto_beta_experiment.py
