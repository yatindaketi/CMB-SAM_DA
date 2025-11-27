#!/bin/bash
#SBATCH -N 1
#SBATCH -c 12
#SBATCH -p general
#SBATCH -q public
#SBATCH --gpus=a100:1
#SBATCH -t 1-00:00:00
#SBATCH -o slurm.%j.out
#SBATCH -e slurm.%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ydaketi@asu.edu
module load mamba
module load gcc-11.2.0-gcc-11.2.0
source activate SWI
export PYTHONPATH="."
python training/train.py -c configs/sam2.1_test.yaml --output-path /scratch/ydaketi/SWI/medsam_da/MedSAM2-main/exp_log/samda_test --use-cluster 0 --num-gpus 1 --num-nodes 1 &> samda_train_mask_decoder.txt