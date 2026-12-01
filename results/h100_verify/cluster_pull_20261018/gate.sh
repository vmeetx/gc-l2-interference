#!/bin/bash
#PBS -N gate
#PBS -q gpu
#PBS -j oe
#PBS -l select=1:ncpus=2:ngpus=1
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
