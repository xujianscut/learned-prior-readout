#!/bin/bash
# usage: run_gpu.sh GPU "fam:n:seed fam:n:seed ..."
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate qddpm
cd /work1/jianxu/mcd/nmi_rev2
for job in $2; do IFS=: read f n s <<< "$job"
  CUDA_VISIBLE_DEVICES=$1 python paired_all.py /work1/jianxu/mcd/param $f $n $s 0 /work1/jianxu/mcd/nmi_rev2/paired >> log_paired_${f}_n${n}_s${s}.log 2>&1
done
