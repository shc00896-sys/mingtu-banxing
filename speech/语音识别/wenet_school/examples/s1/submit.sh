#!/bin/bash
#$ -S /bin/bash   #---->使用bash环境执行
#$ -N new_all_loss02_pkd_120_epoch  #----->作业名字
#$ -cwd
#$ -l hostname=gpu06
#export PATH="/Work18/2020/xuqiang/anaconda3/bin:$PATH"
echo "job start time: `date`"
# bash conformer_student_base.sh
# bash auto_pkd.sh
# bash self_kd.sh
# bash teacher_self_kd.sh
# bash self_SASD.sh
# bash pretrained_self_kd.sh
bash pkd.sh
# bash MLFD.sh
# bash kd_conformer_student_PKD.sh
# bash kd_conformer_PKD_1_gpu.sh
#CUDA_VISIBLE_DEVICES=0 /Work18/2020/xuqiang/anaconda3/bin/python run.py -c egs/aishell/conf/transformer.yaml
echo "job end time `date`"
