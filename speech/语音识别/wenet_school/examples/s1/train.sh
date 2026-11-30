#!/bin/bash

# Copyright 2019 Mobvoi Inc. All Rights Reserved.

. ./path.sh || exit 1;
. ./cmd.sh || exit 1;

# Use this to control how many gpu you use, It's 1-gpu training if you specify
# just 1gpu, otherwise it's is multiple gpu training based on DDP in pytorch
export CUDA_VISIBLE_DEVICES="-1"
decoding_gpu=-1
python=/Work18/2020/xuqiang/Anaconda3/envs/torch17/bin/python
stage=4 # start from 0 if you need to start from data preparation
stop_stage=4
average_model=1
# data
data=/Work20/2020/xuqiang/save_history/wenet_new/examples/aishell/s1/AishellData
data_url=www.openslr.org/resources/33

nj=16
feat_dir=fbank
# dict=/Work20/2020/xuqiang/wenet/examples/aishell/s1/data/dict/lang_char.txt
dict=data/lang_char.txt

# train_set=train_sp
train_set=train
# Optional train_config
# 1. conf/train_transformer.yaml: Standard transformer
# 2. conf/train_conformer.yaml: Standard conformer
# 3. conf/train_unified_conformer.yaml: Unified dynamic chunk causal conformer
# train_config=conf/train_unified_conformer_teacher.yaml
# train_config=conf/train_unified_conformer_student_base.yaml
train_config=kd_conf/conformer_pkd.yaml
# train_config=conf/train_unified_conformer.yaml
dir=kd/PKD/student_cpu                                    

fbank_conf=conf/fbank.conf
cmvn=true
compress=true
checkpoint=

# use average_checkpoint will get better result
average_checkpoint=true
decode_checkpoint=$dir/final.pt
average_num=20
# decode_modes="ctc_greedy_search ctc_prefix_beam_search attention attention_rescoring"
decode_modes="attention"

. utils/parse_options.sh || exit 1;

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    # # 防止已经训练过的结构被覆盖
    # if [ -d "$dir" ];then
    #     echo "Warning: the $dir exists!!!"
    #     read -p "Please input Y to continue..." flag
    #     if [[ $flag == "Y" ]];then
    #         echo "continue..."
    #     else
    #         exit 1
    #     fi
    # fi
    # Training
    mkdir -p $dir
    INIT_FILE=$dir/ddp_init
    rm -f $INIT_FILE # delete old one before starting
    init_method=file://$(readlink -f $INIT_FILE)
    echo "$0: init method is $init_method"
    # backup the code for the current experiment
    num_gpus=$(echo $CUDA_VISIBLE_DEVICES | awk -F "," '{print NF}')
    # Use "nccl" if it works, otherwise use "gloo"
    dist_backend="nccl"
    cp ${feat_dir}/${train_set}/global_cmvn $dir
    cmvn_opts=
    $cmvn && cmvn_opts="--cmvn ${dir}/global_cmvn"
    # train.py will write $train_config to $dir/train.yaml with model input
    # and output dimension, train.yaml will be used for inference or model
    # export later

    for ((i = 0; i < $num_gpus; ++i)); do
    {
        gpu_id=$(echo $CUDA_VISIBLE_DEVICES | cut -d',' -f$[$i+1])
        $python wenet/bin/train.py --gpu $gpu_id \
            --config $train_config \
            --log_path $dir/train.log \
            --train_data $feat_dir/$train_set/format.data \
            --cv_data $feat_dir/dev/format.data \
            ${checkpoint:+--checkpoint $checkpoint} \
            --model_dir $dir \
            --ddp.init_method $init_method \
            --ddp.world_size $num_gpus \
            --ddp.rank $i \
            --ddp.dist_backend $dist_backend \
            --num_workers 8 \
            --seed 777 \
            $cmvn_opts
    }&
    done
    wait
fi

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    # Test model, please specify the model you want to test by --checkpoint
    # TODO, Add model average here
    if [ ${average_model} -ge 0 ]; then
        # mkdir -p $dir/test
        if [ ${average_checkpoint} == true ]; then
            decode_checkpoint=$dir/avg_${average_num}.pt
            echo "do model average and final checkpoint is $decode_checkpoint"
            # $python wenet/bin/average_model.py \
            #     --dst_model $decode_checkpoint \
            #     --src_path $dir  \
            #     --num ${average_num} \
            #     --val_best
        fi
    fi
    # Specify decoding_chunk_size if it's a unified dynamic chunk trained model
    # -1 for full chunk
    
    decoding_chunk_size=16
    ctc_weight=0.5
    for mode in ${decode_modes}; do
    {
        test_dir=$dir/streaming/test_${mode}
        mkdir -p $test_dir
        $python wenet/bin/recognize.py --gpu $decoding_gpu \
            --mode $mode \
            --config $dir/train.yaml \
            --test_data $feat_dir/test/format.data \
            --checkpoint $decode_checkpoint \
            --beam_size 10 \
            --batch_size 1 \
            --penalty 0.0 \
            --dict $dict \
            --ctc_weight $ctc_weight \
            --result_file $test_dir/text \
            ${decoding_chunk_size:+--decoding_chunk_size $decoding_chunk_size}
         $python tools/compute-wer.py --char=1 --v=1 \
            $feat_dir/test/text $test_dir/text > $test_dir/wer
    } &
    done
    wait

fi

if [ ${stage} -le 6 ] && [ ${stop_stage} -ge 6 ]; then
    # Test model, please specify the model you want to test by --checkpoint
    # TODO, Add model average here
    if [ ${average_model} -ge 0 ]; then
        # mkdir -p $dir/test
        if [ ${average_checkpoint} == true ]; then
            decode_checkpoint=$dir/avg_${average_num}.pt
            echo "do model average and final checkpoint is $decode_checkpoint"
            # $python wenet/bin/average_model.py \
            #     --dst_model $decode_checkpoint \
            #     --src_path $dir  \
            #     --num ${average_num} \
            #     --val_best
        fi
    fi
    # Specify decoding_chunk_size if it's a unified dynamic chunk trained model
    # -1 for full chunk
    
    decoding_chunk_size=-1
    ctc_weight=0.5
    for mode in ${decode_modes}; do
    {
        test_dir=$dir/nonstreaming/test_${mode}
        mkdir -p $test_dir
        $python wenet/bin/recognize.py --gpu $decoding_gpu \
            --mode $mode \
            --config $dir/train.yaml \
            --test_data $feat_dir/test/format.data \
            --checkpoint $decode_checkpoint \
            --beam_size 10 \
            --batch_size 1 \
            --penalty 0.0 \
            --dict $dict \
            --ctc_weight $ctc_weight \
            --result_file $test_dir/text \
            ${decoding_chunk_size:+--decoding_chunk_size $decoding_chunk_size}
         $python tools/compute-wer.py --char=1 --v=1 \
            $feat_dir/test/text $test_dir/text > $test_dir/wer
    } &
    done
    wait

fi