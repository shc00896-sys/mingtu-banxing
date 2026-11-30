#!/bin/bash

. ./path.sh || exit 1;

python=/home/pi/ASR/torch17/bin/python3.9
#python=/home/pi/ASR/xuqiang/bin/python3.9

recognize=1
path=data/BAC009S0724W0121.wav
conf_path=kd_conf/fbank.conf
feat_dir=fbank
dict=data/lang_char.txt

# Optional train_config
train_config=kd_conf/conformer_pkd.yaml
dir=pkd

decode_checkpoint=$dir/avg_20.pt
# decode_modes="ctc_greedy_search ctc_prefix_beam_search attention attention_rescoring"
# decode_modes="online_attention"
decode_modes="attention"

if [ ${recognize} -eq 1 ] ; then
    # Specify decoding_chunk_size if it's a unified dynamic chunk trained model
    # -1 for full chunk
    
    for mode in ${decode_modes}; do
    {
        test_dir=$dir/result/test_${mode}
        mkdir -p $test_dir
        $python wenet/bin/recognize.py --gpu -1 \
            --mode $mode \
            --config $dir/train.yaml \
            --wav_path $path \
            --test_data $feat_dir/test/format.data \
            --checkpoint $decode_checkpoint \
            --beam_size 10 \
            --batch_size 1 \
            --penalty 0.0 \
            --dict $dict \
            --ctc_weight 0.5 \
            --result_file $test_dir/text \
            --decoding_chunk_size -1
    } &
    done
    wait

fi
