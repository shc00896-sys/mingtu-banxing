    nj=4
    feat_dir=fbank/tests/ai_tower
    . tools/parse_options.sh || exit 1;

    rm -rf ${feat_dir}/split*
    split_dir=${feat_dir}/split${nj}
    mkdir -p ${split_dir}
    # 1. 将数据集按照行数进行分割
    mkdir -p ${feat_dir}/tmp # 分割后的数据都在这
    line_nums=`wc -l ${feat_dir}/format.data|cut -d' ' -f1`
    if [[ ${line_nums} -lt ${nj} ]];then
        nj=${line_nums}
    fi
    num=`awk 'BEGIN{printf("%d", '${line_nums}'/'${nj}')}'`
    split -l $num ${feat_dir}/format.data -d -a 2 ${feat_dir}/tmp/format.data_

    # 对format.data这个文件按照10009行为一个子集进行分割

    # 2. 将这些文件分别放在fbank/train/{00,01,02,....}下面
    for x in `ls ${feat_dir}/tmp`; do
    {
        suffix=`echo $x|awk -F'_' '{print $NF}'` # 编号
        part_dir=${split_dir}/$suffix
        mkdir -p ${part_dir}
        name=`echo $x|awk -F'_' '{print $1}'` # 文件名
        cp ${feat_dir}/tmp/$x ${part_dir}/$name
        cp ${feat_dir}/utt2dur ${part_dir}/
#        cp fbank/${recog_set}/global_cmvn ${split_dir}
        cp ${feat_dir}/text ${part_dir}
    }
    done
    rm -rf ${feat_dir}/tmp