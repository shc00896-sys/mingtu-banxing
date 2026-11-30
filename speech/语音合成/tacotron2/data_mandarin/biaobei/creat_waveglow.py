import os
with open ('metadata.csv', "r") as total, open ('train_waveglow.txt','w') as train:
     total_text = total.readlines()
     for line in total_text:
        parts = line.strip().split('|')
        base_name = '/home/gongcheng/mellotron/chinese/mellotron-master/data/chinese/biaobei/wavs/'+parts[0]+'.wav'
        train.write(base_name+'\n')
        
