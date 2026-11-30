import os
j=0
with open ('metadata.csv', "r") as total, open ('train_0.txt','w') as train, open ('val_0.txt','w') as val:
     total_text = total.readlines()
     for line in total_text:
        parts = line.strip().split('|')
        base_name = 'data/chinese/biaobei/wavs/'+parts[0]+'.wav'
        text = parts[2]
        speaker = str(0)
        if (j<5000):
           train.write(base_name+'|'+text+'|'+speaker+'\n')
        if (j>=5000 and j<5200):
           val.write(base_name+'|'+text+'|'+speaker+'\n')
        j=j+1
         
        
