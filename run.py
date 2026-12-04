import argparse
import os
import random
import json
import numpy as np
import torch
from dataset import load_data     
from train import train_model        

_dataset = 'act'

result_log_dir = './log/' + _dataset
result_weight_dir = './weight/' + _dataset


def getfileindex():
    try:
        files = os.listdir(result_log_dir)
        fileindex = sorted([int(x.split('.')[0]) for x in files ])[-1]
    except:
        fileindex = 0

    return fileindex+1

def run():
    device = 'cuda:0' 
    data_set_config = './Anet.json' 
    num_workers = 20 # 参数 3
    max_iter = 300
    lr = 1e-4
    seed = 3346
    batch_size = 128
    hashcode_size = 64
    loss_ratio = 50
    bias = 0.8
    weight_path = None

    # Set seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    with open(data_set_config, 'r') as f:
        config = json.load(f)
        f.close()
    train_val_data_path = (config['Image'],config['Audio'])

    print("train device:", device)
    print("data_path:", train_val_data_path)
    print("num_workers: ", num_workers)
    print("lr:",lr)
    print("hashcode_size:",hashcode_size)

    # Load dataset
    train_dataloader, val_dataloader, data_dataloader = load_data(
        data_set_config = data_set_config   
        ,batch_size = batch_size
        ,num_workers = num_workers                
        ,pn=5
    )


    # fileindex

    fileindex = str(getfileindex())
    print(fileindex)

    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write('train device: {}\n'.format(device))
        f.write('data_path: {}\n'.format(train_val_data_path))
        f.write('seed = {}\n'.format(seed))
        f.write('batch_size = {}\n'.format(batch_size))
        f.write('num_workers = {}\n'.format(num_workers))
        f.close()

    # Training
    train_model(
        train_loader=train_dataloader
        , q_image_loader=val_dataloader
        , r_image_loader=data_dataloader
        , hashembeding_dim=hashcode_size
        , device=device  
        , max_iter= max_iter
        , lr= lr       
        , fileindex=fileindex
        , result_log_dir=result_log_dir
        , result_weight_dir=result_weight_dir
        , weight_path = weight_path
        , loss_ratio = loss_ratio
        , bias = bias
    )

if __name__ == '__main__':

    run()

