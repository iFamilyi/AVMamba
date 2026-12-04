import os
import torch

from MambaCross import Mamba, MambaConfig, MambaCrossConfig, MambaCrossModel

from transformers import BertModel, BertConfig

from torch import nn
import json



class LayerNormalization(nn.Module):
    ''' Layer normalization module '''

    def __init__(self, d_hid, eps=1e-3):
        super(LayerNormalization, self).__init__()

        self.eps = eps
        self.a_2 = nn.Parameter(torch.ones(d_hid), requires_grad=True)
        self.b_2 = nn.Parameter(torch.zeros(d_hid), requires_grad=True)

    def forward(self, z):
        if z.size(1) == 1:
            return z

        mu = torch.mean(z, keepdim=True, dim=-1)
        sigma = torch.std(z, keepdim=True, dim=-1)
        ln_out = (z - mu.expand_as(z)) / (sigma.expand_as(z) + self.eps)
        ln_out = ln_out * self.a_2.expand_as(ln_out) + self.b_2.expand_as(ln_out)

        return ln_out

class AVMamba(nn.Module):

    def __init__(self, model_config_path, hashcode_size, bias=None):
        super(AVMamba, self).__init__()

        self.model_config_path = model_config_path
        
        with open(model_config_path + '/config.json') as json_file:
            data = json.load(json_file)
        self.hidden_size = data['hidden_size']

        self.hashcode_size = hashcode_size

        config = MambaConfig(d_model=768, n_layers=1, dt_rank=4)
        self.IE = MambaModel(config)
        self.AE = MambaModel(config)
        config = MambaConfig(d_model=768*2, n_layers=1, dt_rank=8)

        config = MambaCrossConfig(d_model=768, n_layers=1, dt_rank=8, modal_bias=bias) 
        self.VE = MambaCrossModel(config)
        self.Bias = nn.Parameter(torch.tensor(bias))
        self.hash = HashLayer(hidden_size=self.hidden_size, hashcode_size=self.hashcode_size)

    def forward(self, I_input, A_input):
        
        I_input = self.IE(I_input)
        A_input = self.AE(A_input)

        V_output = self.VE(I_input, A_input)

        A_pool = torch.mean(A_input, dim=1)
        I_pool = torch.mean(I_input, dim=1)
        V_pool = torch.mean(V_output, dim=1)
        Vh = self.hash(V_pool + I_pool*self.Bias + A_pool*(1-self.Bias))

        return I_pool*self.Bias + A_pool*(1-self.Bias), V_pool, Vh

class MambaModel(nn.Module):

    def __init__(self, config):
        super(MambaModel, self).__init__()
        self.encoder = Mamba(config)

    def forward(self, x):

        output = self.encoder(x)

        return output


from math import sqrt
import torch
import torch.nn as nn


class HashLayer(nn.Module):

    def __init__(self, hidden_size, hashcode_size):
        super(HashLayer, self).__init__()
        self.linear = nn.Linear(hidden_size, hashcode_size)
        self.hashac = nn.Tanh()

    def forward(self, x):
        x = self.hashac(self.linear(x))
        return x


if __name__ == '__main__':

    from loss import InfoNCE
    criterion = InfoNCE(negative_mode='paired')
    device = "cuda:3"

    model = AVMamba(model_config_path='./Config', hashcode_size=64).to(device)

    anchorI = torch.randn((128,25,768)).to(device)
    anchorA = torch.randn((128,25,768)).to(device)
    posI = torch.randn((128,25,768)).to(device)
    posA = torch.randn((128,25,768)).to(device)
    negI = torch.randn((128,9,25,768)).to(device)
    negA = torch.randn((128,9,25,768)).to(device)


    batch, negs = negI.shape[0], negI.shape[1]
    anchor_A_enc_pooler_output, anchor_I_enc_pooler_output, anchor_vh = model(anchorI, anchorA)
    pos_A_enc_pooler_output, pos_I_enc_pooler_output, pos_vh = model(posI, posA)
    negI_ = negI.view(-1, 25, 768)
    negA_ = negA.view(-1, 25, 768)
    neg_A_enc_pooler_output, neg_I_enc_pooler_output, neg_vh = model(negI_, negA_)
    neg_A_enc_pooler_output = neg_A_enc_pooler_output.view(batch, negs, -1)
    neg_I_enc_pooler_output = neg_I_enc_pooler_output.view(batch, negs, -1)
    neg_vh = neg_vh.view(batch, negs, -1)

    # A 类内部
    intra_A = criterion(anchor_A_enc_pooler_output, pos_A_enc_pooler_output, neg_A_enc_pooler_output)
    # I 类内部
    intra_I = criterion(anchor_I_enc_pooler_output, pos_I_enc_pooler_output, neg_I_enc_pooler_output)
    # 类间 1
    inter_AI = criterion(anchor_A_enc_pooler_output, pos_I_enc_pooler_output, neg_I_enc_pooler_output)
    # 类间 2
    inter_IA = criterion(anchor_I_enc_pooler_output, pos_A_enc_pooler_output, neg_A_enc_pooler_output)
    # 视频
    lv = criterion(anchor_vh, pos_vh, neg_vh)

    print(intra_A,intra_I,inter_IA,inter_AI,lv)