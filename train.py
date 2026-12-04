import os
from model_s import AVMamba
import torch.optim as optim
import eval as Eval
import time
from loss import InfoNCE
import torch


def train_model(
        train_loader=None
        , q_image_loader=None
        , r_image_loader=None
        , bert_config='../MMVHDemo/BertConfig'
        , hashembeding_dim=64
        , device='cuda:6'
        , max_iter=100
        , lr=1e-4
        , fileindex='0'
        , result_log_dir = None
        , result_weight_dir = None
        , weight_path = None
        , loss_ratio = 50
        , bias = 0.8
):
    with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
        f.write('hashembeding_dim = {}\n'.format(hashembeding_dim))
        f.write('lr = {}\n'.format(lr))
        f.close()

    # Device
    use_device = torch.device(device)

    model = AVMamba(model_config_path=bert_config, hashcode_size=hashembeding_dim, bias=bias).to(device)
    for name, param in model.named_parameters():
        print(name)
    total_params = sum(p.numel() for p in model.parameters())
    print("模型参数总数: ", total_params)
    if weight_path:
        state_dict = torch.load(weight_path,map_location=device)
        model.load_state_dict(state_dict['berthash'],strict=True)
        print("加载成功！")
    
    # Create criterion

    criterion = InfoNCE(negative_mode='paired')

    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-4)

    best_acc = 0.
    
    since_time = time.time()
    for epoch in range(0, max_iter):
        # Logger
        print('Epoch {}/{}'.format(epoch + 1, max_iter))
        print('-' * 20)
        with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
            f.write('Epoch {}/{}\n'.format(epoch + 1, max_iter))
            f.write('-' * 20)
            f.write('\n')
            f.close()

        # Trianing
        model.train()

        t_loss = 0.

        time_start = time.time()

        print("loss = Iv + Av")

        for index, data in enumerate(train_loader):
            if index % 50 == 0:
                print(f'{epoch} {index}')

            anchorI, anchorA, posI, posA, negI, negA = data

            anchorI = anchorI.to(use_device)
            anchorA = anchorA.to(use_device)

            optimizer.zero_grad()

            batch, negs, L = negI.shape[0], negI.shape[1], negI.shape[2]

            anchor_enc_pooler_output, anchor_v_enc_pooler_output, anchor_vh = model(anchorI, anchorA)

            posI = posI.to(use_device)
            posA = posA.to(use_device)
            pos_enc_pooler_output, pos_v_enc_pooler_output, pos_vh = model(posI, posA)

            negI = negI.to(use_device)
            negA = negA.to(use_device)
            negI_ = negI.view(-1,L,768)
            negA_ = negA.view(-1,L,768)
            neg_enc_pooler_output, neg_v_enc_pooler_output, neg_vh = model(negI_, negA_)
            neg_enc_pooler_output = neg_enc_pooler_output.view(batch,negs,-1)
            neg_v_enc_pooler_output = neg_v_enc_pooler_output.view(batch,negs,-1)
            neg_vh = neg_vh.view(batch,negs,-1)

            
            intra_IA = criterion(anchor_enc_pooler_output, pos_enc_pooler_output, neg_enc_pooler_output)

            inter_IAV = criterion(anchor_enc_pooler_output + anchor_v_enc_pooler_output, pos_enc_pooler_output + pos_v_enc_pooler_output, neg_enc_pooler_output + neg_v_enc_pooler_output)

            inter_VIA = criterion(anchor_enc_pooler_output + pos_v_enc_pooler_output, pos_enc_pooler_output + anchor_v_enc_pooler_output, neg_enc_pooler_output + neg_v_enc_pooler_output)

            intra_IAV = criterion(anchor_enc_pooler_output, pos_v_enc_pooler_output, neg_v_enc_pooler_output)

            intra_VIA = criterion(anchor_v_enc_pooler_output, pos_enc_pooler_output, neg_enc_pooler_output)
            
            lv = criterion(anchor_vh, pos_vh, neg_vh)

            loss = lv + inter_IAV + loss_ratio*(intra_IA + intra_IAV + intra_VIA + inter_VIA) 

            loss.backward()
            optimizer.step()
            t_loss += loss.item()

        epoch_loss = t_loss / (len(train_loader.dataset) / 128)

        print('Train Loss: {:.6f}'.format(epoch_loss))
        time_end = time.time() - time_start
        print('Epoch training in {:.0f}m {:.0f}s'.format(time_end // 60, time_end % 60))

        with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
            f.write('Train Loss: {:.6f}\n'.format(epoch_loss))
            f.close()

        # Val or Test:
        model.eval()

        time_start = time.time()

        with torch.no_grad():

            q_image_code, q_image_targets = generate_code(model, q_image_loader, hashembeding_dim, use_device)
            r_image_code, r_image_targets = generate_code(model, r_image_loader, hashembeding_dim, use_device)

        mAP = Eval.mean_average_precision(
            q_image_code.to(device),
            r_image_code.to(device),
            q_image_targets.to(device),
            r_image_targets.to(device),
            use_device
        )

        time_end = time.time() - time_start
        print('Epoch evaling in {:.0f}m {:.0f}s'.format(time_end // 60, time_end % 60))

        result = 'mAP: {:.4f}'.format(mAP)
        print(result)

        with open(os.path.join(result_log_dir, fileindex + '.txt'), mode='a+', encoding='utf-8') as f:
            f.write(result + '\n')
            f.close()

        if mAP > best_acc:
            best_acc = mAP
            model_state_dict = model.state_dict()
            dir = os.path.join(result_weight_dir, fileindex + '_' + str(hashembeding_dim) + '.pth')
            state = {
                'berthash': model_state_dict,
                'optimizer': optimizer.state_dict(),
                'epoch': epoch + 1
            }
            torch.save(state, dir)
            print(str(epoch + 1) + 'saved')

    time_elapsed = time.time() - since_time
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best average ACC: {:4f}'.format(best_acc))


def generate_code(model, dataloader, code_length, device):
    """
    Generate hash code
    Args
        dataloader(torch.utils.data.dataloader.DataLoader): Data loader.
        code_length(int): Hash code length.
        device(torch.device): Using gpu or cpu.
    Returns
        code(torch.Tensor): Hash code.
    """
    model.eval()
    with torch.no_grad():
        N = len(dataloader.dataset)
        numclass = dataloader.dataset.num_classes
        code = torch.zeros([N, code_length])
        target = torch.zeros([N, numclass])
        for image_features, audio_features,  tar, index in dataloader:
            image_features = image_features.to(device)
            audio_features = audio_features.to(device)

            _,_,hash_code = model(image_features, audio_features)
            code[index, :] = hash_code.sign().cpu()
            target[index, :] = tar.clone().cpu()
    torch.cuda.empty_cache()
    return code, target