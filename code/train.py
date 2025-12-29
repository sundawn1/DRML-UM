# 现阶段最好的结果的网络
import os
import sys

from matplotlib import pyplot as plt
from torch import nn
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from tensorboardX import SummaryWriter
import shutil
import argparse
import logging
import time
import random
import numpy as np
import torch
import torch.optim as optim
from torchvision import transforms
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from networks.vnet import VNet
from networks.ResNet34 import Resnet34
from utils import ramps, losses
from dataloaders.la_heart import LAHeart, RandomCrop, ToTensor, TwoStreamBatchSampler


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='', help='Name of Experiment')               # todo change dataset path
parser.add_argument('--exp', type=str,  default="", help='model_name')                               # todo model name
parser.add_argument('--max_iterations', type=int,  default=6000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
parser.add_argument('--labeled_bs', type=int, default=2, help='labeled_batch_size per gpu')
parser.add_argument('--base_lr', type=float,  default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
### costs
parser.add_argument('--ema_decay', type=float,  default=0.999, help='ema_decay')
parser.add_argument('--consistency_type', type=str,  default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,  default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,  default=40.0, help='consistency_rampup')
args = parser.parse_args()
train_data_path = args.root_path
snapshot_path = "../model/" + args.exp + "/"
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
batch_size = args.batch_size * len(args.gpu.split(','))
max_iterations = args.max_iterations
base_lr = args.base_lr
labeled_bs = args.labeled_bs
if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
num_classes = 2
patch_size = (112, 112, 80)
T = 0.1
Good_student = 0 # 0: vnet 1:resnet
consistency_criterion11 = nn.CrossEntropyLoss(reduction='none')
def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

def worker_init_fn(worker_id):
    random.seed(args.seed+worker_id)

def gateher_two_patch(vec):
    b, c, num = vec.shape
    cat_result = []
    for i in range(c-1):
        temp_line = vec[:,i,:].unsqueeze(1)  # b 1 c
        star_index = i+1
        rep_num = c-star_index
        repeat_line = temp_line.repeat(1, rep_num,1)
        two_patch = vec[:,star_index:,:]
        temp_cat = torch.cat((repeat_line,two_patch),dim=2)
        cat_result.append(temp_cat)

    result = torch.cat(cat_result,dim=1)
    return  result
def one_hot_encoding(labels, num_classes):
    # 获取标签的形状
    batch_size, width, height, depth = labels.shape

    # 创建一个全零张量，形状为[b, c, w, h, d]
    one_hot = torch.zeros((batch_size, num_classes, width, height, depth),device='cuda')

    # 将对应类别的位置设置为1
    one_hot.scatter_(1, labels.unsqueeze(1), 1)

    return one_hot
if __name__ == "__main__":
    ## make logger file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code', shutil.ignore_patterns(['.git','__pycache__']))

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    ce_loss = CrossEntropyLoss()
    def create_model(name ='vnet'):
        # Network definition
        if name == 'vnet':
            net = VNet(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True,training=True)
            model = net.cuda()
        if name == 'resnet34':
            net = Resnet34(n_channels=1, n_classes=num_classes, normalization='batchnorm', has_dropout=True,training=True)
            model = net.cuda()
        return model

    model_evi = create_model(name='resnet34')
    model_seg = create_model(name='vnet')

    db_train = LAHeart(base_dir=train_data_path,
                               split='train',
                               train_flod='train1.list',                   # todo change training flod
                               common_transform=transforms.Compose([
                                   RandomCrop(patch_size),
                               ]),
                               sp_transform=transforms.Compose([
                                   ToTensor(),
                               ]))

    labeled_idxs = list(range(16))           # todo set labeled num
    unlabeled_idxs = list(range(16, 80))     # todo set labeled num all_sample_num

    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, batch_size, batch_size - labeled_bs)
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    model_seg_optimizer = optim.SGD(model_seg.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    model_evi_optimizer = optim.SGD(model_evi.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    if args.consistency_type == 'mse':
        consistency_criterion = losses.softmax_mse_loss
    elif args.consistency_type == 'kl':
        consistency_criterion = losses.softmax_kl_loss
    else:
        assert False, args.consistency_type

    writer = SummaryWriter(snapshot_path+'/log')
    logging.info("{} itertations per epoch".format(len(trainloader)))
    iter_num = 0
    max_epoch = max_iterations//len(trainloader)+1
    lr_ = base_lr
    model_evi.train()
    model_seg.train()

    for epoch_num in tqdm(range(max_epoch), ncols=70):
        time1 = time.time()
        for i_batch, sampled_batch in enumerate(trainloader):
            time2 = time.time()
            print('epoch:{},i_batch:{}'.format(epoch_num,i_batch))
            volume_batch1, volume_label1 = sampled_batch[0]['image'], sampled_batch[0]['label']
            input,label = volume_batch1.cuda(), volume_label1.cuda()

            model_evi_outputs = model_evi(input)
            model_seg_outputs = model_seg(input)

            ## calculate the supervised loss
            onehot = one_hot_encoding(label, 2)
            evidence1 = torch.exp(torch.tanh(model_evi_outputs) / 0.25)
            alpha1 = evidence1 + 1
            S = torch.sum(alpha1, dim=1, keepdim=True)
            belief1 = evidence1 / S
            preds1 = F.softmax(belief1, dim=1)
            uncertainty = num_classes / S

            seg_loss_seg = F.cross_entropy(model_seg_outputs[:labeled_bs], label[:labeled_bs])
            seg_outputs_soft = F.softmax(model_seg_outputs, dim=1)
            seg_loss_seg_dice = losses.dice_loss(model_seg_outputs[:labeled_bs, 1, :, :, :], label[:labeled_bs] == 1)

            classic_dice = losses.dice_loss(preds1[:labeled_bs, 1, :, :, :], label[:labeled_bs]== 1)
            evidence_ce = losses.edl_digamma_loss(
                evidence1[:labeled_bs].float(), onehot[:labeled_bs].float(), epoch_num,
                num_classes, (max_epoch // 2)
            )

            seg_outputs_soft2 = F.softmax(model_seg_outputs, dim=1)

            # mse
            evi_predict = torch.max(preds1[:labeled_bs, :, :, :, :], 1, )[1]
            seg_predict = torch.max(r_outputs_soft2[:labeled_bs, :, :, :, :], 1, )[1]
            diff_mask = ((evi_predict == 1) ^ (seg_predict == 1)).to(torch.int32)
            evi_mse_dist = consistency_criterion(preds1[:labeled_bs, 1, :, :, :], label[:labeled_bs])
            seg_mse_dist = consistency_criterion(seg_outputs_soft2[:labeled_bs, 1, :, :, :], label[:labeled_bs])
            evi_mse = torch.sum(diff_mask * evi_mse_dist) / (torch.sum(diff_mask) + 1e-16)
            seg_mse = torch.sum(diff_mask * seg_mse_dist) / (torch.sum(diff_mask) + 1e-16)

            evi_supervised_loss = 0.5*(classic_dice + evidence_ce) + 0.5 * evi_mse
            seg_supervised_loss = 0.5*(seg_loss_seg + seg_loss_seg_dice) + 0.5 * seg_mse
            evi_pseudo_outputs = torch.argmax(preds1[labeled_bs:].detach(), dim=1, keepdim=False)
            seg_pseudo_outputs = torch.argmax(seg_outputs_soft2[labeled_bs:].detach(), dim=1, keepdim=False)

            uncertainty_o1 = -1.0 * torch.sum(seg_outputs_soft[labeled_bs:, :, :, :, :] * torch.log(seg_outputs_soft[labeled_bs:, :, :, :, :] + 1e-6), dim=1)
            uncertainty_o2 = -1.0 * torch.sum(preds1[labeled_bs:, :, :, :, :] * torch.log(preds1[labeled_bs:, :, :, :, :] + 1e-6), dim=1)
            mask = (uncertainty_o1 > uncertainty_o2).float()
            loss_t = consistency_criterion11(preds1[labeled_bs:, :, :, :, :], seg_pseudo_outputs.detach())
            evi_loss_consist = (loss_t * mask.detach()).sum() / (mask.sum() + 1e-6)

            threshold = 0.2
            mask1 = (uncertainty[args.labeled_bs:] < threshold).float()
            seg_loss_consist = ce_loss((mask1 * seg_outputs[labeled_bs:]), (mask1.squeeze(1) * evi_pseudo_outputs).long())

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            evi_loss = evi_supervised_loss + consistency_weight * evi_loss_consist
            seg_loss = seg_supervised_loss + consistency_weight * seg_loss_consist

            model_seg_optimizer.zero_grad()
            model_evi_optimizer.zero_grad()
            evi_loss.backward()
            seg_loss.backward()
            model_seg_optimizer.step()
            model_evi_optimizer.step()


            writer.add_scalar('lr', lr_, iter_num)
            writer.add_scalar('loss/seg_loss', seg_loss, iter_num)
            writer.add_scalar('loss/evi_loss', evi_loss, iter_num)
            writer.add_scalar('loss/classic_dice', classic_dice, iter_num)
            writer.add_scalar('loss/evidence_ce', evidence_ce, iter_num)
            writer.add_scalar('loss/seg_mse', seg_mse, iter_num)
            writer.add_scalar('loss/seg_loss_seg', seg_loss_seg, iter_num)
            writer.add_scalar('loss/seg_loss_seg_dice', seg_loss_seg_dice, iter_num)
            writer.add_scalar('loss/seg_consist', seg_loss_consist, iter_num)
            writer.add_scalar('loss/evi_consist', evi_loss_consist, iter_num)
            writer.add_scalar('loss/evi_mse', evi_mse, iter_num)


            logging.info(
                'iteration ： %d seg_loss : %f evi_loss : %f classic_dice : %f evidence_ce : %f '
                'seg_mse : %f seg_loss_seg : %f seg_loss_seg_dice : %f seg_consist : %f evi_consist : %f evi_mse : %f '  %
                (iter_num,
                  seg_loss.item(), evi_loss.item(), classic_dice.item(),
                 evidence_ce.item(), seg_mse.item(), seg_loss_seg.item(), seg_loss_seg_dice.item(),
                 seg_loss_consist.item(), evi_loss_consist.item(), evi_mse.item()))

            ## change lr
            if iter_num % 2500 == 0 and iter_num!= 0:
                lr_ = lr_ * 0.1
                for param_group in vnet_optimizer.param_groups:
                    param_group['lr'] = lr_
                for param_group in resnet_optimizer.param_groups:
                    param_group['lr'] = lr_

            if iter_num >= max_iterations:
                break
            time1 = time.time()

            iter_num = iter_num + 1
            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            break

    save_mode_path_vnet = os.path.join(snapshot_path, 'vnet_iter_' + str(max_iterations) + '.pth')
    torch.save(model_vnet.state_dict(), save_mode_path_vnet)
    logging.info("save model to {}".format(save_mode_path_vnet))

    save_mode_path_resnet = os.path.join(snapshot_path, 'resnet_iter_' + str(max_iterations) + '.pth')
    torch.save(model_resnet.state_dict(), save_mode_path_resnet)
    logging.info("save model to {}".format(save_mode_path_resnet))

    writer.close()
