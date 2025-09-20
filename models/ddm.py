import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import utils
from models.unet import DiffusionUNet
from models.decom import CTDN


class GradientLoss(nn.Module):
    """
    梯度损失函数，用于保持图像边缘结构
    """
    def __init__(self):
        super(GradientLoss, self).__init__()
        self.l1_loss = nn.L1Loss()

    def forward(self, pred, target):
        # 计算图像梯度
        pred_grad_x = pred[:, :, :, :-1] - pred[:, :, :, 1:]
        pred_grad_y = pred[:, :, :-1, :] - pred[:, :, 1:, :]
        target_grad_x = target[:, :, :, :-1] - target[:, :, :, 1:]
        target_grad_y = target[:, :, :-1, :] - target[:, :, 1:, :]
        
        # 计算梯度差异损失
        loss_x = self.l1_loss(pred_grad_x, target_grad_x)
        loss_y = self.l1_loss(pred_grad_y, target_grad_y)
        
        return loss_x + loss_y


class ContrastLoss(nn.Module):
    """
    对比度损失函数，用于增强图像局部对比度
    """
    def __init__(self):
        super(ContrastLoss, self).__init__()

    def forward(self, enhanced_img, illumination_map):
        # 计算图像局部方差，鼓励增强局部对比度
        # 使用光照图作为权重，重点关注暗区的对比度增强
        weight = 1.0 / (illumination_map + 1e-6)
        weight = weight / torch.mean(weight)
        
        # 计算图像局部均值和方差
        kernel = torch.ones(1, 1, 7, 7, device=enhanced_img.device) / 49.0
        if enhanced_img.shape[1] == 3:
            kernel = kernel.repeat(3, 1, 1, 1)
        
        mean = F.conv2d(enhanced_img, kernel, padding=3, groups=enhanced_img.shape[1])
        variance = F.conv2d((enhanced_img - mean) ** 2, kernel, padding=3, groups=enhanced_img.shape[1])
        
        # 加权方差损失（鼓励在暗区增强对比度）
        weighted_variance = variance * weight
        contrast_loss = -torch.mean(weighted_variance)  # 负号表示最大化方差
        
        return contrast_loss


# 从utils.ema导入EMAHelper（如果存在）或者使用本地定义
try:
    from utils.ema import EMAHelper
except ImportError:
    class EMAHelper(object):
        def __init__(self, mu=0.9999):
            self.mu = mu
            self.shadow = {}

        def register(self, module):
            if isinstance(module, nn.DataParallel):
                module = module.module
            for name, param in module.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = param.data.clone()

        def update(self, module):
            if isinstance(module, nn.DataParallel):
                module = module.module
            for name, param in module.named_parameters():
                if param.requires_grad:
                    self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

        def ema(self, module):
            if isinstance(module, nn.DataParallel):
                module = module.module
            for name, param in module.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.shadow[name].data)

        def ema_copy(self, module):
            if isinstance(module, nn.DataParallel):
                inner_module = module.module
                module_copy = type(inner_module)(inner_module.config).to(inner_module.config.device)
                module_copy.load_state_dict(inner_module.state_dict())
                module_copy = nn.DataParallel(module_copy)
            else:
                module_copy = type(module)(module.config).to(module.config.device)
                module_copy.load_state_dict(module.state_dict())
            self.ema(module_copy)
            return module_copy

        def state_dict(self):
            return self.shadow

        def load_state_dict(self, state_dict):
            self.shadow = state_dict


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a


def format_time(seconds):
    """格式化时间显示"""
    if seconds < 0:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def print_progress_bar(epoch, step, total_steps, losses, data_time, epoch_eta, total_eta):
    """打印带进度条的训练信息"""
    # 计算进度
    progress = step / total_steps
    bar_length = 30
    filled_length = int(bar_length * progress)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    
    # 格式化损失
    loss_str = ' '.join([f"{name}:{value:.5f}" for name, value in losses.items()])
    
    # 格式化ETA
    epoch_eta_str = format_time(epoch_eta)
    total_eta_str = format_time(total_eta)
    
    # 打印信息
    print(f"\rEpoch {epoch} [{bar}] {step}/{total_steps} "
          f"{loss_str} "
          f"time:{data_time:.3f}s "
          f"epoch_eta:{epoch_eta_str} "
          f"total_eta:{total_eta_str}", end='', flush=True)


class Net(nn.Module):
    def __init__(self, args, config, load_pretrain=True):
        super(Net, self).__init__()
        self.args = args
        self.config = config
        self.device = config.device

        # 初始化扩散模型参数
        self.betas = utils.make_beta_schedule(schedule=self.config.diffusion.beta_schedule,
                                              n_timestep=self.config.diffusion.num_diffusion_timesteps,
                                              start=self.config.diffusion.beta_start,
                                              end=self.config.diffusion.beta_end)
        self.num_timesteps = self.betas.shape[0]
        self.init_model(load_pretrain)

    def init_model(self, load_pretrain):
        # 初始化分解网络
        self.decom = CTDN(channels=self.config.model.ch)

        # 初始化扩散UNet
        self.Unet = DiffusionUNet(self.config)

        # 加载预训练模型
        if load_pretrain and not self.args.no_pretrain:
            self.load_pretrain()

    def load_pretrain(self):
        # 加载分解网络预训练权重
        try:
            self.decom = utils.load_stage1(self.decom, self.config.data.ckpt_dir.replace("stage2", "stage1"))
        except Exception as e:
            print("=> failed to load stage1 checkpoint: ", e)

    def sample_training(self, x_cond, b, eta=0.):
        # 采样过程
        skip = self.config.diffusion.num_diffusion_timesteps // self.config.diffusion.num_sampling_timesteps
        seq = range(0, self.config.diffusion.num_diffusion_timesteps, skip)
        n, c, h, w = x_cond.shape
        seq_next = [-1] + list(seq[:-1])
        x = torch.randn(n, c, h, w, device=self.device)
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xs[-1].to(x.device)

            et = self.Unet(torch.cat([x_cond, xt], dim=1), t)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next.to(x.device))

        return xs[-1]

    def forward(self, inputs):
        data_dict = {}

        b = self.betas.to(inputs.device)

        if self.training:
            # 分解阶段
            output = self.decom(inputs, pred_fea=None)
            low_R, low_L, low_fea, high_L = output["low_R"], output["low_L"], \
                output["low_fea"], output["high_L"]
            low_condition_norm = utils.data_transform(low_fea)

            # 扩散训练准备
            t = torch.randint(low=0, high=self.num_timesteps, size=(low_condition_norm.shape[0] // 2 + 1,)).to(
                self.device)
            t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:low_condition_norm.shape[0]].to(inputs.device)
            a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)

            e = torch.randn_like(low_condition_norm)

            high_input_norm = utils.data_transform(low_R * high_L)

            x = high_input_norm * a.sqrt() + e * (1.0 - a).sqrt()
            noise_output = self.Unet(torch.cat([low_condition_norm, x], dim=1), t.float())

            # 采样预测特征
            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            reference_fea = low_R * torch.pow(low_L, 0.2)

            data_dict["noise_output"] = noise_output
            data_dict["e"] = e

            data_dict["pred_fea"] = pred_fea
            data_dict["reference_fea"] = reference_fea

            # 添加边缘特征用于边缘保持损失
            data_dict["low_R"] = low_R
            data_dict["low_L"] = low_L

        else:
            # 推理阶段
            output = self.decom(inputs, pred_fea=None)
            low_fea = output["low_fea"]
            low_condition_norm = utils.data_transform(low_fea)

            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            pred_x = self.decom(inputs, pred_fea=pred_fea)["pred_img"]
            data_dict["pred_x"] = pred_x

        return data_dict


class DenoisingDiffusion(object):
    def __init__(self, args, config):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device

        self.model = Net(args, config)
        self.model.to(self.device)
        self.model = torch.nn.DataParallel(self.model, device_ids=range(torch.cuda.device_count()))

        self.ema_helper = EMAHelper()
        self.ema_helper.register(self.model)

        # 基础损失函数
        self.l2_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        
        # 新增损失函数
        self.gradient_loss = GradientLoss()
        self.contrast_loss = ContrastLoss()
        
        self.optimizer = utils.optimize.get_optimizer(self.config, self.model.parameters())
        self.start_epoch, self.step = 0, 0

    def load_ddm_ckpt(self, load_path, ema=False):
        try:
            checkpoint = utils.logging.load_checkpoint(load_path, None)
            self.model.load_state_dict(checkpoint['state_dict'], strict=True)
            if ema:
                self.ema_helper.ema(self.model)
            print("=> loaded checkpoint {} step {}".format(load_path, self.step))
        except Exception as e:
            print("=> failed to load checkpoint {}: {}".format(load_path, e))

    def train(self, DATASET, load_pretrain=True):
        cudnn.benchmark = True
        train_loader, val_loader = DATASET.get_loaders()

        # 只有在指定加载预训练权重时才加载检查点
        if load_pretrain and os.path.isfile(self.args.resume):
            self.load_ddm_ckpt(self.args.resume)

        # 重新初始化模型，根据load_pretrain参数决定是否加载预训练权重
        if not load_pretrain:
            print("=> initializing model from scratch")
            self.model = Net(self.args, self.config, load_pretrain=False)
            self.model.to(self.device)
            self.model = torch.nn.DataParallel(self.model, device_ids=range(torch.cuda.device_count()))
            self.ema_helper = EMAHelper()
            self.ema_helper.register(self.model)
            self.optimizer = utils.optimize.get_optimizer(self.config, self.model.parameters())

        for name, param in self.model.named_parameters():
            if "decom" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

        # 用于ETA计算的变量
        start_time = time.time()
        total_batches = len(train_loader)
        total_epochs = self.config.training.n_epochs
        
        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            print(f'epoch: {epoch}')
            data_start = time.time()
            data_time = 0
            epoch_start_time = time.time()
            
            for i, (x, y) in enumerate(train_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                self.model.train()
                self.step += 1

                x = x.to(self.device)

                output = self.model(x)

                # 计算改进的损失函数
                noise_loss, scc_loss, edge_loss, contrast_loss = self.improved_loss_function(output)
                # 动态调整损失权重
                loss_weights = self.compute_loss_weights(epoch, self.config.training.n_epochs)
                loss = (loss_weights['noise'] * noise_loss + 
                        loss_weights['scc'] * scc_loss + 
                        loss_weights['edge'] * edge_loss + 
                        loss_weights['contrast'] * contrast_loss)

                data_time += time.time() - data_start

                if self.step % 10 == 0:
                    # 计算当前epoch的ETA
                    elapsed_time = time.time() - epoch_start_time
                    batches_processed = i + 1
                    batches_remaining = total_batches - batches_processed
                    epoch_eta = (elapsed_time / batches_processed) * batches_remaining if batches_processed > 0 else 0
                    
                    # 计算总训练ETA
                    total_elapsed_time = time.time() - start_time
                    epochs_processed = epoch - self.start_epoch + 1
                    epochs_remaining = total_epochs - epoch - 1
                    avg_time_per_epoch = total_elapsed_time / epochs_processed
                    total_eta = avg_time_per_epoch * epochs_remaining
                    
                    # 构建损失字典
                    losses = {
                        'noise': noise_loss.item(),
                        'scc': scc_loss.item(),
                        'edge': edge_loss.item(),
                        'contrast': contrast_loss.item()
                    }
                    
                    # 打印带进度条的信息
                    print_progress_bar(epoch, i+1, total_batches, losses, data_time / (i + 1), epoch_eta, total_eta)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)
                data_start = time.time()

                if self.step % self.config.training.validation_freq == 0 and self.step != 0:
                    self.model.eval()
                    self.sample_validation_patches(val_loader, self.step)

                    utils.logging.save_checkpoint({'step': self.step,
                                                   'epoch': epoch + 1,
                                                   'state_dict': self.model.state_dict(),
                                                   'optimizer': self.optimizer.state_dict(),
                                                   'ema_helper': self.ema_helper.state_dict(),
                                                   'params': self.args,
                                                   'config': self.config},
                                                  filename=os.path.join(self.config.data.ckpt_dir, 'model_latest'))
            
            # 每个epoch结束后换行
            if total_batches > 0:
                print()  # 换行

    def improved_loss_function(self, output):
        """
        改进的损失函数，包含多个损失项以提升夜间车道线增强效果
        """
        pred_fea, reference_fea = output["pred_fea"], output["reference_fea"]
        noise_output, e = output["noise_output"], output["e"]
        low_R, low_L = output["low_R"], output["low_L"]
        
        # 原始损失项
        noise_loss = self.l2_loss(noise_output, e)
        scc_loss = 0.001 * self.l1_loss(pred_fea, reference_fea)
        
        # 新增边缘保持损失
        edge_loss = self.gradient_loss(pred_fea, reference_fea)
        
        # 新增对比度增强损失
        contrast_loss = self.contrast_loss(pred_fea, low_L)
        
        return noise_loss, scc_loss, edge_loss, contrast_loss

    def compute_loss_weights(self, epoch, total_epochs):
        """
        动态计算损失权重
        """
        # 随着训练进行，逐渐增加SCC和边缘损失的权重
        progress = epoch / total_epochs
        
        weights = {
            'noise': 1.0,  # 噪声损失权重保持不变
            'scc': 0.001 * (1 + progress),  # SCC损失权重逐渐增加
            'edge': 0.1 * progress,  # 边缘损失权重逐渐增加
            'contrast': 0.05 * progress  # 对比度损失权重逐渐增加
        }
        
        return weights

    def sample_validation_patches(self, val_loader, step):
        image_folder = os.path.join(self.args.image_folder,
                                    self.config.data.type + str(self.config.data.patch_size))
        self.model.eval()

        with torch.no_grad():
            print('Performing validation at step: {}'.format(step))
            for i, (x, y) in enumerate(val_loader):
                b, _, img_h, img_w = x.shape

                img_h_64 = int(64 * np.ceil(img_h / 64.0))
                img_w_64 = int(64 * np.ceil(img_w / 64.0))
                x = F.pad(x, (0, img_w_64 - img_w, 0, img_h_64 - img_h), 'reflect')
                pred_x = self.model(x.to(self.device))["pred_x"][:, :, :img_h, :img_w]
                utils.logging.save_image(pred_x, os.path.join(image_folder, str(step), '{}'.format(y[0])))