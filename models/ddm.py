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


def get_beta_schedule(beta_schedule, *, num_diffusion_timesteps, beta_start, beta_end):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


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
        betas = get_beta_schedule(beta_schedule=self.config.diffusion.beta_schedule,
                                 num_diffusion_timesteps=self.config.diffusion.num_diffusion_timesteps,
                                 beta_start=self.config.diffusion.beta_start,
                                 beta_end=self.config.diffusion.beta_end)
        self.betas = torch.from_numpy(betas).float()
        self.num_timesteps = self.betas.shape[0]
        self.init_model(load_pretrain)

    def init_model(self, load_pretrain):
        # 初始化分解网络
        self.decom = CTDN(channels=self.config.model.ch)

        # 初始化扩散UNet
        self.Unet = DiffusionUNet(self.config)

        # 初始化损失函数
        self.l2_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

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
            
            # 添加调试信息，检查分解网络输出
            # print(f"Decomposition output keys: {list(output.keys())}")
            # for key, value in output.items():
            #     if isinstance(value, torch.Tensor):
            #         print(f"  {key}: shape={value.shape}, range=[{value.min().item():.4f}, {value.max().item():.4f}]")
            
            low_R, low_L, low_fea, high_R, high_L, high_fea = output["low_R"], output["low_L"], \
                output["low_fea"], output["high_R"], output["high_L"], output["high_fea"]
            
            # 调试：打印反射图的范围
            # print(f"Low R range: [{low_R.min().item():.6f}, {low_R.max().item():.6f}]")
            # print(f"High R range: [{high_R.min().item():.6f}, {high_R.max().item():.6f}]")
            
            # 阶段1: 训练 Encoder + CTDN + Decoder（有监督）
            # 内容损失（Content Loss）：保证 Encoder 和 Decoder 能重构输入图像
            # L_con = ||I - D(E(I))||^2
            low_recon = self.decom(inputs[:, :3, ...], pred_fea=low_fea)
            high_recon = self.decom(inputs[:, 3:, ...], pred_fea=high_fea)
            
            # 分解损失（Decomposition Loss）
            # L_dec = L_rec + λ2 * L_ref + λ3 * L_ill
            
            # 重构损失（Reconstruction Loss）：保证 R 和 L 能重构原始潜在特征 F
            # L_rec = ||F - R * L||_1
            low_rec_loss = self.l1_loss(low_fea, low_R * low_L)
            high_rec_loss = self.l1_loss(high_fea, high_R * high_L)
            rec_loss = low_rec_loss + high_rec_loss
            
            # 反射一致性损失（Reflectance Consistency Loss）：保证不同低光图像的反射图应一致
            # L_ref = ||R1 - R2||_1
            ref_loss = self.l1_loss(low_R, high_R)
            
            # 调试：打印Ref损失和反射图统计信息
            if torch.isnan(ref_loss).any() or ref_loss.item() == 0:
                print(f"DEBUG Ref loss: {ref_loss.item():.10f}")
                print(f"  Low R  - Min: {low_R.min().item():.6f}, Max: {low_R.max().item():.6f}, Mean: {low_R.mean().item():.6f}")
                print(f"  High R - Min: {high_R.min().item():.6f}, Max: {high_R.max().item():.6f}, Mean: {high_R.mean().item():.6f}")
                print(f"  Diff   - Min: {(low_R - high_R).min().item():.6f}, Max: {(low_R - high_R).max().item():.6f}, Mean: {(low_R - high_R).mean().item():.6f}")
            
            # 照度平滑损失（Illumination Smoothing Loss）：照度图在反射图边缘处平滑
            # L_ill = ||∇L * exp(-λg * R)||^2
            lambda_g = 10  # 控制边缘感知平滑强度
            low_ill_loss = self.illumination_smoothness_loss(low_L, low_R, lambda_g)
            high_ill_loss = self.illumination_smoothness_loss(high_L, high_R, lambda_g)
            ill_loss = low_ill_loss + high_ill_loss
            
            # 阶段2: 训练扩散模型（无监督）
            low_condition_norm = utils.data_transform(low_fea)
            
            # 扩散损失（Diffusion Loss）：标准扩散模型损失
            # L_diff = ||ϵ - ϵ_θ(x_t, ẋ, t)||^2
            t = torch.randint(low=0, high=self.num_timesteps, size=(low_condition_norm.shape[0] // 2 + 1,)).to(
                self.device)
            t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:low_condition_norm.shape[0]].to(inputs.device)
            a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)

            e = torch.randn_like(low_condition_norm)

            # 目标：x₀ = R_low ⊙ L_high
            high_input_norm = utils.data_transform(low_R * high_L)

            x = high_input_norm * a.sqrt() + e * (1.0 - a).sqrt()
            noise_output = self.Unet(torch.cat([low_condition_norm, x], dim=1), t.float())

            # 自约束一致性损失（Self-Constrained Consistency Loss）
            # L_scc = ||F~_low - F^_low||_1
            # F~_low = R_low ⊙ L_low^γ 是伪标签（Gamma 校正后的低光特征）
            gamma = 0.2
            pseudo_label = low_R * torch.pow(low_L, gamma)
            
            # 采样预测特征
            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            
            data_dict["noise_output"] = noise_output
            data_dict["e"] = e
            data_dict["pred_fea"] = pred_fea
            data_dict["pseudo_label"] = pseudo_label
            
            # 添加边缘特征用于边缘保持损失
            data_dict["low_R"] = low_R
            data_dict["low_L"] = low_L
            
            # 添加阶段1的损失项
            data_dict["low_recon"] = low_recon["pred_img"]  # 注意这里取pred_img
            data_dict["high_recon"] = high_recon["pred_img"]  # 注意这里取pred_img
            data_dict["rec_loss"] = rec_loss
            data_dict["ref_loss"] = ref_loss
            data_dict["ill_loss"] = ill_loss

        else:
            # 推理阶段
            output = self.decom(inputs, pred_fea=None)
            
            # 添加调试信息，检查推理阶段分解网络输出
            # print(f"Inference decomposition output keys: {list(output.keys())}")
            # for key, value in output.items():
            #     if isinstance(value, torch.Tensor):
            #         print(f"  {key}: shape={value.shape}, range=[{value.min().item():.4f}, {value.max().item():.4f}]")
            
            low_R, low_L, low_fea = output["low_R"], output["low_L"], output["low_fea"]
            # 用分解出的特征进行重建
            low_recon = self.decom(inputs[:, :3, ...], pred_fea=low_fea)
            
            low_condition_norm = utils.data_transform(low_fea)

            pred_fea = self.sample_training(low_condition_norm, b)
            pred_fea = utils.inverse_data_transform(pred_fea)
            # 修复：添加最终的输出计算
            pred_x = low_R * torch.pow(low_L, 0.2) + pred_fea
            data_dict["pred_x"] = pred_x
            # 确保在验证阶段也能获取到反射图和照明图
            data_dict["low_R"] = low_R
            data_dict["low_L"] = low_L
            # 添加重建图像
            data_dict["low_recon"] = low_recon["pred_img"]

        return data_dict

    def illumination_smoothness_loss(self, L, R, lambda_g):
        """
        照度平滑损失（Illumination Smoothing Loss）
        L_ill = ||∇L * exp(-λg * ∇R)||^2
        """
        # 计算照度图的梯度
        gradient_L_x = L[:, :, :, :-1] - L[:, :, :, 1:]
        gradient_L_y = L[:, :, :-1, :] - L[:, :, 1:, :]
        
        # 计算反射图的梯度
        gradient_R_x = R[:, :, :, :-1] - R[:, :, :, 1:]
        gradient_R_y = R[:, :, :-1, :] - R[:, :, 1:, :]
        
        # 计算权重
        weight_x = torch.exp(-lambda_g * torch.abs(gradient_R_x))
        weight_y = torch.exp(-lambda_g * torch.abs(gradient_R_y))
        
        # 加权平滑损失
        weighted_gradient_L_x = gradient_L_x * weight_x
        weighted_gradient_L_y = gradient_L_y * weight_y  # 修复拼写错误
        
        # 使用L2损失计算
        loss_x = torch.mean(torch.square(weighted_gradient_L_x))
        loss_y = torch.mean(torch.square(weighted_gradient_L_y))
        
        return loss_x + loss_y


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

    def _print_trainable_params(self):
        """
        打印模型中可训练参数的情况
        """
        total_params = 0
        trainable_params = 0
        decom_params = 0
        unet_params = 0
        
        for name, param in self.model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                if "decom" in name:
                    decom_params += param.numel()
                elif "Unet" in name:
                    unet_params += param.numel()
        
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Decom network trainable parameters: {decom_params:,}")
        print(f"  UNet trainable parameters: {unet_params:,}")
        print(f"  Frozen parameters: {total_params - trainable_params:,}")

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
            
            # 添加学习率调度器
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=self.config.training.n_epochs, 
                eta_min=1e-6
            )

        # 定义训练阶段的分界点
        freeze_decom_epoch = getattr(self.config.training, 'freeze_decom_epoch', 30)
        unfreeze_decom_epoch = getattr(self.config.training, 'unfreeze_decom_epoch', 70)
        
        print(f"Starting training at epoch {self.start_epoch} with step {self.step}")
        print(f"Training phases: Stage1(0-{freeze_decom_epoch-1}), Stage2({freeze_decom_epoch}-{unfreeze_decom_epoch-1}), Stage3({unfreeze_decom_epoch}-end)")
        self._print_trainable_params()

        # 用于ETA计算的变量
        start_time = time.time()
        total_batches = len(train_loader)
        total_epochs = self.config.training.n_epochs
        
        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            data_start = time.time()
            data_time = 0
            epoch_start_time = time.time()
            
            # 根据训练阶段调整训练策略
            freeze_decom_epoch = getattr(self.config.training, 'freeze_decom_epoch', 20)
            unfreeze_decom_epoch = getattr(self.config.training, 'unfreeze_decom_epoch', 30)
            
            if epoch < freeze_decom_epoch:
                # 阶段1: 训练 Encoder + CTDN + Decoder（有监督）
                print(f"Stage 1: Training Encoder + CTDN + Decoder (Epoch {epoch})")
                # 确保分解网络可训练
                for param in self.model.module.decom.parameters():
                    param.requires_grad = True
                # 冻结扩散模型
                for param in self.model.module.Unet.parameters():
                    param.requires_grad = False
                    
            elif epoch < unfreeze_decom_epoch:
                # 阶段2: 冻结分解网络，训练扩散模型（无监督）
                print(f"Stage 2: Freezing decomposition network, training diffusion model (Epoch {epoch})")
                # 冻结分解网络
                for param in self.model.module.decom.parameters():
                    param.requires_grad = False
                # 确保扩散模型可训练
                for param in self.model.module.Unet.parameters():
                    param.requires_grad = True
                    
            else:
                # 阶段3: 联合微调
                print(f"Stage 3: Joint fine-tuning (Epoch {epoch})")
                # 解冻分解网络
                for param in self.model.module.decom.parameters():
                    param.requires_grad = True
                # 确保扩散模型可训练
                for param in self.model.module.Unet.parameters():
                    param.requires_grad = True

            # 打印当前阶段的参数统计
            self._print_trainable_params()

            for i, (x, y) in enumerate(train_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                self.model.train()
                self.step += 1

                x = x.to(self.device)
                data_time += time.time() - data_start

                self.optimizer.zero_grad()
                
                output = self.model.module(x)
                
                # 根据训练阶段计算不同的损失
                # 阶段1损失：内容损失 + 分解损失
                # 内容损失: L_con = ||I - D(E(I))||^2
                con_loss = self.l2_loss(output["low_recon"], x[:, :3, ...]) + self.l2_loss(output["high_recon"], x[:, 3:, ...])
                
                # 分解损失: L_dec = L_rec + λ2 * L_ref + λ3 * L_ill
                # 重构损失: L_rec = ||F - R * L||_1
                rec_loss = output["rec_loss"]
                # 反射一致性损失: L_ref = ||R1 - R2||_1
                ref_loss = output["ref_loss"]
                # 照度平滑损失: L_ill = ||∇L * exp(-λg * R)||^2
                ill_loss = output["ill_loss"]
                
                # 阶段2和3损失：扩散损失 + 自约束一致性损失
                # 扩散损失: L_diff = ||ϵ - ϵ_θ(x_t, ẋ, t)||^2
                noise_loss = self.l2_loss(output["noise_output"], output["e"])
                
                # 自约束一致性损失: L_scc = ||F^_low - F~_low||_1
                scc_loss = self.l1_loss(output["pred_fea"], output["pseudo_label"])
                
                # 根据训练阶段组合不同的损失
                if epoch < freeze_decom_epoch:
                    # 阶段1: 只使用分解网络相关损失
                    # 超参数 (论文中 λ2=0.1, λ3=0.01)
                    lambda_2 = 0.1   # 控制 L_ref 权重
                    lambda_3 = 0.01  # 控制 L_ill 权重
                    
                    loss = con_loss + rec_loss + lambda_2 * ref_loss + lambda_3 * ill_loss
                
                elif epoch < unfreeze_decom_epoch:
                    # 阶段2: 只使用扩散模型相关损失
                    # 超参数 (论文中 λ1=0.01)
                    lambda_1 = 0.01  # 控制 L_scc 权重
                    
                    loss = noise_loss + lambda_1 * scc_loss
                    
                else:
                    # 阶段3: 联合微调，使用所有损失
                    # 超参数
                    lambda_1 = 0.01  # 控制 L_scc 权重
                    lambda_2 = 0.1   # 控制 L_ref 权重
                    lambda_3 = 0.01  # 控制 L_ill 权重
                    
                    loss = con_loss + rec_loss + lambda_2 * ref_loss + lambda_3 * ill_loss + noise_loss + lambda_1 * scc_loss
                
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)
                
                # 更新数据加载时间
                data_start = time.time()
                
                # 显示进度条
                if (i + 1) % 10 == 0:  # 每10个batch显示一次进度
                    # 计算当前epoch的ETA
                    elapsed_time = time.time() - epoch_start_time
                    batches_processed = i + 1
                    batches_remaining = total_batches - batches_processed
                    epoch_eta = (elapsed_time / batches_processed) * batches_remaining if batches_processed > 0 else 0
                    
                    # 计算总ETA
                    epochs_completed = epoch - self.start_epoch
                    epochs_remaining = total_epochs - epoch - 1
                    avg_time_per_epoch = elapsed_time / max(epochs_completed, 1)
                    total_eta = epoch_eta + (epochs_remaining * avg_time_per_epoch)
                    
                    # 准备损失字典用于进度条显示
                    if epoch < freeze_decom_epoch:
                        losses = {
                            'Con': con_loss.item() if 'con_loss' in locals() else 0,
                            'Rec': rec_loss.item() if 'rec_loss' in locals() else 0,
                            'Ref': ref_loss.item() if 'ref_loss' in locals() else 0,
                            'Ill': ill_loss.item() if 'ill_loss' in locals() else 0
                        }
                    elif epoch < unfreeze_decom_epoch:
                        losses = {
                            'Noise': noise_loss.item() if 'noise_loss' in locals() else 0,
                            'SCC': scc_loss.item() if 'scc_loss' in locals() else 0
                        }
                    else:
                        losses = {
                            'Con': con_loss.item() if 'con_loss' in locals() else 0,
                            'Rec': rec_loss.item() if 'rec_loss' in locals() else 0,
                            'Ref': ref_loss.item() if 'ref_loss' in locals() else 0,
                            'Ill': ill_loss.item() if 'ill_loss' in locals() else 0,
                            'Noise': noise_loss.item() if 'noise_loss' in locals() else 0,
                            'SCC': scc_loss.item() if 'scc_loss' in locals() else 0
                        }
                    
                    # 在同一行上更新进度条
                    progress = batches_processed / total_batches
                    bar_length = 30
                    filled_length = int(bar_length * progress)
                    bar = '█' * filled_length + '-' * (bar_length - filled_length)
                    
                    # 格式化损失
                    loss_str = ' '.join([f"{name}:{value:.5f}" for name, value in losses.items()])
                    
                    # 格式化ETA
                    def format_time(seconds):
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
                    
                    epoch_eta_str = format_time(epoch_eta)
                    total_eta_str = format_time(total_eta)
                    
                    # 打印信息在同一行上更新
                    print(f"\rEpoch {epoch} [{bar}] {batches_processed}/{total_batches} "
                          f"{loss_str} "
                          f"time:{data_time:.3f}s "
                          f"epoch_eta:{epoch_eta_str} "
                          f"total_eta:{total_eta_str}", end='', flush=True)

                data_time = 0  # 重置数据加载时间

                if self.step % self.config.training.validation_freq == 0 and self.step != 0:
                    self.validate(val_loader, epoch, self.step)

                # 根据训练阶段保存检查点到不同的目录
                if self.step % self.config.training.save_freq == 0 and self.step != 0:
                    # 确定当前训练阶段
                    if epoch < freeze_decom_epoch:
                        # 阶段1: 保存到stage1目录
                        stage_ckpt_dir = self.config.data.ckpt_dir.replace("stage2", "stage1")
                    elif epoch < unfreeze_decom_epoch:
                        # 阶段2: 保存到stage2目录
                        stage_ckpt_dir = self.config.data.ckpt_dir
                    else:
                        # 阶段3: 同时保存到stage1和stage2目录（联合微调）
                        # 保存到stage1目录
                        stage1_ckpt_dir = self.config.data.ckpt_dir.replace("stage2", "stage1")
                        self.save_checkpoint(epoch, self.step, ckpt_dir=stage1_ckpt_dir, prefix="joint_")
                        # 保存到stage2目录
                        stage_ckpt_dir = self.config.data.ckpt_dir
                    
                    self.save_checkpoint(epoch, self.step, ckpt_dir=stage_ckpt_dir)

            if hasattr(self, 'scheduler'):
                self.scheduler.step()
            # 每个epoch结束后换行
            if total_batches > 0:
                print()  # 换行

    def validate(self, val_loader, epoch=None, step=None):
        self.model.eval()
        val_loss = 0
        save_dir = self.args.image_folder if self.args.image_folder else "results"
        
        # 创建主保存目录
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 创建验证步数目录
        step_dir = os.path.join(save_dir, f"step_{step}")
        if not os.path.exists(step_dir):
            os.makedirs(step_dir)
        
        # 创建子目录
        reflectance_dir = os.path.join(step_dir, "reflectance")
        illumination_dir = os.path.join(step_dir, "illumination")
        reconstructed_dir = os.path.join(step_dir, "reconstructed")
        enhanced_dir = os.path.join(step_dir, "enhanced")
        
        for dir_path in [reflectance_dir, illumination_dir, reconstructed_dir, enhanced_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
        
        with torch.no_grad():
            for i, (x, y) in enumerate(val_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                x = x.to(self.device)

                output = self.model.module(x)
                
                # 保存分解结果（第一阶段）
                # 确保我们正在第一阶段（epoch < freeze_decom_epoch）
                is_stage1 = epoch is not None and epoch < self.config.training.freeze_decom_epoch
                
                if is_stage1:
                    # 保存反射图和照明图
                    if "low_R" in output and "low_L" in output:
                        # 保存低光图像的反射图
                        for j in range(min(4, output["low_R"].size(0))):  # 限制保存前4个样本
                            ref_path = os.path.join(reflectance_dir, f"epoch_{epoch}_step_{step}_batch_{i}_sample_{j}.png")
                            utils.save_image(output["low_R"][j], ref_path)
                            
                        # 保存低光图像的照明图
                        for j in range(min(4, output["low_L"].size(0))):  # 限制保存前4个样本
                            ill_path = os.path.join(illumination_dir, f"epoch_{epoch}_step_{step}_batch_{i}_sample_{j}.png")
                            utils.save_image(output["low_L"][j], ill_path)
                    
                    # 保存解码器重建的图像（验证自编码器有效性）
                    if "low_recon" in output:
                        for j in range(min(4, output["low_recon"].size(0))):  # 限制保存前4个样本
                            recon_path = os.path.join(reconstructed_dir, f"epoch_{epoch}_step_{step}_batch_{i}_sample_{j}.png")
                            utils.save_image(output["low_recon"][j], recon_path)
                            
                    print(f"Stage 1 validation - Saved reflectance, illumination and reconstructed images for batch {i}")
                
                # 保存增强结果（仅在第二阶段及以后）
                if "pred_x" in output and epoch is not None and epoch >= self.config.training.freeze_decom_epoch:
                    pred_x = output["pred_x"]
                    target_x = x[:, :3, ...]  # 只取低光图像作为目标（3通道）
                    
                    # 如果尺寸不匹配，进行调整
                    if pred_x.shape != target_x.shape:
                        print(f"Shape mismatch - pred: {pred_x.shape}, target: {target_x.shape}")
                        # 取前3个通道作为目标
                        target_x = target_x[:, :pred_x.shape[1], :, :] if pred_x.shape[1] < 3 else target_x
                        # 调整预测结果尺寸以匹配目标
                        if pred_x.shape[2:] != target_x.shape[2:]:
                            pred_x = torch.nn.functional.interpolate(pred_x, size=target_x.shape[2:], mode='bilinear', align_corners=False)
                    
                    # 保存增强图像
                    for j in range(min(4, pred_x.size(0))):  # 限制保存前4个样本
                        enh_path = os.path.join(enhanced_dir, f"epoch_{epoch}_step_{step}_batch_{i}_sample_{j}.png")
                        utils.save_image(pred_x[j], enh_path)
                    
                    loss = self.l2_loss(pred_x, target_x)
                    val_loss += loss.item()
                    
                    print(f"Stage 2/3 validation - Saved enhanced images for batch {i}")

        if epoch is not None and epoch >= self.config.training.freeze_decom_epoch:
            val_loss /= len(val_loader)
            print(f"Validation Loss: {val_loss:.6f}")

    def save_checkpoint(self, epoch, step, ckpt_dir=None, prefix=""):
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        if hasattr(self, 'scheduler'):
            checkpoint['scheduler'] = self.scheduler.state_dict()

        # 使用传入的目录或配置中的目录
        save_dir = ckpt_dir if ckpt_dir else self.config.data.ckpt_dir
        
        # 确保检查点目录存在
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        save_path = os.path.join(save_dir, f"{prefix}model_{epoch}_{step}.pth")
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")
