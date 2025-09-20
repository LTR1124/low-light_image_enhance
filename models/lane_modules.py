"""
自定义模块用于夜间车道线图像增强
包含Lane Attention Module (LAM)
    Illumination-Aware Retinex Enhancement Module (IAREM)
    Multi-Scale Detail Restoration Module (MSDRM)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LaneAttentionModule(nn.Module):
    """
    Lane Attention Module (LAM)
    专门针对车道线特征设计的注意力机制
    """
    def __init__(self, in_channels, reduction=16):
        super(LaneAttentionModule, self).__init__()
        # 方向感知卷积 - 水平和垂直方向
        self.conv_h = nn.Conv2d(in_channels, in_channels // 4, kernel_size=(1, 3), padding=(0, 1), groups=in_channels // 8)
        self.conv_v = nn.Conv2d(in_channels, in_channels // 4, kernel_size=(3, 1), padding=(1, 0), groups=in_channels // 8)
        
        # 多尺度上下文聚合
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(2)
        self.pool3 = nn.AdaptiveAvgPool2d(3)
        self.pool4 = nn.AdaptiveAvgPool2d(6)
        
        # 特征融合 - 精确计算通道数
        # direction_feat: (in_channels//4) * 2
        # multi_scale_feat: in_channels * 4 (每个池化特征扩展到in_channels)
        direction_feat_channels = (in_channels // 4) * 2
        multi_scale_feat_channels = in_channels * 4
        total_channels = direction_feat_channels + multi_scale_feat_channels
        
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 对比度增强
        self.contrast_enhance = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 方向感知特征提取
        feat_h = self.conv_h(x)
        feat_v = self.conv_v(x)
        direction_feat = torch.cat([feat_h, feat_v], dim=1)
        
        # 多尺度上下文聚合
        pool1 = self.pool1(x)
        pool2 = self.pool2(x)
        pool3 = self.pool3(x)
        pool4 = self.pool4(x)
        
        # 上采样并确保所有特征图都有in_channels个通道
        b, c, h, w = x.shape
        up1 = pool1.expand(b, c, h, w)
        up2 = F.interpolate(pool2, size=(h, w), mode='nearest')
        up3 = F.interpolate(pool3, size=(h, w), mode='nearest')
        up4 = F.interpolate(pool4, size=(h, w), mode='nearest')
        
        # 确保所有池化特征都扩展到in_channels通道数
        if up2.size(1) != c:
            up2 = up2.expand(-1, c, -1, -1)
        if up3.size(1) != c:
            up3 = up3.expand(-1, c, -1, -1)
        if up4.size(1) != c:
            up4 = up4.expand(-1, c, -1, -1)
            
        multi_scale_feat = torch.cat([up1, up2, up3, up4], dim=1)
        
        # 特征融合
        attention_input = torch.cat([direction_feat, multi_scale_feat], dim=1)
        attention_map = self.fusion(attention_input)
        
        # 对比度增强
        contrast_weight = self.contrast_enhance(x)
        
        # 应用注意力和对比度增强
        enhanced_feat = x * attention_map + x * contrast_weight
        
        return enhanced_feat


class IlluminationAwareRetinexEnhancement(nn.Module):
    """
    Illumination-Aware Retinex Enhancement Module (IAREM)
    改进的Retinex理论，专门针对低光照图像的光照不均问题
    """
    def __init__(self, channels=64):
        super(IlluminationAwareRetinexEnhancement, self).__init__()
        # 输入特征通道数（3通道RGB图像）
        self.input_channels = 3
        
        # 特征提取以匹配通道数
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(self.input_channels, channels // 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # 多尺度光照估计
        self.illumination_est = nn.ModuleList([
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.Conv2d(channels, channels // 2, kernel_size=5, padding=2),
            nn.Conv2d(channels, channels // 2, kernel_size=7, padding=3)
        ])
        
        # 自适应融合
        self.fusion_weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels // 2 * 3, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 3, kernel_size=1),
            nn.Softmax(dim=1)
        )
        
        # 噪声感知模块
        self.noise_estimator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 边缘保持增强
        self.edge_preserve = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1)
        )
        
        # 生成光照图
        self.illumination_generator = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 3, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 生成反射图
        self.reflectance_generator = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 3, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 输入x是3通道的RGB图像
        # 特征提取
        features = self.feature_extractor(x)
        
        # 多尺度光照估计
        illuminations = []
        for conv in self.illumination_est:
            illumination = conv(features)
            illuminations.append(illumination)
        
        # 拼接所有光照估计结果
        illumination_concat = torch.cat(illuminations, dim=1)
        
        # 计算自适应融合权重
        weights = self.fusion_weights(illumination_concat)
        
        # 加权融合光照估计
        fused_illumination = sum(w * ill for w, ill in zip(torch.chunk(weights, 3, dim=1), illuminations))
        
        # 噪声水平估计
        noise_level = self.noise_estimator(features)
        
        # 生成光照图和反射图
        illumination_map = self.illumination_generator(fused_illumination)
        reflectance_feat = self.reflectance_generator(fused_illumination)
        
        # 计算反射分量（Retinex分解）
        # 使用噪声感知权重避免噪声放大
        reflectance = x / (illumination_map + 1e-6) * (1 - noise_level) + x * noise_level
        
        # 边缘保持增强
        enhanced_reflectance = self.edge_preserve(reflectance)
        
        # 重构增强图像
        enhanced_image = enhanced_reflectance * illumination_map
        
        return enhanced_image, reflectance_feat, illumination_map


class MultiScaleDetailRestoration(nn.Module):
    """
    Multi-Scale Detail Restoration Module (MSDRM)
    用于恢复低光照图像中丢失的细节信息
    """
    def __init__(self, in_channels=64):
        super(MultiScaleDetailRestoration, self).__init__()
        # 多尺度空洞卷积特征提取
        self.multi_scale_conv = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=1, dilation=1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=3, dilation=3),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=4, dilation=4)
        ])
        
        # 细节感知注意力
        self.detail_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 自适应增强
        self.adaptive_enhance = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 细节融合
        self.detail_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        # 多尺度特征提取
        multi_scale_features = []
        for conv in self.multi_scale_conv:
            feat = conv(x)
            multi_scale_features.append(feat)
        
        # 拼接多尺度特征
        multi_scale_feat = torch.cat(multi_scale_features, dim=1)
        
        # 计算细节感知注意力
        gradient_x = torch.abs(F.conv2d(x, torch.tensor([[-1, 0, 1]], dtype=torch.float32).view(1, 1, 1, 3).repeat(x.size(1), 1, 1, 1).to(x.device), 
                                padding=(0, 1), groups=x.size(1)))
        gradient_y = torch.abs(F.conv2d(x, torch.tensor([[-1], [0], [1]], dtype=torch.float32).view(1, 1, 3, 1).repeat(x.size(1), 1, 1, 1).to(x.device), 
                                padding=(1, 0), groups=x.size(1)))
        gradient_mag = torch.sqrt(gradient_x ** 2 + gradient_y ** 2 + 1e-8)
        detail_attention = self.detail_attention(gradient_mag)
        
        # 自适应增强
        enhancement_weight = self.adaptive_enhance(multi_scale_feat)
        
        # 应用注意力和增强
        enhanced_details = multi_scale_feat * detail_attention * enhancement_weight
        
        # 细节融合
        fused_features = self.detail_fusion(torch.cat([x, enhanced_details], dim=1))
        
        return fused_features