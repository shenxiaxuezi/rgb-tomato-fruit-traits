import torch  # 导入 PyTorch 库
import torch.nn.functional as F  # 导入 PyTorch 的函数库
import torch.nn as nn  # 导入 PyTorch 的神经网络模块

# 自定义 GroupBatchnorm2d 类，实现分组批量归一化
class GroupBatchnorm2d(nn.Module):
    def __init__(self, c_num:int, group_num:int = 16, eps:float = 1e-10):
        super(GroupBatchnorm2d,self).__init__()  # 调用父类构造函数
        # 确保分组数不超过通道数
        group_num = min(group_num, c_num)
        assert c_num >= group_num  # 断言 c_num 大于等于 group_num
        self.group_num  = group_num  # 设置分组数量
        self.gamma      = nn.Parameter(torch.randn(c_num, 1, 1))  # 创建可训练参数 gamma
        self.beta       = nn.Parameter(torch.zeros(c_num, 1, 1))  # 创建可训练参数 beta
        self.eps        = eps  # 设置小的常数 eps 用于稳定计算

    def forward(self, x):
        N, C, H, W  = x.size()  # 获取输入张量的尺寸
        x           = x.view(N, self.group_num, -1)  # 将输入张量重新排列为指定的形状
        mean        = x.mean(dim=2, keepdim=True)  # 计算每个组的均值
        std         = x.std(dim=2, keepdim=True)  # 计算每个组的标准差
        x           = (x - mean) / (std + self.eps)  # 应用批量归一化
        x           = x.view(N, C, H, W)  # 恢复原始形状
        return x * self.gamma + self.beta  # 返回归一化后的张量
    
# 自定义 SRU（Spatial and Reconstruct Unit）类
class SRU(nn.Module):
    def __init__(self,
                 oup_channels:int,  # 输出通道数
                 group_num:int = 16,  # 分组数，默认为16
                 gate_treshold:float = 0.5,  # 门控阈值，默认为0.5
                 torch_gn:bool = False  # 是否使用PyTorch内置的GroupNorm，默认为False
                 ):
        super().__init__()  # 调用父类构造函数

         # 初始化 GroupNorm 层或自定义 GroupBatchnorm2d 层
        self.gn = nn.GroupNorm(num_channels=oup_channels, num_groups=group_num) if torch_gn else GroupBatchnorm2d(c_num=oup_channels, group_num=group_num)
        self.gate_treshold  = gate_treshold  # 设置门控阈值
        self.sigomid        = nn.Sigmoid()  # 创建 sigmoid 激活函数

    def forward(self, x):
        gn_x        = self.gn(x)  # 应用分组批量归一化
        w_gamma     = self.gn.gamma / sum(self.gn.gamma)  # 计算 gamma 权重
        reweights   = self.sigomid(gn_x * w_gamma)  # 计算重要性权重

        # 门控机制
        info_mask    = reweights >= self.gate_treshold  # 计算信息门控掩码
        noninfo_mask = reweights < self.gate_treshold  # 计算非信息门控掩码
        x_1          = info_mask * x  # 使用信息门控掩码
        x_2          = noninfo_mask * x  # 使用非信息门控掩码
        x            = self.reconstruct(x_1, x_2)  # 重构特征
        return x
    
    def reconstruct(self, x_1, x_2):
        # 确保x_1和x_2至少有1个通道
        if x_1.size(1) == 0:
            x_1 = torch.zeros_like(x_2) if x_2.size(1) > 0 else torch.zeros(1, 1, x_1.size(2), x_1.size(3), device=x_1.device)
        if x_2.size(1) == 0:
            x_2 = torch.zeros_like(x_1) if x_1.size(1) > 0 else torch.zeros(1, 1, x_2.size(2), x_2.size(3), device=x_2.device)
        
        # 计算分割大小
        split_size1 = max(1, x_1.size(1) // 2)
        split_size2 = max(1, x_2.size(1) // 2)
        
        # 确保分割正确
        try:
            if x_1.size(1) >= 2:
                x_11, x_12 = torch.split(x_1, [split_size1, x_1.size(1) - split_size1], dim=1)
            else:
                x_11 = x_1
                x_12 = x_1
            
            if x_2.size(1) >= 2:
                x_21, x_22 = torch.split(x_2, [split_size2, x_2.size(1) - split_size2], dim=1)
            else:
                x_21 = x_2
                x_22 = x_2
        except Exception as e:
            # 如果分割失败，使用简单的复制
            x_11 = x_12 = x_1
            x_21 = x_22 = x_2
        
        return torch.cat([x_11 + x_22, x_12 + x_21], dim=1)  # 重构特征并连接
    
# 自定义 CRU（Channel Reduction Unit）类
class CRU(nn.Module):
    def __init__(self, op_channel:int, alpha:float = 1/2, squeeze_radio:int = 2, group_size:int = 2, group_kernel_size:int = 3):
        super().__init__()  # 调用父类构造函数
        self.op_channel = op_channel
        self.alpha = alpha
        self.squeeze_radio = max(1, squeeze_radio)
        self.group_size = max(1, group_size)
        self.group_kernel_size = group_kernel_size
        
        # 只初始化不需要动态调整的层
        self.advavg = nn.AdaptiveAvgPool2d(1)  # 创建自适应平均池化层

    def forward(self, x):
        # 获取输入通道数
        in_channels = x.size(1)
        
        # 分割输入特征
        if in_channels <= 1:
            # 只有1个通道时，不分割
            up = low = x
        else:
            # 计算分割比例 - 确保分割大小之和等于输入通道数
            up_channel = max(1, int(self.alpha * in_channels))
            low_channel = in_channels - up_channel
            
            # 确保low_channel至少为1
            if low_channel < 1:
                up_channel = in_channels - 1
                low_channel = 1
            
            # 分割特征
            up, low = torch.split(x, [up_channel, low_channel], dim=1)
        
        # 动态计算squeeze_radio，确保至少为1
        squeeze_radio1 = max(1, up_channel // self.squeeze_radio)
        squeeze_radio2 = max(1, low_channel // self.squeeze_radio)
        
        # 创建临时的squeeze层 - 每次前向传播都创建以匹配当前输入
        squeeze1 = nn.Conv2d(up_channel, squeeze_radio1, kernel_size=1, bias=False).to(x.device)
        squeeze2 = nn.Conv2d(low_channel, squeeze_radio2, kernel_size=1, bias=False).to(x.device)
        
        # 将卷积层转换为与输入相同的类型
        squeeze1 = squeeze1.to(x.dtype)
        squeeze2 = squeeze2.to(x.dtype)
        
        # 应用squeeze操作
        up = squeeze1(up)
        low = squeeze2(low)
        
        # 计算适合的group_size，确保不超过输入通道数
        effective_group_size = min(self.group_size, up.size(1))
        
        # 计算输出通道数，确保能被分组数整除
        adjusted_op_channel = ((self.op_channel + effective_group_size - 1) // effective_group_size) * effective_group_size
        
        # 创建上层特征转换层
        GWC = nn.Conv2d(up.size(1), adjusted_op_channel, 
                       kernel_size=self.group_kernel_size, 
                       stride=1, 
                       padding=self.group_kernel_size // 2, 
                       groups=effective_group_size).to(x.device)
        PWC1 = nn.Conv2d(up.size(1), adjusted_op_channel, 
                        kernel_size=1, 
                        bias=False).to(x.device)
        
        # 将卷积层转换为与输入相同的类型
        GWC = GWC.to(x.dtype)
        PWC1 = PWC1.to(x.dtype)
        
        # 应用上层特征转换
        Y1 = GWC(up) + PWC1(up)
        
        # 计算下层PWC2的输出通道数
        pwc2_out = max(1, adjusted_op_channel - squeeze_radio2)
        
        # 创建下层特征转换层
        PWC2 = nn.Conv2d(squeeze_radio2, pwc2_out, 
                        kernel_size=1, 
                        bias=False).to(x.device)
        
        # 将卷积层转换为与输入相同的类型
        PWC2 = PWC2.to(x.dtype)
        
        # 应用下层特征转换
        pwc2_result = PWC2(low)
        Y2 = torch.cat([pwc2_result, low], dim=1)
        
        # 特征融合
        out = torch.cat([Y1, Y2], dim=1)
        
        # 自适应平均池化和softmax加权
        out = F.softmax(self.advavg(out), dim=1) * out
        
        # 确保分割的通道数为正数
        total_out_channels = out.size(1)
        split_size = max(1, total_out_channels // 2)
        out1, out2 = torch.split(out, [split_size, total_out_channels - split_size], dim=1)
        
        return out1 + out2
    
# 自定义 ScConv（Squeeze and Channel Reduction Convolution）模型
class ScConv(nn.Module):
    # 遵循YOLO的模块接口规范：in_channels, out_channels, kernel_size, stride, padding等
    # 支持两种调用方式：
    # 1. ScConv(c) - 输入和输出通道数相同
    # 2. ScConv(c1, c2) - 输入通道数为c1，输出通道数为c2
    def __init__(self, in_channels, out_channels=None, kernel_size=3, stride=1, padding=1, group_num=16, gate_treshold=0.5, alpha=1/2, squeeze_radio=2, group_size=2, group_kernel_size=3):
        super().__init__()  # 调用父类构造函数
        
        # 如果只传入一个参数，则输入和输出通道数相同
        if out_channels is None:
            out_channels = in_channels
        
        # 初始化SRU和CRU层，不添加额外的卷积层
        self.SRU = SRU(in_channels, group_num=group_num, gate_treshold=gate_treshold)  # 创建 SRU 层
        self.CRU = CRU(in_channels, alpha=alpha, squeeze_radio=squeeze_radio, group_size=group_size, group_kernel_size=group_kernel_size)  # 创建 CRU 层
        
        # 仅当输入和输出通道数不同时，添加通道转换层
        if in_channels != out_channels:
            self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, 
                                  stride=1, padding=0, bias=False)
        else:
            self.conv = None

    def forward(self, x):
        # 应用 SRU 和 CRU 层
        x = self.SRU(x)
        x = self.CRU(x)
        
        # 如果需要，转换通道数
        if self.conv is not None:
            x = self.conv(x)
        
        return x
    
if __name__ == '__main__':
    x       = torch.randn(1, 32, 16, 16)  # 创建随机输入张量
    model   = ScConv(32)  # 创建 ScConv 模型
    print(model(x).shape)  # 打印模型输出的形状