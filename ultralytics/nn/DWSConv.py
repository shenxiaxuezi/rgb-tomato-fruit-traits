import torch.nn as nn
import torch
from ultralytics.nn.smu import SMU
class DWSConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, act=True):
        print(f"c1,c2 input: {c1,c2}")
        print(f"s input: {s}")
        super(DWSConv, self).__init__()
        self.depthwise_conv = nn.Conv2d(c1, c1, kernel_size=k, stride=s, padding=p, groups=c1)
        self.pointwise_conv = nn.Conv2d(c1, c2, kernel_size=1, stride=1)
        self.bn = nn.RMSNorm(c2)
        self.act = nn.SiLU if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
    def forward(self, x):
        # 打印输入张量形状
        print(f"Input shape: {x.shape}")
        
        # 深度卷积
        x = self.depthwise_conv(x)
        # print(f"After depthwise_conv shape: {x.shape}")
        
        # 点卷积
        x = self.pointwise_conv(x)
        # print(f"After pointwise_conv shape: {x.shape}")
        
        # 批归一化
        x = self.bn(x)
        # print(f"After BatchNorm shape: {x.shape}")
        
        # 激活函数
        x = self.act(x)
        print(f"After activation shape: {x.shape}")
        
        return x
        # print(f"Input shape: {x.shape}")

        # y = self.act(self.bn(self.pointwise_conv(self.depthwise_conv(x))))
        # print(f"output shape: {y.shape}")

        # return y
    def fuseforward(self, x):

        return self.act(self.pointwise_conv(self.depthwise_conv(x)))
