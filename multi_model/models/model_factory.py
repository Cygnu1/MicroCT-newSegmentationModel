import torch
from torch import nn
from torch.nn import functional as F
from models.swim_segmenter import SwinSegmenter, DecoderBlock
import timm

class ResNeXtEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model("resnext50_32x4d", pretrained=pretrained, features_only=True, out_indices=(1,2,3,4))
        self.channels = self.encoder.feature_info.channels()
    def forward(self, x):
        return self.encoder(x)

class ResNeXtSegmenter(SwinSegmenter):
    def __init__(self, pretrained=True):
        nn.Module.__init__(self)
        self.encoder = ResNeXtEncoder(pretrained)
        c1,c2,c3,c4 = self.encoder.channels
        self.decoder3 = DecoderBlock(c4,c3,c3)
        self.decoder2 = DecoderBlock(c3,c2,c2)
        self.decoder1 = DecoderBlock(c2,c1,c1)
        self.final_conv1 = nn.Conv2d(c1,64,3,padding=1,bias=False)
        self.final_bn1 = nn.BatchNorm2d(64)
        self.final_conv2 = nn.Conv2d(64,32,3,padding=1,bias=False)
        self.final_bn2 = nn.BatchNorm2d(32)
        self.segmentation_head = nn.Conv2d(32,1,1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self,x):
        size=x.shape[-2:]
        a,b,c,e=self.encoder(x)
        x=self.decoder1(self.decoder2(self.decoder3(e,c),b),a)
        x=F.interpolate(x,size=size,mode="bilinear",align_corners=False)
        return self.segmentation_head(self.relu(self.final_bn2(self.final_conv2(self.relu(self.final_bn1(self.final_conv1(x)))))))
    def train(self, mode=True):
        super().train(mode)
        if self.encoder_is_frozen():
            self.encoder.eval()  # freeze BatchNorm running statistics too
        return self

def double_conv(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))

class UNet(SwinSegmenter):
    def __init__(self):
        nn.Module.__init__(self)
        widths=(32,64,128,256,512)
        self.encoder=nn.ModuleList([double_conv(a,b) for a,b in zip((3,)+widths[:-1],widths)])
        self.decoder=nn.ModuleList([DecoderBlock(a,b,b) for a,b in zip(widths[:0:-1],widths[-2::-1])])
        self.segmentation_head=nn.Conv2d(32,1,1)
    def forward(self,x):
        skips=[]
        for i,block in enumerate(self.encoder):
            if i: x=F.max_pool2d(x,2)
            x=block(x)
            skips.append(x)
        for block,skip in zip(self.decoder,reversed(skips[:-1])):
            x=block(x,skip)
        return self.segmentation_head(x)

def build_model(name, pretrained=False):
    if name == "swin_base": return SwinSegmenter(pretrained=pretrained)
    if name == "resnext50": return ResNeXtSegmenter(pretrained=pretrained)
    if name == "unet": return UNet()
    raise ValueError(f"Unknown model: {name}")
