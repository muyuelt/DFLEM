import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dWithConstraint(nn.Conv2d):
    '''
    Lawhern V J, Solon A J, Waytowich N R, et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces[J]. Journal of neural engineering, 2018, 15(5): 056013.
    '''

    def __init__(self, *args, doWeightNorm=True, max_norm=1., **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)


    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)

    def __call__(self, *input, **kwargs):
        return super()._call_impl(*input, **kwargs)

def temporal_block(fliter=8):

    return nn.Sequential(
        nn.Conv2d(1, fliter, kernel_size=(1, 40), padding='same', bias=False),
        nn.BatchNorm2d(fliter),
    )


def diff_block(fliter=8):

    return nn.Sequential(
        nn.Conv2d(1, fliter, kernel_size=(1, 50), padding='same', bias=False),
        nn.BatchNorm2d(fliter),
    )


def spatial_block(fliter=8, dropout=0.5):

    return nn.Sequential(
        Conv2dWithConstraint(fliter, fliter * 2, kernel_size=(21, 1), groups=fliter, bias=False),
        nn.BatchNorm2d(fliter * 2),
        nn.ELU(),
        nn.AvgPool2d(kernel_size=(1, 4)),
        nn.Dropout(p=dropout),
    )


def apply_patch_mask(tensor, patch_size=10, drop_prob=0.5):

    batch_size, num_patches, length = tensor.size()
    assert length % patch_size == 0, "长度必须能够被 patch_size 整除"

    patches = tensor.unfold(2, patch_size, patch_size).contiguous()
    patches = patches.view(batch_size, num_patches, -1, patch_size)


    mask = torch.rand((batch_size, num_patches, patches.size(2)), device=tensor.device) < drop_prob
    mask = mask.unsqueeze(-1).expand_as(patches)


    masked_patches = patches.masked_fill(mask, 0)


    result = masked_patches.view(batch_size, num_patches, -1)

    return result


class feature_intra_module(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1_1 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False),
            nn.BatchNorm2d(16),
        )
        self.conv1_1_1 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False,dilation=2),
            nn.BatchNorm2d(16),
        )
        self.conv1_1_2 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),
        )

        self.conv1_m = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),

        )
        self.conv2_m = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),

        )
        self.conv3_m = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),

        )
        self.conv1_2 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False),
            nn.BatchNorm2d(16),
        )

        self.conv1_2_1 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False,dilation=2),
            nn.BatchNorm2d(16),
        )

        self.conv1_2_2 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),
        )


        self.conv1_3 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
        )

        self.conv1_3_1 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False,dilation=2),
            nn.BatchNorm2d(16),
        )

        self.conv1_3_2 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=1),
        )


        self.conv2_1 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False),
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,1),bias=False),
            nn.BatchNorm2d(16),

        )

        self.conv2_2 = nn.Sequential(
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,8),groups=16,padding='same',bias=False),
            nn.Conv2d(in_channels=16,out_channels=16,kernel_size=(1,1),bias=False),
            nn.BatchNorm2d(16),
        )

        self.add_level_cov1 = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2, 1), bias=False, groups=16)
        self.add_level_cov2 = nn.Conv2d(in_channels=16, out_channels=16, kernel_size=(2, 1), bias=False, groups=16)

    def forward(self,x1,x2,x3):
        y1 = self.conv1_1_2(self.conv1_1(x1) + self.conv1_1_1(x1)) + self.conv1_m(x1)
        y2 = self.conv2_1(self.add_level_cov1(torch.cat([self.conv1_2_2(self.conv1_2(x2) + self.conv1_2_1(x2)),y1],dim=2))) + self.conv2_m(x2)
        y3 = self.conv2_2(self.add_level_cov2(torch.cat([self.conv1_3_2(self.conv1_3(x3) + self.conv1_3_1(x3)),y2],dim=2))) + self.conv3_m(x3)
        return y1,y2,y3

class offset_attention_EEGNet(nn.Module):
    N_CH = 21          
    T = 170            
    F1 = 8             
    F2 = 16           

    def __init__(self):
        super().__init__()

        self.diff_main = diff_block(self.F1)  
        self.diff_a = diff_block(self.F1)      
        self.diff_b = diff_block(self.F1)      

        self.fuse_diff = nn.Conv2d(self.F1 * self.N_CH, self.F1 * self.N_CH,
                                   kernel_size=(2, 1), groups=self.F1 * self.N_CH, bias=False)


        self.temporal = temporal_block(self.F1)          
        self.spatial_1 = spatial_block(self.F1)
        self.spatial_2 = spatial_block(self.F1)
        self.spatial_3 = spatial_block(self.F1)

        self.cross_view = feature_intra_module()
        self.fuse_late = nn.Conv2d(self.F2, self.F2, kernel_size=(2, 1), groups=self.F2, bias=False)
        self.attn = CBAM(self.F2, 2)

        self.pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(p=0.5),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.F2*(170//32),5)
        )
    def forward(self, x):

        x3 = x.reshape(-1, 1, self.N_CH, self.T)
        x2 = apply_patch_mask(x, patch_size=10, drop_prob=0.3).reshape(-1, 1, self.N_CH, self.T)
        x1 = apply_patch_mask(x, patch_size=10, drop_prob=0.6).reshape(-1, 1, self.N_CH, self.T)


        diff_a = (x1 - x2) + self.diff_a(x1 - x2)          # (B, F1, N_CH, T)
        diff_b = (x1 - x3) + self.diff_b(x1 - x3)
        pair = torch.cat([diff_a.unsqueeze(3), diff_b.unsqueeze(3)], dim=3)      # (B, F1, N_CH, 2, T)
        x1 = x1 + self.fuse_diff(pair.reshape(-1, self.F1 * self.N_CH, 2, self.T)
                                 ).reshape(-1, self.F1, self.N_CH, self.T)
        x2 = x2 + (x2 - x3) + self.diff_main(x2 - x3)
        x3 = self.temporal(x3)

        x1 = self.spatial_1(x1)
        x2 = self.spatial_2(x2)
        x3 = self.spatial_3(x3)


        x3, x2, x1 = self.cross_view(x3, x2, x1)
        x1, x2, x3 = F.elu(x1), F.elu(x2), F.elu(x3)

        x1 = x1 + self.fuse_late(torch.cat([x1 - x2, x1 - x3], dim=2))
        x1 = self.attn(x1)
        x1 = self.pool(x1)
        return self.fc(x1)
