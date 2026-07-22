import torch.nn as nn
import torch
import math
import numpy



#######################用1*1的卷积学习p和mix，不用预训练的方式
r = 0.7

def MSFA_filter(data, MSFA_k):
    H, W, B = data.shape
    assert B == MSFA_k.shape[0] * MSFA_k.shape[1], f"Number of bands: {B}. Shape of MSFA: {MSFA_k.shape}"
    MSFA_k_h, MSFA_k_w = MSFA_k.shape
    assert H % MSFA_k_h == 0 and W % MSFA_k_w == 0, f"Height or width of data: {H}, {W} is not divided by height or width of blur kernel: {MSFA_k_h}, {MSFA_k_w}"
    
    MSFA_kernel = numpy.zeros((MSFA_k_h, MSFA_k_w, B))
    for i in range(MSFA_k_h):
        for j in range(MSFA_k_w):
            MSFA_kernel[i, j, int(MSFA_k[i, j])] = 1
    MSFA_map = numpy.tile(MSFA_kernel, (H // MSFA_k_h, W // MSFA_k_w, 1))
    mosaic = numpy.sum(data * MSFA_map, axis=-1, keepdims=True)
    # mosaic = pixel_shuffle_inv(mosaic.transpose(2, 0, 1)[numpy.newaxis,:], 4)[0].transpose(1, 2, 0)
    return mosaic

def compute_histogram(tensor, bins=100):
    """Returns histogram counts and bin edges."""
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    hist = torch.histc(tensor, bins=bins, min=min_val, max=max_val)
    bin_edges = torch.linspace(min_val, max_val, bins + 1)
    return hist, bin_edges

def get_percent_cdf_index(hist, a=0.98):
    """Returns the bin index where CDF >= 98%."""
    cdf = torch.cumsum(hist, dim=0) / torch.sum(hist)  # Normalize to [0, 1]
    if a > 0.5:
        return torch.searchsorted(cdf, 1-a).item(), torch.searchsorted(cdf, a).item()  # First index where CDF >= 98%
    else:
        return torch.searchsorted(cdf, a).item(), torch.searchsorted(cdf, 1-a).item()  # First index where CDF >= 98%

class MS_block(nn.Module):
    def __init__(self, num_bands=31, mix_bands=16):
        super(MS_block, self).__init__()
        self.msfa_size = 4
        self.relu=nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels=mix_bands+1, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=num_bands, kernel_size=3, stride=1, padding=1)

        self.conv5 = nn.Conv2d(in_channels=31, out_channels=16, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv5.weight.data = torch.ones_like(self.conv5.weight)
        self.conv5.weight.data /= 31


    def forward(self, x, RAW, msfa, r2, rp, mask1, mask2, interval):
        # mix = torch.nn.functional.conv2d(x, r2)

        mix = self.conv5(x)
        # mix = conv_share(x)
        

        RAW_learn = torch.nn.functional.conv2d(mix, msfa, stride=msfa.shape[-1], padding=0, groups=mix.shape[1])
        
        rl = RAW - RAW_learn
        hist, bin_edges = compute_histogram(rl.detach().flatten().unsqueeze(0), bins=1000)
        idx_l, idx_h = get_percent_cdf_index(hist, r)
        value_l, value_h = bin_edges[idx_l], bin_edges[idx_h]
        mask1 = mask1 - (rl > value_l).float() * (rl < value_h).float() 
        rh = torch.nn.functional.interpolate(rl*mask1,scale_factor=4,mode='bicubic')

        rrh = self.conv1(torch.cat((rh, rp*mask2), dim=1))
        rrh = self.conv3(self.relu(self.conv2(rrh))) + rrh
        rrh = self.conv4(rrh)

        x = rrh + x
        return x, rl, mask1, mask2

class PAN_block(nn.Module):
    def __init__(self, num_bands=31,mix_bands=16):
        super(PAN_block, self).__init__()
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels=mix_bands+1, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=num_bands, kernel_size=3, stride=1, padding=1)

        self.conv5 = nn.Conv2d(in_channels=31, out_channels=1, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv5.weight.data = torch.ones_like(self.conv5.weight)
        self.conv5.weight.data /= 31

    def forward(self, x, pan, r1, rl,  mask1, mask2, interval):
        # p = torch.nn.functional.conv2d(x, r1)

        p = self.conv5(x)
        # p = conv_share(x)

        rp = pan - p
        hist, bin_edges = compute_histogram(rp.detach().flatten().unsqueeze(0), bins=1000)
        idx_l, idx_h = get_percent_cdf_index(hist, r)
        value_l, value_h = bin_edges[idx_l], bin_edges[idx_h]
        mask2 = mask2 - (rp > value_l).float() * (rp < value_h).float() 

        rh = torch.nn.functional.interpolate(rl*mask1, scale_factor=4,mode='bicubic')
        rrh = self.conv1(torch.cat((rh, rp*mask2), dim=1))
        rrh = self.conv3(self.relu(self.conv2(rrh))) + rrh
        rrh = self.conv4(rrh)

        x = rrh + x
        return x, rp, mask1, mask2


class EIONET(nn.Module):
    def __init__(self):
        super(EIONET, self).__init__()
        self.num_iters = 8
        self.MS_Blk=nn.ModuleList([MS_block() for _ in range(self.num_iters)])
        self.PAN_Blk = nn.ModuleList([PAN_block() for _ in range(self.num_iters)])

        self.conv16_31 = nn.Conv2d(16,31,1,1,0,bias=False)
        self.shallow_fusion = nn.Sequential(nn.Conv2d(17, 64, 3, 1, 1),
                                            nn.ReLU(),
                                            nn.Conv2d(64, 128, 3, 1, 1),
                                            nn.ReLU(),
                                            nn.Conv2d(128, 31, 3, 1, 1))
        self.rh_init = nn.Sequential(nn.Conv2d(17, 64, 3, 1, 1),
                                            nn.ReLU(),
                                            nn.Conv2d(64, 128, 3, 1, 1),
                                            nn.ReLU(),
                                            nn.Conv2d(128, 31, 3, 1, 1))
        # self.shallow_fusion = nn.Conv2d(17, 31, 3, 1, 1)
        self.r1 = None
        self.r2 = None

        self.conv5 = nn.Conv2d(in_channels=31, out_channels=1, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv5.weight.data = torch.ones_like(self.conv5.weight)
        self.conv5.weight.data /= 31
        
        
        
        # # self.conv5.weight.data = torch.randn(self.conv5.weight.shape)
        
        # # # 1
        # self.conv5.weight.data = torch.ones_like(self.conv5.weight)

        # self.conv5.weight.data /= self.conv5.weight.data.sum()
        # # csd = torch.load("/home/xiexieiii/code/exp/Pre_Train_R1/model/best_980.pth")
        # # self.conv5.weight.data = csd["convs.weight"]
        # # self.conv5.weight.requires_grad = False

        # self.conv6 = nn.Conv2d(in_channels=31, out_channels=16, kernel_size=1, stride=1, padding=0, bias=False)
        # # self.conv6.weight.data = torch.randn(self.conv6.weight.shape)
        # # # 1
        # self.conv6.weight.data = torch.ones_like(self.conv6.weight)
        # for i in range(16):
        #     self.conv6.weight[i].data /= self.conv6.weight[i].data.sum()



        # csd = torch.load("/home/xiexieiii/code/exp/Pre_Train_R2/model/best_796.pth")
        # self.conv6.weight.data = csd["convs.weight"]
        # self.conv6.weight.requires_grad = False
      
    def forward(self, RAW, pan, msfa):
        up_raw = nn.functional.interpolate(RAW, scale_factor=4, mode='bicubic')
      
        x = self.shallow_fusion(torch.cat((up_raw, pan), 1))
        mask1 = torch.ones_like(RAW) * self.num_iters 
        mask2 = torch.ones_like(pan) * self.num_iters 
        # mask1 = torch.ones_like(RAW) 
        # mask2 = torch.ones_like(pan) 

        # p = torch.nn.functional.conv2d(x, self.r1)

        p = self.conv5(x)
        rp = pan - p
        

        for ms_blk, pan_blk in zip(self.MS_Blk, self.PAN_Blk):
            x, rl, mask1, mask2 = ms_blk(x, RAW, msfa, self.r2, rp, mask1, mask2, self.num_iters)
            x, rp, mask1, mask2 = pan_blk(x, pan, self.r1, rl, mask1, mask2, self.num_iters)
            
        return x