import numpy
import os
import scipy.io as scio
import cv2
import torch
from torch.utils.data import Dataset
import pickle
import tqdm
from tqdm.contrib import tzip
import h5py
import utils
from scipy import signal
import random
import scipy
import math
import OpenEXR
def MSFA_filter(dt, msfa):
    dt_t = torch.from_numpy(dt).float().permute(2, 0, 1).unsqueeze(0)
    msfa_kernel = torch.zeros(msfa.shape[0]*msfa.shape[1], 1, msfa.shape[0], msfa.shape[1]).to(dt_t.device)
    for i in range(msfa.shape[0]):
        for j in range(msfa.shape[1]):
            msfa_kernel[i*msfa.shape[0]+j, 0, i, j] += 1
    mosaic_t = torch.nn.functional.conv2d(dt_t, msfa_kernel, stride=msfa_kernel.shape[-1], padding=0, groups=dt_t.shape[1])
    mosaic = mosaic_t[0].permute(1, 2, 0).numpy()
    return mosaic
def crop_to_patch(img, size, stride):
    H, W = img.shape[:2]
    patches = []
    for h in range(0, H, stride):
        for w in range(0, W, stride):
            if h + size <= H and w + size <= W:
                patch = img[h: h + size, w: w + size, :]
                patches.append(patch)
    return patches

def shifted_anisotropic_Gaussian(k_size=21, sf=4, lambda_1=1.2, lambda_2=5., theta=0, shift=True):
    '''
    # modified version of https://github.com/cszn/USRNet/blob/master/utils/utils_sisr.py
    '''
    # set covariance matrix
    Lam = numpy.diag([lambda_1, lambda_2])
    U = numpy.array([[numpy.cos(theta), -numpy.sin(theta)],
                    [numpy.sin(theta),  numpy.cos(theta)]])
    sigma = U @ Lam @ U.T                                 # 2 x 2
    inv_sigma = numpy.linalg.inv(sigma)[None, None, :, :]    # 1 x 1 x 2 x 2

    # set expectation position (shifting kernel for aligned image)
    if shift:
        center = k_size // 2 + 0.5*(sf - k_size % 2)
    else:
        center = k_size // 2

    # Create meshgrid for Gaussian
    X, Y = numpy.meshgrid(range(k_size), range(k_size))
    Z = numpy.stack([X, Y], 2).astype(numpy.float32)[:, :, :, None]                  # k x k x 2 x 1

    # Calcualte Gaussian for every pixel of the kernel
    ZZ = Z - center
    ZZ_t = ZZ.transpose(0,1,3,2)
    ZZZ = -0.5 * numpy.squeeze(ZZ_t @ inv_sigma  @ ZZ).reshape([1, -1])
    kernel = scipy.special.softmax(ZZZ, axis=1).reshape([k_size, k_size]) # k x k

    # The convariance of the marginal distributions along x and y axis
    s1, s2 = sigma[0, 0], sigma[1, 1]
    # Pearson corrleation coefficient
    rho = sigma[0, 1] / (math.sqrt(s1) * math.sqrt(s2))
    kernel_infos = numpy.array([s1, s2, rho])   # (3,)

    return kernel, kernel_infos

def create_F_31_2_16():
    F = numpy.array(
        [
            [2.0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
            [1, 1, 1, 0, 0, 0, 0, 1, 1, 2,2, 4, 6, 8, 9, 11, 13, 15, 16, 17, 21, 21, 20, 19, 19, 17, 15, 12, 11, 10, 9],
            [5, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 4, 9, 12, 15, 20, 24, 29, 25, 21, 17, 13, 9, 6, 3, 2, 1, 1, 1, 1],
            [0, 0, 0, 0, 2, 8, 12, 17, 21, 23, 24, 24, 23, 21, 18, 16, 13, 10, 7, 5, 3, 2, 2, 1, 1, 1, 0,0,0,0,0],
            [1, 2, 4, 8, 12, 15, 19, 22, 25, 21, 18, 16, 12, 9, 7, 4, 2, 1, 1, 1, 1, 1,0, 0, 0, 0, 0, 0,1,1,1],
            [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16, 9, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [15, 17, 19, 20, 18, 17, 16, 15, 13, 11, 10, 8, 6, 5, 3, 1, 1, 1, 1, 1, 0, 0,0, 0,0, 0,0, 0,0, 0,0],

            [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 5, 7,9, 11, 13, 15, 16, 17, 19, 20, 21, 22, 25, 23, 20, 18, 15, 14, 13, 12],
            [1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 11, 13, 16, 17, 19, 22, 25, 29, 27, 24, 20, 18, 15, 13, 11, 10, 8, 6, 3, 2,2],
            [1, 1, 3, 6, 8, 11, 15, 19, 21, 23, 24, 24, 23, 21, 18, 16, 13, 11, 9, 7, 6, 4, 2, 2, 1, 1, 1,1,1,1,1],
            [8,10,11,13, 16, 17, 19, 22, 25,27, 29, 27, 24,22, 20, 18, 17, 15, 13,12, 11,10, 8, 6, 3, 2, 2,1,1,1,1],
            [21, 22, 22, 21, 20, 19, 18, 16, 14, 12, 11, 9, 7, 6, 5, 4, 3, 3, 4, 5,7, 5,4, 3, 3, 2, 2, 1, 1, 1, 1],
            [4, 5, 6, 8, 10, 11, 13, 15, 17, 19, 21, 22, 21, 20, 18, 16, 14, 12, 10, 8, 6, 4, 3, 3, 4, 5, 6, 7, 8, 9,9],
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6, 7, 8, 9, 9],
            [1, 1, 2, 3, 4, 3, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            [6, 6, 6, 6, 7, 8,9, 9, 10,10, 11, 11, 12, 12,12,11, 11, 11, 10, 10,9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 5],


           




            # [1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 11, 16, 19, 21, 20, 18, 16, 14, 11, 7, 5, 3, 2, 2, 1, 1, 2, 2, 2, 2, 2],
            # [5, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 21, 18, 15, 11, 8, 5, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            # [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16, 9, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            # [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 4, 8, 12, 15, 19, 22, 25, 21, 18, 16, 12, 9, 7, 4, 2, 1, 1, 1, 1, 1],
            # [5, 3, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 4, 9, 12, 15, 20, 24, 29, 25, 21, 17, 13, 9, 6, 3, 2, 1, 1, 1, 1],
            # [5, 6, 8, 10, 12, 14, 16, 18, 20, 21, 22, 21, 18, 15, 11, 8, 5, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            # [8, 9, 11, 13, 15, 16, 17, 19, 21, 23, 24, 24, 23, 21, 18, 16, 13, 10, 7, 5, 3, 2, 2, 2, 3, 4, 6, 7, 8, 9,10],
            # [4, 5, 6, 8, 10, 11, 13, 15, 17, 19, 21, 22, 21, 20, 18, 16, 14, 12, 10, 8, 6, 4, 3, 3, 4, 5, 6, 7, 8, 9,9],
            # [10, 11, 12, 13, 15, 17, 18, 19, 20, 21, 22, 22, 21, 20, 19, 18, 16, 14, 12, 11, 9, 7, 6, 5, 4, 3, 3, 4, 5,7, 8],
            # [6, 5, 5, 6, 8, 9, 11, 12, 13, 14, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6, 7, 8, 8],
            # [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 2, 3, 4, 5, 6, 7, 7],
            # [9, 8, 8, 9, 10, 11, 12, 13, 14, 15, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 3, 4, 5, 6, 7, 8, 9, 9],
            # [7, 6, 5, 4, 3, 3, 4, 6, 8, 10, 11, 12, 11, 10, 8, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            # [8, 7, 6, 5, 4, 3, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            # [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5, 6, 7, 8, 9, 9]
        ])
    for band in range(16):
        div = numpy.sum(F[band][:])
        for i in range(31):
            F[band][i] = F[band][i] / div
    return F



def create_F_31_2_1():
    F = numpy.array(
        [[2.0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
         [1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 11, 16, 19, 21, 20, 18, 16, 14, 11, 7, 5, 3, 2, 2, 1, 1, 2, 2, 2, 2, 2],
         [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16, 9, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    F=numpy.sum(F,axis=0,keepdims=True)
    for band in range(1):
        div = numpy.sum(F[band][:])
        for i in range(31):
            F[band][i] = F[band][i] / div
    return F


class MakeSimulateDatasetforDemosaic(Dataset):
    def __init__(self, args, type="train"):
        cache_path = os.path.join(args.cache_path, type + "_cache.pkl")
        self.train_size = args.train_size
        if not os.path.exists(cache_path):
            self.mosaic, self.pan, self.GT = [], [], []
            base_path = os.path.join(args.data_path, args.dataset, type)
            print("Cache file not found. Generate it from: ", base_path)
            hrms_imgs = os.listdir(base_path)

            if type == "train":
                numpy.random.seed(42)
            elif type == "test":
                numpy.random.seed(22)
            for hrms_name in tqdm.tqdm(hrms_imgs):
                if args.dataset == "CAVE":
                    hrms = scio.loadmat(os.path.join(base_path, hrms_name))["b"].astype(numpy.float32)
                elif args.dataset == "ICVL":
                    hrms = h5py.File(os.path.join(base_path, hrms_name))["rad"][:]
                    hrms = numpy.rot90(hrms.transpose(2, 1, 0))
                    hrms /= hrms.max((0, 1))

                elif args.dataset == "Kaist":
                    exr_file = OpenEXR.InputFile(os.path.join(base_path, hrms_name))
                    header = exr_file.header()
                    dw = header['dataWindow']
                    width = dw.max.x - dw.min.x + 1
                    height = dw.max.y - dw.min.y + 1
                    wavelengths = range(420, 721, 10)  # 420-720nm，共31个波段
                    hrms = numpy.zeros((height, width, 31), dtype=numpy.float32)
                    for i, wvl in enumerate(wavelengths):
                        channel_name = f'w{wvl}nm'
                        hrms[:, :, i] = numpy.frombuffer(exr_file.channel(channel_name), dtype=numpy.int16).reshape(height, width)
                    hrms /= hrms.max((0, 1))

                hrms = hrms[:hrms.shape[0]//(args.msfa_size)*(args.msfa_size),
                                        :hrms.shape[1]//(args.msfa_size)*(args.msfa_size),
                                        0:].astype(numpy.float32)
                MSFA = numpy.array([[0, 1, 2, 3],
                                    [4, 5, 6, 7],
                                    [8, 9, 10, 11],
                                    [12, 13, 14, 15]])
                
                spe_res = create_F_31_2_16()    #
                mix = numpy.tensordot(hrms, spe_res, axes=([2], [1]))
                mosaic = MSFA_filter(mix, MSFA)
                # mosaic = torch.nn.functional.conv2d(mix, MSFA, stride=MSFA.shape[-1], padding=0, groups=mix.shape[1])


                spe_res1 = create_F_31_2_1()
                pan = numpy.tensordot(hrms,spe_res1,axes=([2], [1]))


                if type == "train":
                    mosaic_patches = crop_to_patch(mosaic, args.train_size//4, args.stride//4)
                    pan_patches = crop_to_patch(pan, args.train_size, args.stride)
                    GT_patches = crop_to_patch(hrms, args.train_size, args.stride)
                    
                    self.mosaic += mosaic_patches
                    self.pan += pan_patches
                    self.GT += GT_patches
                   
                    
                elif type == "test":
                    self.mosaic.append(mosaic)
                    self.pan.append(pan)
                    self.GT.append(hrms)
                

            with open(cache_path, "wb") as f:
                pickle.dump([self.mosaic, self.pan,self.GT], f)

        print("Load data from cache file: ", cache_path)
        with open(cache_path, "rb") as f:
            self.mosaic, self.pan,self.GT = pickle.load(f)

    def __len__(self):
        return len(self.mosaic)

    def __getitem__(self, index):
        
            mosaic = torch.from_numpy(self.mosaic[index].astype(numpy.float32))
            mosaic = mosaic.permute(2, 0, 1)
            pan = torch.from_numpy(self.pan[index].astype(numpy.float32))
            pan = pan.permute(2, 0, 1)
            GT = torch.from_numpy(self.GT[index].astype(numpy.float32))
            GT = GT.permute(2, 0, 1)

            return mosaic, pan, GT