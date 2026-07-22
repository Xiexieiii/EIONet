import torch
import os
import numpy
import scipy.io as scio
import quality_index
import argparse
from tqdm.contrib import tzip
import tqdm
import utils
import h5py

def main(args):
    fused_path = os.path.join(args.data_path, "fused")
    gt_path = os.path.join(args.data_path, "gt")

    fused_names = [file for file in os.listdir(fused_path) if file in args.data_id]
    gt_names = [file for file in os.listdir(gt_path) if file in args.data_id]
    
    if fused_names == []:
        fused_names = os.listdir(fused_path)
        gt_names = os.listdir(gt_path)
        print("To be tested: ALL. ", fused_names)
    fused_names.sort()
    gt_names.sort()

    psnr_avg, ssim_avg, sam_avg, ergas_avg, cc_avg = 0, 0, 0, 0,0
    for fused_name, gt_name in tqdm.tqdm(tzip(fused_names, gt_names)):
        fused = scio.loadmat(os.path.join(fused_path, fused_name))["fused"]
        gt = scio.loadmat(os.path.join(gt_path, gt_name))["gt"]

        fused_tensor = torch.from_numpy(fused.astype(numpy.float32)).permute(2, 0, 1).unsqueeze(0)
        gt_tensor = torch.from_numpy(gt.astype(numpy.float32)).permute(2, 0, 1).unsqueeze(0)

        psnr_avg += quality_index.calc_psnr(gt_tensor, fused_tensor).item()
        ssim_avg += quality_index.calc_ssim(gt_tensor, fused_tensor).item()
        sam_avg += quality_index.calc_sam(gt_tensor, fused_tensor).item()
        ergas_avg += quality_index.calc_ergas(gt_tensor, fused_tensor).item()
        cc_avg += quality_index.calc_cc(gt_tensor, fused_tensor).item()
        

    psnr_avg /= len(fused_names)
    ssim_avg /= len(fused_names)
    sam_avg /= len(fused_names)
    ergas_avg /= len(fused_names)
    cc_avg /= len(fused_names)
    
    print("PSNR: ", psnr_avg,
            "SSIM: ", ssim_avg,
            "SAM: ", sam_avg,
            "ERGAS: ", ergas_avg,
            "CC:", cc_avg
            )
    return 
        
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--idx', type=int, default=1, help='Index to identify models.')
    parser.add_argument('--mosaic_save', action='store_true', default=False, help='Determine whether to generate mosaic data.')
    parser.add_argument('--pan_save', action='store_true', default=False, help='Determine whether to generate pan data.')
    parser.add_argument('--demosaic_save', action='store_true', default=False, help='Determine whether to generate demosaic data.')
    parser.add_argument('--gt_save', action='store_true', default=False, help='Determine whether to generate gt data. Effective only when in simulated dataset.')
    parser.add_argument('--spatial_ratio', type=int, default=2, help='Ratio of spatial resolutions between MS and PAN')
    parser.add_argument('--dataset', type=str, default="CAVE", help='Type of satellite data.')
    parser.add_argument('--num_bands', type=int, default=16, help='Number of bands of a MS image.')
    parser.add_argument('--msfa_size', type=int, default=4, help='Size of MSFA')
    parser.add_argument('--patch_size', type=int, default=16, help='Size of the patch when calculating QNR')
    parser.add_argument('--data_path', type=str, default="../DataSet/", help='Path of the dataset.')
    parser.add_argument('--data_id', type=str, default=[], nargs="+",
                        help='Index of which data to be tested. If empty, then all be selected.')

    args = parser.parse_args()
    main(args)