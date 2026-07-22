import argparse
import torch.nn as nn
import torch
from flops_counter import add_flops_counting_methods, flops_to_string, get_model_parameters_number

def get_param_and_flops_of_each_layer(net, net_name, params, flops, memory):
    keys = list(net._modules.keys())
    if keys == []:
        if isinstance(net, torch.nn.Conv2d) or isinstance(net, torch.nn.ReLU) \
        or isinstance(net, torch.nn.PReLU) or isinstance(net, torch.nn.ELU) \
        or isinstance(net, torch.nn.LeakyReLU) or isinstance(net, torch.nn.ReLU6) \
        or isinstance(net, torch.nn.Linear) or isinstance(net, torch.nn.MaxPool2d) \
        or isinstance(net, torch.nn.AvgPool2d) or isinstance(net, torch.nn.BatchNorm2d) \
        or isinstance(net, torch.nn.Upsample) or isinstance(net, torch.nn.ConvTranspose2d):
            params_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
            param_this_layer = str(params_num)
            if params_num // 10 ** 6 > 0:
                param_this_layer = str(round(params_num / 10 ** 6, 2)) + 'M'
            elif params_num // 10 ** 3:
                param_this_layer = str(round(params_num / 10 ** 3, 2)) + 'k'
            kernel_size = str(tuple(net.weight.shape[-2:])) if hasattr(net, 'weight') else ''
            stride = str(net.stride) if hasattr(net, 'stride') else ''
            input_shape = str(tuple(net.input_shape)) if hasattr(net, 'input_shape') else ''
            output_shape = str(tuple(net.output_shape)) if hasattr(net, 'output_shape') else ''
            module_type = str(type(net)).split('.')[-1][:-2]
            mem = str(net.__mem__ // 1e6) + "MB" if hasattr(net, '__mem__') else ''
            print('{:<50}{:<20}{:<30}{:<25}{:<15}{:<10}{:<10}{:<10}{:<10}'.format(net_name, module_type, input_shape,
                                                                                  output_shape, kernel_size, stride,
                                                                                  param_this_layer,
                                                                                  flops_to_string(net.__flops__), mem))
            params.append(params_num)
            flops.append(net.__flops__)
            memory.append(net.__mem__)
    else:
        for key in keys:
            get_param_and_flops_of_each_layer(net._modules[key],
                                              net_name=net_name + '.' + key,
                                              params=params,
                                              flops=flops,
                                              memory=memory)
def input_matrix_wpn(inH, inW, msfa_size):

    h_offset_coord = torch.zeros(inH, inW, 1)
    w_offset_coord = torch.zeros(inH, inW, 1)
    for i in range(0,msfa_size):
        h_offset_coord[i::msfa_size, :, 0] = (i+1)/msfa_size
        w_offset_coord[:, i::msfa_size, 0] = (i+1)/msfa_size

    pos_mat = torch.cat((h_offset_coord, w_offset_coord), 2)
    pos_mat = pos_mat.contiguous().view(1, -1, 2)
    return pos_mat

# for LSAN
if __name__ == '__main__':
    from model import Mpattern_opt
    import time, copy
    parser = argparse.ArgumentParser(description='')
    args = parser.parse_args()
    args.num_bands = 16
    args.msfa_size = 4
    net = Mpattern_opt(args).cuda()
    print(net)
    batch_size = 1

    mosaic = torch.FloatTensor(batch_size, 1, 1020, 1104).cuda()

    model = add_flops_counting_methods(net)
    model.eval().start_flops_count()
    t = time.time()
    with torch.no_grad():
        scale_coord_map = input_matrix_wpn(mosaic.shape[2], mosaic.shape[3], args.msfa_size).to(mosaic.device)
        lrms_mosaic_up = torch.zeros(mosaic.shape[0], args.msfa_size*args.msfa_size, mosaic.shape[2], mosaic.shape[3]).to(mosaic.device)
        for i in range(args.msfa_size):
            for j in range(args.msfa_size):
                lrms_mosaic_up[:, i*args.msfa_size+j, i::args.msfa_size, j::args.msfa_size] = copy.deepcopy(mosaic[:, 0, i::args.msfa_size, j::args.msfa_size].detach())
        demosaic_first = net([lrms_mosaic_up, mosaic], scale_coord_map)
    params, flops, memory = [], [], []
    print(
        '{:<50}{:<20}{:<30}{:<25}{:<15}{:<10}{:<10}{:<10}{:<10}'.format('module', 'type', 'input_shape', 'output_shape',
                                                                        'kernel', 'stride', 'params', 'flops', 'mem'))
    get_param_and_flops_of_each_layer(model, '', params, flops, memory)
    total_params, total_flops, total_mem = 0, 0, 0
    for param in params:
        total_params += param
    if total_params // 10 ** 6 > 0:
        total_params = str(round(total_params / 10 ** 6, 2)) + 'M'
    elif total_params // 10 ** 3:
        total_params = str(round(total_params / 10 ** 3, 2)) + 'k'
    total_params = str(total_params)
    for flop in flops:
        total_flops += flop
    for mem in memory:
        total_mem += mem
    print('Flops:  {}'.format(flops_to_string(total_flops / batch_size)))
    print('Params: {}'.format(total_params))
    print('Memory usage: {} GB'.format(total_mem / batch_size / 1e9))
    with torch.no_grad():
        scale_coord_map = input_matrix_wpn(mosaic.shape[2], mosaic.shape[3], args.msfa_size).to(mosaic.device)
        lrms_mosaic_up = torch.zeros(mosaic.shape[0], args.msfa_size*args.msfa_size, mosaic.shape[2], mosaic.shape[3]).to(mosaic.device)
        for i in range(args.msfa_size):
            for j in range(args.msfa_size):
                lrms_mosaic_up[:, i*args.msfa_size+j, i::args.msfa_size, j::args.msfa_size] = copy.deepcopy(mosaic[:, 0, i::args.msfa_size, j::args.msfa_size].detach())
        t = time.time()
        demosaic_first = net([lrms_mosaic_up, mosaic], scale_coord_map)
        infer_time = time.time() - t
    print('Infer time: {}s'.format(infer_time / batch_size))

# # for PanGAN
# if __name__ == '__main__':
#     from model import Generator
#     import time, copy
#     parser = argparse.ArgumentParser(description='')
#     args = parser.parse_args()
#     args.num_bands = 16
#     args.spatial_ratio = 2
#     net = Generator(args).cuda()
#     print(net)
#     batch_size = 1

#     pan, lrms = torch.FloatTensor(batch_size, 1, 2040, 2208).cuda(), torch.FloatTensor(batch_size, 16, 1020, 1104).cuda()

#     model = add_flops_counting_methods(net)
#     model.eval().start_flops_count()
#     t = time.time()
#     with torch.no_grad():
#         hrms = net(lrms, pan)
#     params, flops, memory = [], [], []
#     print(
#         '{:<50}{:<20}{:<30}{:<25}{:<15}{:<10}{:<10}{:<10}{:<10}'.format('module', 'type', 'input_shape', 'output_shape',
#                                                                         'kernel', 'stride', 'params', 'flops', 'mem'))
#     get_param_and_flops_of_each_layer(model, '', params, flops, memory)
#     total_params, total_flops, total_mem = 0, 0, 0
#     for param in params:
#         total_params += param
#     if total_params // 10 ** 6 > 0:
#         total_params = str(round(total_params / 10 ** 6, 2)) + 'M'
#     elif total_params // 10 ** 3:
#         total_params = str(round(total_params / 10 ** 3, 2)) + 'k'
#     total_params = str(total_params)
#     for flop in flops:
#         total_flops += flop
#     for mem in memory:
#         total_mem += mem
#     print('Flops:  {}'.format(flops_to_string(total_flops / batch_size)))
#     print('Params: {}'.format(total_params))
#     print('Memory usage: {} GB'.format(total_mem / batch_size / 1e9))
#     t = time.time()
#     with torch.no_grad():
#         hrms = net(lrms, pan)
#     infer_time = time.time() - t
#     print('Infer time: {}s'.format(infer_time / batch_size))