import torch
import numpy as np
from torch import nn
from utils_common import grad_abs_norm_2d, gradient, grad_abs_norm, \
    attribution_objective_our, attr_grad_our, \
    attribution_objective_target, attr_grad_target, attr_grad_iteration, attribution_objective_iteration
from SaliencyModel.utils import vis_saliency, vis_saliency_kde, click_select_position, grad_abs_norm, grad_norm, prepare_images, make_pil_grid, blend_input
from utils_local import analysis_kmeans_local,analysis_gmm_local,analysis_distance_local,layer_channel_weight,difference_weight,save_local_data

def re_residual(xx):
    return xx

def san_grad(output,attr_objective,initial_data):

    target = attr_objective(output)
    target.backward(retain_graph=True)
    grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()

    if np.any(np.isnan(grad_new)):
        grad_new[np.isnan(grad_new)] = 0.0

    return grad_new

def model_RG(model,initial_data, attr_objective,output, residual, san_output_list, san_layer_to_input_grad,num):
    for i, l in enumerate(model.RG):
        output.requires_grad_(True)
        output_temp = l(output) + nn.Parameter(torch.zeros(1)) * residual
        target = attr_objective(output_temp)
        grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()
        # grad_new = output.grad.numpy()
        if np.any(np.isnan(grad_new)):
            grad_new[np.isnan(grad_new)] = 0.0
        output = output_temp
        output_clone = output
        san_output_list.append(output_clone[0].mean(axis=0))
        san_layer_to_input_grad.append(grad_new)
        print("第{}层".format(num))
        num = num + 1
    return san_output_list, san_layer_to_input_grad,output_clone


def res_x(res, x):
    return res + x





def san_iteration(model, initial_data, jjjj, iiii, window_size, san_layer_to_input_grad,image_name, save_path):
    layers = [model.sub_mean, model.head, model.non_local, re_residual, model.RG, model.non_local, res_x, model.tail,
              model.add_mean]
    output = initial_data
    san_output_list = []
    num = 0

    attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                     window_size=window_size, flag=False)
    for layer in layers:
        if len(san_output_list) == 0:
            # print("san_output_list的长度", len(san_output_list))
            # print("san_layer_to_input_grad", len(san_layer_to_input_grad))

            # 1st layer
            output.requires_grad_(True)
            output = layer(output)
            output_clone = output
            san_output_list.append(output_clone[0].mean(axis=0))
            grad_new = san_grad(output, attr_objective, initial_data)
            san_layer_to_input_grad.append(grad_new)
            # print("第{}层".format(num))
            num = num + 1
        # 2nd layer
        elif len(san_output_list) != 0 and san_output_list[-1].shape[-1] == initial_data.shape[-1]:
            # print()
            # print("san_output_list的长度", len(san_output_list))
            # print("san_layer_to_input_grad", len(san_layer_to_input_grad))
            if isinstance(layer, nn.ModuleList):
                san_output_list, san_layer_to_input_grad, last_output = model_RG(model, initial_data, attr_objective,
                                                                                 output, san_output_list[3],
                                                                                 san_output_list,
                                                                                 san_layer_to_input_grad, num)
                output = last_output
            elif len(san_output_list) == 3:

                san_output_list.append(san_output_list[-1])
            elif len(san_output_list) == 25:
                san_output_list.append(layer(san_output_list[-1], san_output_list[3]))
            else:
                output.requires_grad_(True)
                output = layer(output)
                output_clone = output
                san_output_list.append(output_clone[0].mean(axis=0))
                grad_new = san_grad(output, attr_objective, initial_data)
                san_layer_to_input_grad.append(grad_new)
                # print("第{}层".format(num))
                num = num + 1
                print()
        elif len(san_output_list) != 0 and san_output_list[-1].shape[-1] != initial_data.shape[-1]:
            # print("san_output_list的长度", len(san_output_list))
            # print("san_layer_to_input_grad", len(san_layer_to_input_grad))
            flag =True
            attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii, window_size=window_size,
                                                             flag=flag)

            if isinstance(layer, nn.ModuleList):
                san_output_list, san_layer_to_input_grad = layer(output, san_output_list[3], san_output_list,
                                                                 san_layer_to_input_grad)

                output = san_output_list[-1]
            elif len(san_output_list) == 3:
                san_output_list.append(san_output_list[-1])
                num = num + 1
            elif len(san_output_list) == 25:

                san_output_list.append(layer(san_output_list[-1], san_output_list[3]))
                num = num + 1
            else:
                output.requires_grad_(True)
                output = layer(output)
                output_clone = output
                san_output_list.append(output_clone[0].mean(axis=0))
                grad_new = san_grad(output, attr_objective, initial_data)
                san_layer_to_input_grad.append(grad_new)
                # print("第{}层".format(num))
                num = num + 1
        print()

    # for i in range(len(san_layer_to_input_grad)):
    #     temp_1111 = grad_abs_norm(san_layer_to_input_grad[i][0])
    #     temp_1111 = vis_saliency(temp_1111)
    #     temp_1111.save("layer_{}.png".format(i))
    print()
    #
    # for i in range(len(san_layer_to_input_grad)):
    #     san_layer_to_input_grad[i] = san_layer_to_input_grad[i]

    return san_output_list, san_layer_to_input_grad