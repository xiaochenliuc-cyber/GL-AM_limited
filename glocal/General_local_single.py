import torch, cv2, os, sys, numpy as np, matplotlib.pyplot as plt
from torch import nn

from utils_common import  grad_abs_norm_2d ,gradient ,grad_abs_norm, \
    attribution_objective_our,attr_grad_our,attribution_objective_iteration,attr_grad_iteration
from new_utils_global import setting
'''Settings'''
attr_index = "global" # local or global
w = 16  # The x coordinate of your select patch, 125 as an example
h = 0  # The y coordinate of your select patch, 160 as an example
window_size = 16# Define windoes_size of D





def general_local_single(model, initial_data, xxxx, yyyy, window_size, model_layer_to_input_grad,image_name, save_path):

    jjjj = xxxx

    iiii = yyyy
    delta = window_size
    output_layer = []
    layers = []
    num = 0

    for layer in model.children():
        if num == 0:
            output = layer(initial_data)
            output_layer.append(output)
            layers.append(layer)
            num = num + 1
            print(num)

        else:
            output = layer(output)
            output_layer.append(output)
            layers.append(layer)
            num = num + 1
            print(num)

    ''' Part 1  ---------------------------------------- gradient between each layer's feature map and input, also accumulation'''

    layer_num = 0
    output = initial_data




    grad_layer_mean = np.zeros((len(layers),3,64,64))
    for layer in model.children():
        if layer_num == 0 :

            attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                             window_size=delta,flag = False)

            output.requires_grad_(True)
            output = layer(output)
            target = attr_objective(output)
            target.backward(retain_graph=True)

            grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()
            #
            # grad_new = initial_data.grad.numpy()

            if np.any(np.isnan(grad_new)):
                grad_new[np.isnan(grad_new)] = 0.0

            model_layer_to_input_grad.append(grad_new)
            grad_layer_mean[layer_num] = grad_new
            layer_num = layer_num + 1
            grad_new = None
            # print(num)
        elif layer_num !=0 and layer(output).shape[-1] == initial_data.shape[-1]:
            attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii, window_size=delta,flag = False)

            if isinstance(layer, nn.LeakyReLU) and layer.inplace:
                layer = nn.LeakyReLU(inplace=False)
                output.requires_grad_(True)
                output_temp = layer(output)


                target = attr_objective(output_temp)

                grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()
                # grad_new = output.grad.numpy()
                if np.any(np.isnan(grad_new)):
                    grad_new[np.isnan(grad_new)] = 0.0
                output = output_temp
                model_layer_to_input_grad.append(grad_new)
                num = num + 1
                print(num)

            else:

                output.requires_grad_(True)
                output_temp = layer(output)
                target = attr_objective(output_temp)
                grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()
                # grad_new = output.grad.numpy()
                if np.any(np.isnan(grad_new)):
                    grad_new[np.isnan(grad_new)] = 0.0
                output = output_temp
                model_layer_to_input_grad.append(grad_new)
                num = num + 1
                print(num)
        elif layer_num !=0 and layer(output).shape[-1] != initial_data.shape[-1]:
            # print('tttttttttttt')
            flag = True


            attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii, window_size=delta,flag = flag)

            output.requires_grad_(True)
            output_temp = layer(output)
            target = attr_objective(output_temp)

            grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()
            # grad_new = output.grad.numpy()
            if np.any(np.isnan(grad_new)):
                grad_new[np.isnan(grad_new)] = 0.0
            output = output_temp
            model_layer_to_input_grad.append(grad_new)
            grad_layer_mean[layer_num] = grad_new
            layer_num = layer_num+1

    return output_layer, model_layer_to_input_grad









