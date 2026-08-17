import torch
import numpy as np
from torch import nn
from utils_common import  attribution_objective_our,attr_grad_our,attribution_objective_target,attr_grad_target

def re_residual(xx):
    return xx

def san_grad(output,attr_objective,initial_data):

    target = attr_objective(output)
    target.backward(retain_graph=True)
    # grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
    grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()

    # grad_new = initial_data.grad.numpy()
    if np.any(np.isnan(grad_new)):
        grad_new[np.isnan(grad_new)] = 0.0

    return grad_new

def model_RG(model,initial_data, attr_objective,output, residual, san_output_list, san_layer_to_input_grad,num):
    for i, l in enumerate(model.RG):
        output.requires_grad_(True)
        output_temp = l(output) + nn.Parameter(torch.zeros(1)) * residual
        target = attr_objective(output_temp)
        grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
        # grad_new = output.grad.numpy()
        if np.any(np.isnan(grad_new)):
            grad_new[np.isnan(grad_new)] = 0.0
        output = output_temp
        output_clone = output
        san_output_list.append(output_clone[0])
        san_layer_to_input_grad.append(grad_new)
        print("第{}层".format(num))
        num = num + 1
    return san_output_list, san_layer_to_input_grad,output_clone


def res_x(res, x):
    return res + x



def san_sb(model_name, attr_index, model,initial_data,w,h,window_size,san_layer_to_input_grad):

    layers = [model.sub_mean, model.head, model.non_local, re_residual, model.RG, model.non_local, res_x, model.tail, model.add_mean]
    output = initial_data
    san_output_list = []
    num = 0
    if model_name == "SAN@Base":
        if attr_index == "local":
            attr_objective = attribution_objective_target(attr_grad_target, h, w, window_size=window_size)
        else:
            attr_objective = attribution_objective_our(attr_grad_our)

        for layer in layers:
            if len(san_output_list) == 0:
                print("san_output_list的长度",len(san_output_list))
                print("san_layer_to_input_grad",len(san_layer_to_input_grad))

                # 1st layer
                output.requires_grad_(True)
                output = layer(output)
                output_clone =output
                san_output_list.append(output_clone[0])
                grad_new = san_grad(output,attr_objective,initial_data)
                san_layer_to_input_grad.append(grad_new)
                print("第{}层".format(num))
                num = num+1
            # 2nd layer
            elif len(san_output_list) !=0 and  san_output_list[-1].shape[-1] == initial_data.shape[-1]:
                print()
                print("san_output_list的长度",len(san_output_list))
                print("san_layer_to_input_grad",len(san_layer_to_input_grad))
                if isinstance(layer, nn.ModuleList):
                    san_output_list, san_layer_to_input_grad,last_output= model_RG(model,initial_data,attr_objective,output, san_output_list[3], san_output_list, san_layer_to_input_grad,num)
                    output = last_output
                elif len(san_output_list) == 3:

                    san_output_list.append(san_output_list[-1])
                elif len(san_output_list) == 25:
                    san_output_list.append(layer(san_output_list[-1],san_output_list[3]))
                else:
                    output.requires_grad_(True)
                    output = layer(output)
                    output_clone = output
                    san_output_list.append(output_clone[0])
                    grad_new = san_grad(output,attr_objective,initial_data)
                    san_layer_to_input_grad.append(grad_new)
                    print("第{}层".format(num))
                    num = num + 1
                    print()
            elif len(san_output_list) !=0 and  san_output_list[-1].shape[-1] != initial_data.shape[-1]:
                print("san_output_list的长度",len(san_output_list))
                print("san_layer_to_input_grad",len(san_layer_to_input_grad))
                h = h * 4
                w = w * 4
                window_size = window_size * 4
                if attr_index == "local":
                    attr_objective = attribution_objective_target(attr_grad_target, h, w, window_size=window_size)
                else:
                    attr_objective = attribution_objective_our(attr_grad_our)

                if isinstance(layer, nn.ModuleList):
                    san_output_list, san_layer_to_input_grad = layer(output, san_output_list[3], san_output_list, san_layer_to_input_grad)

                    output = san_output_list[-1]
                elif len(san_output_list) == 3:
                    print("111111")

                    san_output_list.append(san_output_list[-1])
                    print("第{}层".format(num))
                    num = num + 1
                elif len(san_output_list) == 25:
                    print("2222")

                    san_output_list.append(layer(san_output_list[-1],san_output_list[3]))
                    print("第{}层".format(num))
                    num = num + 1
                else:
                    print("3333")
                    output.requires_grad_(True)
                    output = layer(output)
                    output_clone = output
                    san_output_list.append(output_clone[0])
                    grad_new = san_grad(output,attr_objective,initial_data)
                    san_layer_to_input_grad.append(grad_new)
                    print("第{}层".format(num))
                    num = num + 1
                print()
    # for i in range(len(san_layer_to_input_grad)):
    #     san_layer_to_input_grad[i] = san_layer_to_input_grad[i][0].mean(axis=0)
    del san_output_list[25]
    del san_output_list[3]
    return san_output_list, san_layer_to_input_grad


