import torch, cv2, os, sys, numpy as np, matplotlib.pyplot as plt

import torch.nn as nn

from utils_common import \
    attribution_objective_our, attr_grad_our, \
    attribution_objective_target, attr_grad_target
def getLayers(model):
    """
    get each layer's name and its module
    :param model:
    :return: each layer's name and its module
    """
    layers = []

    def unfoldLayer(model):
        """
        unfold each layer
        :param model: the given model or a single layer
        :param root: root name
        :return:
        """

        # get all layers of the model
        layer_list = list(model.named_children())
        for item in layer_list:
            module = item[1]
            sublayer = list(module.named_children())
            sublayer_num = len(sublayer)

            # if current layer contains sublayers, add current layer name on its sublayers
            if sublayer_num == 0:
                layers.append(module)
            # if current layer contains sublayers, unfold them
            elif isinstance(module, torch.nn.Module):
                unfoldLayer(module)

    unfoldLayer(model)
    return layers
def general_global(model_name, attr_index, model, initial_data, w, h, window_size,
                                                 grad_layer_to_input_new):
    output_list = []
    output_layer = []
    layers = []
    num = 0
    print(model)
    # model11111 = getLayers(model)

    # output = initial_data
    num = 0
    # for layer in model11111:
    #         print(num)
    #         num = num +1
    #         attr_objective = attribution_objective_our(attr_grad_our)
    #         output.requires_grad_(True)
    #         output = layer(output)
    #         output_list.append(output[0])
    #         target = attr_objective(output)
    #         target.backward(retain_graph=True)
    #         grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
    #         grad_layer_to_input_new.append(grad_new)







    print()
    num = 0
    output = initial_data
    for layer in model.children():
        if num == 0:

            attr_objective = attribution_objective_our(attr_grad_our)

            output.requires_grad_(True)
            output = layer(output)
            output_list.append(output[0])
            target = attr_objective(output)
            target.backward(retain_graph=True)
            grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
            if np.any(np.isnan(grad_new)):
                grad_new[np.isnan(grad_new)] = 0.0

            grad_layer_to_input_new.append(grad_new)
            num = num + 1
            print(num)
        elif num != 0 and layer(output).shape[-1] == initial_data.shape[-1]:
            if attr_index == "local":
                attr_objective = attribution_objective_target(attr_grad_target, h, w, window_size=window_size)
            else:
                attr_objective = attribution_objective_our(attr_grad_our)

            if isinstance(layer, nn.LeakyReLU) and layer.inplace:
                layer = nn.LeakyReLU(inplace=False)
                output.requires_grad_(True)
                output_temp = layer(output)

                output_list.append(output_temp[0])

                target = attr_objective(output_temp)

                grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
                # grad_new = output.grad.numpy()
                if np.any(np.isnan(grad_new)):
                    grad_new[np.isnan(grad_new)] = 0.0
                output = output_temp
                grad_layer_to_input_new.append(grad_new)
                num = num + 1
                print(num)

            else:

                output.requires_grad_(True)
                output_temp = layer(output)
                output_list.append(output_temp[0])

                target = attr_objective(output_temp)

                grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
                # grad_new = output.grad.numpy()
                if np.any(np.isnan(grad_new)):
                    grad_new[np.isnan(grad_new)] = 0.0
                output = output_temp
                grad_layer_to_input_new.append(grad_new)
                num = num + 1
                print(num)
        elif num != 0 and layer(output).shape[-1] != initial_data.shape[-1]:
            h = h * 4
            w = w * 4
            window_size = window_size * 4

            attr_objective = attribution_objective_our(attr_grad_our)
            output.requires_grad_(True)
            output_temp = layer(output)
            output_list.append(output_temp[0])

            target = attr_objective(output_temp)

            grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()
            # grad_new = output.grad.numpy()
            if np.any(np.isnan(grad_new)):
                grad_new[np.isnan(grad_new)] = 0.0
            output = output_temp
            grad_layer_to_input_new.append(grad_new)

    return output_list, grad_layer_to_input_new