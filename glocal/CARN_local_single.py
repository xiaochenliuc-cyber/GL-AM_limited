import torch
import numpy as np
from utils_common import  grad_abs_norm_2d, \
    attribution_objective_target,attr_grad_target,attribution_objective_iteration,attr_grad_iteration


def grad_calculate(output, layer, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad):
    flag = False
    flag_a = output
    output.requires_grad_(True)
    output = layer(output)
    carn_output_list.append(output[0].mean(axis=0))  # 输出
    target = attr_objective(output)
    target.backward(retain_graph=True)
    grad_new = torch.autograd.grad(target, initial_data, retain_graph=True)[0].numpy()

    if np.any(np.isnan(grad_new)):
        grad_new[np.isnan(grad_new)] = 0.0
    carn_layer_to_input_grad.append(grad_new)
    # print("output.shape",output.shape)
    if flag_a.shape[-1] != initial_data.shape[-1]:
        flag = True

    return carn_output_list, carn_layer_to_input_grad, output, flag




def carn_sb( model,initial_data,w,h,window_size,carn_layer_to_input_grad,image_name, save_path):
    # xxxx=w yyyy=h

    output = initial_data
    carn_output_list = []


    attr_objective = attribution_objective_target(attr_grad_target, h, w, window_size=window_size)




    ''' 1  '''
    carn_output_list, carn_layer_to_input_grad, output, flag =\
        grad_calculate(output, model.sub_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 2  '''
    carn_output_list, carn_layer_to_input_grad,output, flag =\
        grad_calculate(output, model.entry, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 3  '''
    c0 = o0 = output

    ''' 4 '''
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.b1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 5 '''
    c1 = torch.cat([c0, output], dim=1)

    output = c1

    ''' 6 '''
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.c1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)
    ''' 7 '''
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.b2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)
    ''' 8 '''
    c2 = torch.cat([c1, output], dim=1)
    output = c2
    ''' 9 '''
    carn_output_list, carn_layer_to_input_grad,output, flag =\
        grad_calculate(output, model.c2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)
    ''' 10 '''
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.b3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)
    ''' 11 '''
    c3 = torch.cat([c2, output], dim=1)
    output = c3

    ''' 12 '''
    carn_output_list, carn_layer_to_input_grad,output, flag =\
        grad_calculate(output, model.c3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)



    ''' 13 '''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, h, w, window_size=window_size, flag=True)

    carn_output_list, carn_layer_to_input_grad,output, flag =\
        grad_calculate(output, model.upsample, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


    ''' 14 '''
    attr_objective = attribution_objective_iteration(attr_grad_iteration,h, w,
                                                     window_size=window_size, flag=True)
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.exit, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 15 '''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, h, w,
                                                     window_size=window_size, flag=True)
    carn_output_list, carn_layer_to_input_grad,output , flag=\
        grad_calculate(output, model.add_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


    return carn_output_list,carn_layer_to_input_grad

# def carn_sb( model,initial_data,w,h,window_size,carn_layer_to_input_grad,image_name, save_path):

def carn_iteration(model, initial_data, jjjj, iiii, window_size,carn_layer_to_input_grad,image_name, save_path):

    '''  计算 第i块，的每一层'''
    output = initial_data
    carn_output_list = []

    ''' 1  '''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                     window_size=window_size, flag=False)
    carn_output_list, carn_layer_to_input_grad,output ,flag=\
        grad_calculate(output, model.sub_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 2 '''

    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.entry, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 3  '''

    c0 = o0 = output

    ''' 4 '''
    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.b1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 5 '''

    c1 = torch.cat([c0, output], dim=1)

    output = c1

    ''' 6 '''

    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.c1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


    ''' 7 '''
    carn_output_list, carn_layer_to_input_grad,output ,flag=\
        grad_calculate(output, model.b2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 8'''
    c2 = torch.cat([c1, output], dim=1)

    output = c2

    ''' 9 '''

    carn_output_list, carn_layer_to_input_grad,output ,flag=\
        grad_calculate(output, model.c2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)



    ''' 10 '''
    carn_output_list, carn_layer_to_input_grad,output ,flag=\
        grad_calculate(output, model.b3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 11 '''
    c3 = torch.cat([c2, output], dim=1)
    output = c3


    ''' 12   inpu 64   out 256'''
    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.c3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

    ''' 13  ture'''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                     window_size=window_size, flag=True)

    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.upsample, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


    '''14 ture'''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                     window_size=window_size, flag=True)

    carn_output_list, carn_layer_to_input_grad,output ,flag=\
        grad_calculate(output, model.exit, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


    '''15 true'''
    attr_objective = attribution_objective_iteration(attr_grad_iteration, jjjj, iiii,
                                                     window_size=window_size, flag=True)
    carn_output_list, carn_layer_to_input_grad,output,flag =\
        grad_calculate(output, model.add_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)





    return carn_output_list,carn_layer_to_input_grad