import torch
import numpy as np
from utils_common import grad_abs_norm_2d ,attribution_objective_our,attr_grad_our,\
    attribution_objective_target,attr_grad_target

def grad_calculate(output,layer,carn_output_list,attr_objective,initial_data,carn_layer_to_input_grad):
       output.requires_grad_(True)
       output_a = layer(output)
       carn_output_list.append(output_a[0])
       target = attr_objective(output_a)
       target.backward(retain_graph=True)
       # grad_new = output.grad.numpy()
       grad_new = torch.autograd.grad(target, output, retain_graph=True)[0].numpy()

       if np.any(np.isnan(grad_new)):
           grad_new[np.isnan(grad_new)] = 0.0
       carn_layer_to_input_grad.append(grad_new)

       return carn_output_list, carn_layer_to_input_grad,output_a

       # output.requires_grad_(True)
       # output = layer(output)
       # carn_output_list.append(output[0])
       # target = attr_objective(output)
       # target.backward(retain_graph=True)
       # grad_new = initial_data.grad.numpy()
       # if np.any(np.isnan(grad_new)):
       #     grad_new[np.isnan(grad_new)] = 0.0
       #
       # carn_layer_to_input_grad.append(grad_new)
       # return carn_output_list, carn_layer_to_input_grad,output

def carn_sb(model_name, attr_index, model,initial_data,w,h,window_size,carn_layer_to_input_grad):


    output = initial_data
    carn_output_list = []

    if model_name == "CARN@Base":

        attr_objective = attribution_objective_our(attr_grad_our)

        ''' 1  '''
        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.sub_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.entry, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        c0 = o0 = output



        ''' 2 '''
        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.b1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        c1 = torch.cat([c0, output], dim=1)

        output = c1

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.c1, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)



        ''' 3 '''
        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.b2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        c2 = torch.cat([c1, output], dim=1)

        output = c2

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.c2, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)



        ''' 4 '''
        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.b3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        c3 = torch.cat([c2, output], dim=1)

        output = c3

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.c3, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)


        ''' 5 '''

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.upsample, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)

        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.exit, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)



        carn_output_list, carn_layer_to_input_grad,output =\
            grad_calculate(output, model.add_mean, carn_output_list, attr_objective, initial_data, carn_layer_to_input_grad)






        return carn_output_list,carn_layer_to_input_grad

