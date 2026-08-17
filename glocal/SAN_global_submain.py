import torch, cv2, os, sys, numpy as np, matplotlib.pyplot as plt
from new import analysis, analysis_kmeans,analysis_gmm
from SaliencyModel.utils import vis_saliency
from General_global import general_global
from CARN_global_single import carn_sb
from utils_common import grad_norm
from scipy import ndimage

from for_san_grad import san_sb
from new_utils_global import setting
from utils_local import layer_channel_weight,difference_weight_global,save_local_data
from utils_common import save_mid_results,grad_abs_norm_2d,\
    pil_to_cv2,cv2_to_pil,plot_final_with_input_global,gradient,layer_gradient_channel_weight_Global,grad_abs_norm,eval_SR,gini
from mscn_coef import calculate_mscn_coefficients
from sklearn.preprocessing import MinMaxScaler
# from optical.optical_flow_plot import optical_flow_plot

# 可视化不确定性
def plot_uncertainty(input_data, prediction_mean, prediction_std):
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # 输入数据
    axs[0].imshow(input_data.detach().numpy().squeeze().transpose(1,2,0), cmap='gray')
    axs[0].set_title('Input Data')
    axs[0].axis('off')

    # 预测均值
    axs[1].imshow(prediction_mean.squeeze().transpose(1,2,0), cmap='viridis')
    axs[1].set_title('Prediction Mean')
    axs[1].axis('off')

    # 预测标准差
    im = axs[2].imshow(prediction_std.squeeze().transpose(1,2,0), cmap='hot')
    axs[2].set_title('Prediction Uncertainty_results (Std)')
    axs[2].axis('off')

    # 添加颜色条
    cbar = fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)
    cbar.set_label('Standard Deviation')

    plt.show()




def predict_with_uncertainty(model, input_tensor, n_iter=10):
    model.train()  # Set the model to training mode to enable dropout
    predictions = []
    with torch.no_grad():
        for _ in range(n_iter):
            print('mcmc {}'.format(_))
            outputs = model(input_tensor)
            predictions.append(outputs.cpu().numpy())

    predictions = np.array(predictions)
    prediction_mean = np.mean(predictions, axis=0)
    prediction_std = np.std(predictions, axis=0)

    return prediction_mean, prediction_std

'''Settings'''
attr_index = "global"  # local or global


def post_p_weight(output_layer, grad_layer_to_input_new, IOR):
    '''Post processing 1:  对 output layer 的feature map 进行 grad-cam 思想计算该层每个通道的权重'''
    weight_list = layer_channel_weight(output_layer, IOR)
    weighted_maps_output = np.zeros((len(weight_list), 256, 256))
    weighted_maps_output_negative = np.zeros((len(weight_list), 256, 256))
    weighted_maps_output_negative_list = []
    for i in range(len(weight_list)):
        weighted_maps = output_layer[i].detach().numpy() * weight_list[i][:, np.newaxis, np.newaxis]
        # weighted_maps_arr[i] = weighted_maps
        if weighted_maps.shape[-1] != 256:
            factor = 4
            weighted_maps = ndimage.zoom(weighted_maps, (1, factor, factor), order=1)
        # weighted_maps_output[i] = weighted_maps.mean(axis=0)
        weighted_maps_output[i] = grad_abs_norm(weighted_maps)
        weighted_maps_output_negative_list.append(weighted_maps)
        weighted_maps_output_negative[i] = grad_norm(weighted_maps)

        # weighted_maps_arr  每一层输出的加权结果


    '''Post processing 2:  weighted_maps_grad * grad '''
    weight_list = layer_gradient_channel_weight_Global(grad_layer_to_input_new)
    print()
    gradient_arr = np.zeros((len(grad_layer_to_input_new), 256, 256))
    gradient_arr_negative = np.zeros((len(grad_layer_to_input_new), 256, 256))
    gradient_arr_negative_list = []


    for i in range(len(weight_list)):
        weighted_maps_grad = grad_layer_to_input_new[i][0] * weight_list[i][:, np.newaxis, np.newaxis]
        # weighted_maps_arr[i] = weighted_maps
        if weighted_maps_grad.shape[-1] != 256:
            factor = 4
            weighted_maps = ndimage.zoom(weighted_maps_grad, (1, factor, factor), order=1)
        # gradient_arr[i] = weighted_maps.mean(axis=0)
        gradient_arr[i] = grad_abs_norm(weighted_maps)
        gradient_arr_negative[i] = grad_norm(weighted_maps)
        gradient_arr_negative_list.append(weighted_maps)



    '''Post processing 3:  2 * 1  '''
    final = gradient_arr * weighted_maps_output
    final_negative = gradient_arr_negative * weighted_maps_output_negative
    return final,final_negative,weighted_maps_output_negative_list,gradient_arr_negative_list

# def weight_for_diff_acc(diff, acc,IOR):
#     '''Post processing 1:  对 output layer 的feature map 进行 grad-cam 思想计算该层每个通道的权重'''
#     weight_list = layer_channel_weight(diff, IOR)
#     weighted_maps_output = np.zeros((len(weight_list), 256, 256))
#     for i in range(len(weight_list)):
#         weighted_maps = output_layer[i].detach().numpy() * weight_list[i][:, np.newaxis, np.newaxis]
#         # weighted_maps_arr[i] = weighted_maps
#         if weighted_maps.shape[-1] != 256:
#             factor = 4
#             weighted_maps = ndimage.zoom(weighted_maps, (1, factor, factor), order=1)
#         # weighted_maps_output[i] = weighted_maps.mean(axis=0)
#         weighted_maps_output[i] = grad_abs_norm(weighted_maps)
#
#         # weighted_maps_arr  每一层输出的加权结果
#
#
#     '''Post processing 2:  weighted_maps_grad * grad '''
#     weight_list = layer_gradient_channel_weight_Global(grad_layer_to_input_new)
#     print()
#     gradient_arr = np.zeros((len(grad_layer_to_input_new), 256, 256))
#     for i in range(len(weight_list)):
#         weighted_maps_grad = grad_layer_to_input_new[i][0] * weight_list[i][:, np.newaxis, np.newaxis]
#         # weighted_maps_arr[i] = weighted_maps
#         if weighted_maps_grad.shape[-1] != 256:
#             factor = 4
#             weighted_maps = ndimage.zoom(weighted_maps_grad, (1, factor, factor), order=1)
#         # gradient_arr[i] = weighted_maps.mean(axis=0)
#         gradient_arr[i] = grad_abs_norm(weighted_maps)
#
#
#
#     '''Post processing 3:  2 * 1  '''
#     final = gradient_arr * weighted_maps_output
#     return final



''' ***************************************     Step 1: 
                                                Load model 
                                                Load data
                                                Calculate the error (super resolution neurel nerwork): residual 
                                                output of each layer: output_layer
                                                ***************************************'''

########### load model
'''In this demo, the avaiable SR networks include:
    'RCAN  bingo',
    'CARN'    no and now is fine, on 20th Nov,
    'RRDBNet' bingo,
    'RNAN'  bingo, 
    'SAN'    no and now is fine, on 20th Nov
    '''


def SAN_global(args):
    w = args.start_w  # The x coordinate of your select patch, 125 as an example
    h = args.start_h  # The y coordinate of your select patch, 160 as an example
    window_size = args.window_size  # Define windoes_size of D
    IOR = args.IOR
    model_name = args.model_name

    image_path = args.image_path

    image_name = image_path.split("/")[-1].split(".")[0]

    save_path = args.save_path + "/{}/global".format(model_name.split("@")[0])

    model, img_lr, img_hr, residual_model_3, initial_data, output_hr, original = setting(model_name, image_path)

    san_layer_to_input_grad = []

    san_output_list, san_layer_to_input_grad = san_sb(model_name, attr_index, model, initial_data, w, h, window_size,
                                                      san_layer_to_input_grad)

    output_layer = san_output_list

    final,final_negative,weighted_maps_output_negative_list,gradient_arr_negative_list = post_p_weight(output_layer, san_layer_to_input_grad, IOR)


    os.makedirs(os.path.join(args.save_path, 'data_3'), exist_ok=True)
    np.save(os.path.join(args.save_path, 'data_3/{}_neg.npy'.format(model_name.split('@')[0])), final_negative)


    diff_wight,diff_wight_negative = difference_weight_global(final)

    acc_pil = vis_saliency(grad_abs_norm_2d(final.mean(axis=0)), zoomin=1)
    diff_pil = vis_saliency(grad_abs_norm_2d(diff_wight.mean(axis=0)), zoomin=1)

    final_local = grad_abs_norm_2d(final.mean(axis=0) + diff_wight.mean(axis=0))

    final_local_negative =  final_negative.mean(axis=0) + diff_wight_negative.mean(axis=0)

    final_local_pill = vis_saliency(final_local, zoomin=1)



    gini_index = gini(final_local)
    diffusion_index = (1 - gini_index) * 100
    print(f"The DI of this case is {diffusion_index}")

    # plot_final_with_input_global(final_local_pill, save_path, image_name)

    blend_abs_and_input = cv2_to_pil(
        pil_to_cv2(final_local_pill) * 0.8 + pil_to_cv2(img_lr.resize(img_hr.size)) * 0.2)

    plot_final_with_input_global(blend_abs_and_input, save_path, image_name)

    error = grad_abs_norm_2d(residual_model_3)
    plt.imshow(grad_abs_norm_2d(error),cmap='seismic')
    plt.colorbar()
    plt.axis('off')
    if os.path.exists(save_path):
        plt.savefig(save_path + "/error.png")
    else:
        os.makedirs(save_path)
        plt.savefig(save_path + "/error.png")


    scaler = MinMaxScaler(feature_range=(0, 1))
    output_array = np.moveaxis(output_hr.detach().numpy(), 0, 2)

    normalized_output_array = np.zeros_like(output_array, dtype=np.float64)
    for i in range(output_array.shape[2]):  # 遍历每个通道
        channel = output_array[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_output_array[:, :, i] = scaler.fit_transform(channel).reshape(output_array.shape[0],
                                                                                 output_array.shape[1])

    normalized_original = np.zeros_like(original, dtype=np.float64)
    for i in range(original.shape[2]):  # 遍历每个通道
        channel = original[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_original[:, :, i] = scaler.fit_transform(channel).reshape(original.shape[0],
                                                                             original.shape[1])

    print(eval_SR(normalized_original, normalized_output_array))
    '''save mid '''
    # save_mid_results(acc_pil, diff_pil, final_local_pill, blend_abs_and_input, save_path, image_name)
    #
    # analysis(error, final_local_negative,  original, output_hr,save_path, image_name)
    # analysis_kmeans(residual_model_3, final_local_negative, original, output_hr, save_path, image_name,model_name,args.IOR)
    # analysis_gmm(error, final_local_negative, original, output_hr, save_path, image_name,model_name)
    #
    # save_local_data(output_hr, original, residual_model_3, model_name, save_path)



def CARN_global(args):
    w = args.start_w  # The x coordinate of your select patch, 125 as an example
    h = args.start_h  # The y coordinate of your select patch, 160 as an example
    window_size = args.window_size  # Define windoes_size of D
    IOR = args.IOR
    model_name = args.model_name

    image_path = args.image_path

    image_name = image_path.split("/")[-1].split(".")[0]

    save_path = args.save_path + "/{}/global".format(model_name.split("@")[0])

    model, img_lr, img_hr, residual_model_3, initial_data, output_hr, original =  setting(model_name,image_path)

    carn_layer_to_input_grad = []

    carn_output_list, carn_layer_to_input_grad = carn_sb(model_name, attr_index, model, initial_data, w, h, window_size,
                                                         carn_layer_to_input_grad)
    output_layer = carn_output_list

    final , final_negative ,weighted_maps_output_negative_list,gradient_arr_negative_list= post_p_weight(output_layer, carn_layer_to_input_grad, IOR)

    np.save(os.path.join(args.save_path, '{}_neg.npy'.format(model_name.split('@')[0])), final_negative)

    diff_wight,diff_weight_negative = difference_weight_global(final)

    acc_pil = vis_saliency(grad_abs_norm_2d(final.mean(axis=0)),zoomin=1)
    diff_pil = vis_saliency(grad_abs_norm_2d(diff_wight.mean(axis=0)),zoomin=1)

    final_local = grad_abs_norm_2d(final.mean(axis=0) + diff_wight.mean(axis=0))
    final_local_negative =  final_negative.mean(axis=0) + diff_weight_negative.mean(axis=0)

    final_local_pill = vis_saliency(final_local,zoomin=1)


    blend_abs_and_input = cv2_to_pil(
        pil_to_cv2(final_local_pill) * 0.8 + pil_to_cv2(img_lr.resize(img_hr.size)) * 0.2)

    plot_final_with_input_global(blend_abs_and_input,save_path, image_name)

    error = residual_model_3
    plt.imshow(grad_abs_norm_2d(error),cmap='seismic')
    plt.colorbar()
    plt.axis('off')
    if os.path.exists(save_path):
        plt.savefig(save_path + "/error.png")
    else:
        os.makedirs(save_path)
        plt.savefig(save_path + "/error.png")

    '''save mid '''
    # save_mid_results(acc_pil, diff_pil, final_local_pill, blend_abs_and_input, save_path, image_name)
    scaler = MinMaxScaler(feature_range=(0, 1))
    output_array = np.moveaxis(output_hr.detach().numpy(), 0, 2)

    normalized_output_array = np.zeros_like(output_array, dtype=np.float64)
    for i in range(output_array.shape[2]):  # 遍历每个通道
        channel = output_array[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_output_array[:, :, i] = scaler.fit_transform(channel).reshape(output_array.shape[0],
                                                                                 output_array.shape[1])

    normalized_original = np.zeros_like(original, dtype=np.float64)
    for i in range(original.shape[2]):  # 遍历每个通道
        channel = original[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_original[:, :, i] = scaler.fit_transform(channel).reshape(original.shape[0],
                                                                             original.shape[1])

    print(eval_SR(normalized_original, normalized_output_array))

    # analysis(error, final_local_negative, original,output_hr,save_path, image_name)
    # analysis_kmeans(error, final_local_negative, original, output_hr, save_path, image_name,model_name,args.IOR)
    # analysis_gmm(error, final_local_negative, original, output_hr, save_path, image_name,model_name,args.IOR)

    # save_local_data(output_hr, original, residual_model_3, model_name, save_path)


def General_global(args):
    w = args.start_w  # The x coordinate of your select patch, 125 as an example
    h = args.start_h  # The y coordinate of your select patch, 160 as an example
    window_size = args.window_size  # Define windoes_size of D
    IOR = args.IOR
    model_name = args.model_name

    image_path = args.image_path

    image_name = image_path.split("/")[-1].split(".")[0]

    save_path = args.save_path + "/{}/global".format(model_name.split("@")[0])

    model, img_lr, img_hr, residual_model_3, initial_data, output_hr, original =  setting(model_name,image_path)

    # prediction_mean, prediction_std = predict_with_uncertainty(model, initial_data, n_iter=10)
    # plot_uncertainty(initial_data, prediction_mean, prediction_std)

    # mscn = calculate_mscn_coefficients(calculate_mscn_coefficients(output_hr.detach().numpy().transpose((1, 2, 0))))
    print()

    grad_layer_to_input_new = []
    output, grad_layer_to_input_new = general_global(model_name, attr_index, model, initial_data, w, h, window_size,
                                                         grad_layer_to_input_new)



    output_layer = output

    final,final_negative,weighted_maps_output_negative_list,gradient_arr_negative_list = post_p_weight(output_layer, grad_layer_to_input_new, IOR)

    # optical_flow_plot(final_negative, args.model_name)


    os.makedirs(os.path.join(args.save_path, 'data_3'), exist_ok=True)
    np.save(os.path.join(args.save_path, 'data_3/{}_neg.npy'.format(model_name.split('@')[0])), final_negative)

    diff_weight,diff_weight_negative = difference_weight_global(final)

    acc_pil = vis_saliency(grad_abs_norm_2d(final.mean(axis=0)), zoomin=1)
    diff_pil = vis_saliency(grad_abs_norm_2d(diff_weight.mean(axis=0)), zoomin=1)

    final_local = grad_abs_norm_2d(final.mean(axis=0) + diff_weight.mean(axis=0))

    final_local_negative =  final_negative.mean(axis=0) + diff_weight_negative.mean(axis=0)


    final_local_pill = vis_saliency(final_local, zoomin=1)

    # plot_final_with_input_global(final_local_pill, save_path, image_name)

    blend_abs_and_input = cv2_to_pil(
        pil_to_cv2(final_local_pill) * 0.8 + pil_to_cv2(img_lr.resize(img_hr.size)) * 0.2)

    plot_final_with_input_global(blend_abs_and_input, save_path, image_name)

    # error = grad_abs_norm_2d(residual_model_3)
    error = residual_model_3
    plt.imshow(grad_abs_norm_2d(error),cmap='seismic')
    plt.colorbar()
    plt.axis('off')
    if os.path.exists(save_path):
        plt.savefig(save_path + "/error.png")
    else:
        os.makedirs(save_path)
        plt.savefig(save_path + "/error.png")

    '''save mid '''
    save_mid_results(acc_pil, diff_pil, final_local_pill, blend_abs_and_input, save_path, image_name)
    scaler = MinMaxScaler(feature_range=(0, 1))
    output_array = np.moveaxis(output_hr.detach().numpy(), 0, 2)


    normalized_output_array = np.zeros_like(output_array, dtype=np.float64)
    for i in range(output_array.shape[2]):  # 遍历每个通道
        channel = output_array[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_output_array[:, :, i] = scaler.fit_transform(channel).reshape(output_array.shape[0], output_array.shape[1])

    normalized_original = np.zeros_like(original, dtype=np.float64)
    for i in range(original.shape[2]):  # 遍历每个通道
        channel = original[:, :, i].reshape(-1, 1)  # 将通道转换为二维数组
        normalized_original[:, :, i] = scaler.fit_transform(channel).reshape(original.shape[0],
                                                                                 original.shape[1])

    print(eval_SR(normalized_original,normalized_output_array))
    #     return psnr,ssim,mse
    # analysis(       error, final_local, original, output_hr, save_path, image_name)
    # analysis_kmeans(error, final_local_negative, original, output_hr, save_path, image_name,model_name,args.IOR)  # disabled: not in published paper

    # analysis_gmm(   error, final_local_negative, original, output_hr, save_path, image_name,model_name)
    # save_local_data(output_hr, original, residual_model_3, model_name, save_path)




