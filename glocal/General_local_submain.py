import torch, cv2, os, sys, numpy as np, matplotlib.pyplot as plt
from scipy import ndimage
from ModelZoo.utils import load_as_tensor, Tensor2PIL, PIL2Tensor, _add_batch_one
from ModelZoo import get_model, load_model, print_network
from SaliencyModel.utils import vis_saliency, vis_saliency_kde, click_select_position, grad_abs_norm, grad_norm, prepare_images, make_pil_grid, blend_input
from utils_common import eval_SR
from new import analysis,analysis_kmeans
from glcm_mscn import glcm_mscn
from PIL import Image, ImageDraw

from CARN_local_single import carn_sb
from utils_common import setting,coordinate_plot,save_each_layer_grad,save_E_cmap,save_mid_results,single_255,grad_abs_norm_2d,plot_final_with_input,\
    pil_to_cv2,cv2_to_pil,neg2pos_24,gini
from utils_local import analysis_kmeans_local,analysis_gmm_local,analysis_distance_local,layer_channel_weight,difference_weight,save_local_data
from utils_common import grad_norm
from General_local_single import general_local_single

import numpy as np


def normalize_image_to_255(image):
    # 创建一个空数组，用于存储转换后的图像
    normalized_image = np.zeros_like(image, dtype=np.uint8)

    # 对每个通道进行归一化和缩放
    for c in range(3):  # 假设图像格式为 [高度, 宽度, 通道数]
        channel = image[:, :, c]
        channel_min = channel.min()
        channel_max = channel.max()

        # 归一化到 0-1
        normalized_channel = (channel - channel_min) / (channel_max - channel_min)

        # 缩放到 0-255 并转换为整数
        normalized_image[:, :, c] = (normalized_channel * 255).astype(np.uint8)

    return normalized_image


def General_local(args):

    '''Settings'''

    w = args.start_w  # The x coordinate of your select patch, 125 as an example
    h = args.start_h  # The y coordinate of your select patch, 160 as an example
    window_size = args.window_size  # Define windoes_size of D

    model_name = args.model_name

    image_path = args.image_path

    image_name = image_path.split("/")[-1].split(".")[0]

    save_path = args.save_path + "/{}/local".format(model_name.split("@")[0])

    model, img_lr, img_hr, residual_model_3, initial_data, output_hr, original, residual_model_1 = setting(model_name,
                                                                                                           image_path)
    if img_hr.mode == 'RGBA':
        img_lr = img_lr.convert('RGB')
        img_hr = img_hr.convert('RGB')
    output_pil = vis_saliency(grad_abs_norm(output_hr.detach().numpy()), zoomin=1)


    num_counter = 0
    for layer in model.children():
        num_counter = num_counter + 1
        print("num_counter", num_counter)



    factor = args.upsampling_factor
    carn_layer_to_input_grad = []
    yyyy =1
    xxxx =1


    x_1, x_2, y_1, y_2,input_rec = coordinate_plot(yyyy, xxxx, window_size, initial_data)

    draw_x_1, draw_x_2, draw_y_1, draw_y_2 = x_1, x_2, y_1 , y_2

    output_hr_patch = output_hr[:, draw_x_1*4: (draw_x_2*4+window_size*4), draw_y_1*4: (draw_y_2*4+window_size*4)].permute(1, 2, 0).detach().numpy()
    target_hr_patch = np.array(img_hr)[draw_x_1*4: (draw_x_2*4+window_size*4), draw_y_1*4: (draw_y_2*4+window_size*4), :]
    output_hr_patch_arr = normalize_image_to_255(output_hr_patch)
    target_hr_patch_arr = normalize_image_to_255(target_hr_patch)


    draw = ImageDraw.Draw(output_pil)



    draw.rectangle([draw_x_1*4, (draw_x_2*4+window_size*4), draw_y_1*4, (draw_y_2*4+window_size*4)], outline="black")

    ''' psnr '''
    aaa = eval_SR(output_hr_patch_arr, target_hr_patch_arr)


    output_list, layer_to_input_grad = general_local_single(model, initial_data, xxxx, yyyy, window_size,
                                                                 carn_layer_to_input_grad,image_name, save_path)


    # grad-cam 思想计算该层每个通道的权重
    weight_list = layer_channel_weight(layer_to_input_grad,IOR='local')

    # 理论上为加权特征图，这里为梯度。 梯度*通道权重。
    weighted_maps_arr = np.zeros((len(weight_list),layer_to_input_grad[0].shape[1],
                                   layer_to_input_grad[0].shape[2],layer_to_input_grad[0].shape[3]))

    for i in range(len(weight_list)):
        weighted_maps = layer_to_input_grad[i].squeeze(0) * weight_list[i][:, np.newaxis, np.newaxis]
        weighted_maps_arr[i] = weighted_maps
    # 计算difference
    diff_wight = difference_weight(weighted_maps_arr)


    acc_pil = vis_saliency(grad_abs_norm(weighted_maps_arr.mean(axis=0)))
    diff_pil= vis_saliency(grad_abs_norm(diff_wight.mean(axis=0)))

    final_local = grad_abs_norm(weighted_maps_arr.mean(axis=0) + 10*diff_wight.mean(axis=0))
    gini_index = gini(final_local)
    diffusion_index = (1 - gini_index) * 100
    print(f"The DI of this case is {diffusion_index}")
    # final_local_negative  = grad_norm(weighted_maps_arr.mean(axis=0) + diff_wight.mean(axis=0))
    final_local_negative  = neg2pos_24(weighted_maps_arr.mean(axis=0).mean(axis=0) + diff_wight.mean(axis=0).mean(axis=0))

    final_local_pill = vis_saliency(final_local)

    plot_final_with_input(final_local_pill,x_1,x_2,y_1,y_2,factor,save_path,image_name)

    blend_abs_and_input = cv2_to_pil(
        pil_to_cv2(final_local_pill) * 0.8 + pil_to_cv2(img_lr.resize(img_hr.size)) * 0.2)

    plot_final_with_input(blend_abs_and_input,x_1,x_2,y_1,y_2,factor,save_path, image_name)

    '''save mid '''
    save_mid_results(acc_pil, diff_pil, final_local_pill, blend_abs_and_input,save_path, image_name)

    final_local_negative_256 = (ndimage.zoom(final_local_negative, (4, 4), order=1))
    aaa = final_local_negative_256

    # if model_name == 'CARN@Base':
    #     mask = (0.09 < np.abs(final_local_negative)) & (np.abs(final_local_negative) < 0.092)
    # elif model_name == 'RCAN@Base':
    #     mask = (np.abs(final_local_negative_256) < 0.005)
    # elif model_name == 'RRDBNet@Base':
    #     mask = (np.abs(final_local_negative_256) < 0.005)
    # elif model_name == 'RNAN@Base':
    #     mask = (np.abs(final_local_negative_256) < 0.001)
    # elif model_name == 'SAN@Base':
    #     print()
    #
    # final_local_negative_256[mask] = 0
    #



    if model_name == 'CARN@Base':
        mask = (0.09 < np.abs(final_local_negative_256)) & (np.abs(final_local_negative_256) < 0.092)
    elif model_name == 'RCAN@Base':
        mask = (0.19 < np.abs(final_local_negative_256)) & (np.abs(final_local_negative_256) < 0.201)
    elif model_name == 'RRDBNet@Base':
        # mask = (0.135< np.abs(final_local_negative_256)) & np.abs((final_local_negative_256) < 0.155)  #0。14  0。5
        mask = (0< np.abs(final_local_negative_256)) & np.abs((final_local_negative_256) < 0.05)  #0。14  0。5
    elif model_name == 'RNAN@Base':
        mask = (0.05945 < np.abs(final_local_negative_256)) & (np.abs(final_local_negative_256) < 0.05965)
    elif model_name == 'SAN@Base':

        print()

    final_local_negative_256[mask] = 0

    # final_local_negative_256[np.abs(final_local_negative_256) < 0.01] = 0





    # analysis_distance_local(residual_model_3,final_local_256,output_hr, original,save_path,image_name)

    # analysis_gmm_local(residual_model_3,final_local_negative_256,output_hr,original,save_path,image_name,model_name,args.IOR)
    # analysis_kmeans_local(residual_model_3,final_local_negative_256,output_hr,original,save_path,image_name,model_name,args.IOR)  # disabled: not in published paper
    #
    save_local_data(output_hr,original,residual_model_3,model_name,save_path)


