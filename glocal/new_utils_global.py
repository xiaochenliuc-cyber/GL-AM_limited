import torch, cv2, numpy as np, matplotlib.pyplot as plt
from scipy import ndimage

from ModelZoo import get_model, load_model, print_network
from SaliencyModel.utils import vis_saliency, vis_saliency_kde, click_select_position, grad_abs_norm, grad_norm, prepare_images, make_pil_grid, blend_input
from ModelZoo.utils import load_as_tensor, Tensor2PIL, PIL2Tensor, _add_batch_one
def attr_grad_target(tensor, h, w, window=8, reduce='sum'):
    """
    :param tensor: B, C, H, W tensor
    :param h: h position
    :param w: w position
    :param window: size of window
    :param reduce: reduce method, ['mean', 'sum', 'max', 'min']
    :return:
    """
    h_x = tensor.size()[2]
    w_x = tensor.size()[3]
    x=h
    y=w
    h_grad = torch.pow(tensor[:, :, :h_x - 1, :] - tensor[:, :, 1:, :], 2)
    w_grad = torch.pow(tensor[:, :, :, :w_x - 1] - tensor[:, :, :, 1:], 2)
    grad = torch.pow(h_grad[:, :, :, :-1] + w_grad[:, :, :-1, :], 1 / 2)
    crop = grad[:, :, y * window: (y+1) * window, x * window: (x+1) * window]

    return reduce_func(reduce)(crop)

def attribution_objective_target(attr_func, h, w, window_size):
    def calculate_objective(image):
        return attr_func(image, h, w, window=window_size)
    return calculate_objective


def attribution_objective_iteration(attr_func, h, w, window_size,flag):
    def calculate_objective(image):
        return attr_func(image, h, w, window_size,flag = flag)
    return calculate_objective

def attr_grad_iteration(tensor, key_x, key_y, delta ,flag,reduce='sum'):
    """
    :param tensor: B, C, H, W tensor
    :param h: h position
    :param w: w position
    :param window: size of window
    :param reduce: reduce method, ['mean', 'sum', 'max', 'min']
    :return:
    """


    h_x = tensor.size()[2]
    w_x = tensor.size()[3]
    h_grad = torch.pow(tensor[:, :, :h_x - 1, :] - tensor[:, :, 1:, :], 2)
    w_grad = torch.pow(tensor[:, :, :, :w_x - 1] - tensor[:, :, :, 1:], 2)
    grad = torch.pow(h_grad[:, :, :, :-1] + w_grad[:, :, :-1, :], 1 / 2)
    # crop = grad[:, :, key_x * delta: (key_x + 1) * delta, key_y * delta: (key_y + 1) * delta]
    if flag:
        crop = grad[:, :, (key_y * delta) * 4: ((key_y + 1) * delta) * 4,
               (key_x * delta) * 4: ((key_x + 1) * delta) * 4]
        # print("crop size", crop.shape)

    else:
        crop = grad[:, :, key_y * delta: (key_y + 1) * delta,    key_x * delta: (key_x + 1) * delta]
        # print("crop size", crop.shape)




    return reduce_func(reduce)(crop)

def reduce_func(method):
    """

    :param method: ['mean', 'sum', 'max', 'min', 'count', 'std']
    :return:
    """
    if method == 'sum':
        return torch.sum
    elif method == 'mean':
        return torch.mean
    elif method == 'count':
        return lambda x: sum(x.size())
    else:
        raise NotImplementedError()


def attr_grad_our(tensor, reduce='sum'):
    """
    :param tensor: B, C, H, W tensor
    :param h: h position
    :param w: w position
    :param window: size of window
    :param reduce: reduce method, ['mean', 'sum', 'max', 'min']
    :return:
    """
    h_x = tensor.size()[2]
    w_x = tensor.size()[3]
    h_grad = torch.pow(tensor[:, :, :h_x - 1, :] - tensor[:, :, 1:, :], 2)
    w_grad = torch.pow(tensor[:, :, :, :w_x - 1] - tensor[:, :, :, 1:], 2)
    grad = torch.pow(h_grad[:, :, :, :-1] + w_grad[:, :, :-1, :], 1 / 2)
    crop = grad[:, :, :,:]
    return reduce_func(reduce)(crop)

def gradient(img):
    import cv2
    import numpy as np

    # 读取图像

    # 使用Sobel算子计算x和y方向的梯度
    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # 计算梯度的幅值和方向
    mag, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    return grad_x,grad_y,mag,angle


def attribution_objective_our(attr_func):
    def calculate_objective(image):
        return attr_func(image)
    return calculate_objective

def grad_abs_norm_2d(grad):
    grad_max = grad.max()
    grad_min = grad.min()
    grad_norm = (grad - grad_min) / (grad_max - grad_min)


    return grad_norm
def setting(model_name, path):
    model = load_model(model_name)

    # read data
    img_lr, img_hr,original = prepare_images(path)  # Change this image name

    tensor_lr = PIL2Tensor(img_lr)[:3]
    tensor_hr = PIL2Tensor(img_hr)[:3]

    initial_data = _add_batch_one(tensor_lr)

    '''     =============  residual'''
    residual_model_1 = tensor_hr - model(_add_batch_one(tensor_lr))[0]  # tensor  [channel, size_x, size,_y]
    residual_model_2 = np.moveaxis(residual_model_1.detach().numpy(), 0, 2)  # array  [ size_x, size,_y, channel]
    residual_model_3 = cv2.cvtColor(residual_model_2, cv2.COLOR_BGR2GRAY)  # array rgb  [ size_x, size,_y, channel]
    print()

    return model, \
        img_lr,\
        img_hr,\
        residual_model_3,\
        initial_data,\
        model(_add_batch_one(tensor_lr))[0],\
        original





def layer2in_accumulation(grad_layer_to_input_new):
    '''accumulation'''

    acc_layer2input =  sum(grad_layer_to_input_new)/len(grad_layer_to_input_new)
    acc_layer2input = ndimage.zoom(acc_layer2input, (4, 4), order=1)

    plt.imshow(acc_layer2input, cmap='jet')
    plt.colorbar()
    plt.title(" 1: acc_layer2input diff")
    plt.show()
    return acc_layer2input

def layer2in_difference(grad_layer_to_input_new):
    '''difference'''
    # 初始化一个64x64的零矩阵作为累加的起始值
    total_difference = np.zeros((len(grad_layer_to_input_new[0]), len(grad_layer_to_input_new[0])))

    # 对相邻矩阵求差，并累加
    for i in range(len(grad_layer_to_input_new) - 1):
        diff = np.abs(grad_layer_to_input_new[i + 1] - grad_layer_to_input_new[i])
        total_difference += diff
    total_difference = grad_abs_norm_2d(total_difference) * 255.0

    total_difference = ndimage.zoom(total_difference, (4, 4), order=1)
    plt.imshow(total_difference, cmap='jet')
    plt.colorbar()
    plt.title(" 2: layer2input diff")
    plt.show()
    return total_difference


def global_grad(output_layer):
    '''  Part 2  --------------------------gradient between each layer's feature map and input, also accumulation  end    '''

    '''   ---------------------------------Gradient of the difference between each layer’s feature (orange arrow lines)      '''
    resize_grad_layer = []
    accu_grad_global = np.zeros_like(ndimage.zoom(output_layer[0].detach().numpy(), (4, 4), order=1))
    for i in range(len(output_layer)):
        if output_layer[i].shape[0] == 64:
            resize_output_layer = ndimage.zoom(output_layer[i].detach().numpy(), (4, 4), order=1)

            grad_x, grad_y, mag, angle = gradient(resize_output_layer)
            single_grad = grad_abs_norm_2d(grad_x + grad_y)
            accu_grad_global = accu_grad_global + single_grad

            resize_grad_layer.append(single_grad)
        else:
            resize_output_layer = output_layer[i].detach().numpy()

            grad_x, grad_y, mag, angle = gradient(resize_output_layer)
            single_grad = grad_abs_norm_2d(grad_x + grad_y)
            accu_grad_global = accu_grad_global + single_grad

            resize_grad_layer.append(single_grad)

    accu_grad_global = grad_abs_norm_2d(accu_grad_global)

    acc_mid_mean = grad_abs_norm_2d(accu_grad_global/len(resize_grad_layer))*255.0
    plt.imshow(acc_mid_mean, cmap='jet')
    plt.colorbar()
    plt.title(" 4: global mid-layer acc")
    plt.show()

    diff_mid_list=[]
    diff_mid = np.zeros_like(resize_grad_layer[0])
    for i in range(len(resize_grad_layer) - 1):

        item_0 = grad_abs_norm_2d( resize_grad_layer[i])
        item_1 = grad_abs_norm_2d(resize_grad_layer[i+1])
        diff_mid = diff_mid + np.abs(item_1-item_0)
        diff_mid_list.append(diff_mid)

    diff_mid_mean = grad_abs_norm_2d(diff_mid/len(resize_grad_layer))*255.0


    plt.imshow(diff_mid_mean, cmap='jet')
    plt.colorbar()
    plt.title(" 4: global mid-layer diff")
    plt.show()


    global_sum = (grad_abs_norm_2d((diff_mid_mean + acc_mid_mean)/2.0))*255.0


    multi_global = np.zeros((len(resize_grad_layer),resize_grad_layer[0].shape[0],resize_grad_layer[0].shape[1]))
    multi_global[-1]=resize_grad_layer[-1]
    for i in range(len(diff_mid_list)):
        multi_global[i]=resize_grad_layer[i]*diff_mid_list[i]
    multi_global.mean(axis=0)
    print()



    return global_sum,multi_global.mean(axis=0)


def calculate_psnr(original, hr_img):
    # 计算均方误差（MSE）
    mse = np.mean((original - hr_img) ** 2)
    if mse == 0:
        # 两图像完全相同
        return 100
    PIXEL_MAX = 255.0
    # 计算PSNR
    psnr = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return psnr


# # 计算PSNR值
# psnr_value = calculate_psnr(original, hr_img)
# print(f"PSNR value is {psnr_value} dB")
