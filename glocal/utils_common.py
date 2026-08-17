import torch, cv2, os, sys, numpy as np, matplotlib.pyplot as plt
from scipy import ndimage
from SaliencyModel.utils import vis_saliency, grad_abs_norm
from PIL import Image

from ModelZoo import  load_model
from SaliencyModel.utils import  prepare_images
from ModelZoo.utils import PIL2Tensor, _add_batch_one
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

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
        print("zoom in", crop.shape)

    else:
        crop = grad[:, :, key_y * delta: (key_y + 1) * delta,    key_x * delta: (key_x + 1) * delta]
        print("zoom in", crop.shape)
        # print("crop size", crop.shape)
    return reduce_func(reduce)(crop)


def single_255(single_channel_image):

    # 查找最小值和最大值
    min_value = np.min(single_channel_image)
    max_value = np.max(single_channel_image)

    # 将像素值缩放到0到255范围内
    scaled_image = ((single_channel_image - min_value) / (max_value - min_value) * 255).astype(np.uint8)

    # 显示原始图像和处理后的图像
    return scaled_image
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


def attribution_objective_target(attr_func, h, w, window_size):
    def calculate_objective(image):
        return attr_func(image, h, w, window=window_size)
    return calculate_objective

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




def attr_grad_mse(tensor,ground_truth):
    """
    :param tensor: B, C, H, W tensor
    :param h: h position
    :param w: w position
    :param window: size of window
    :param reduce: reduce method, ['mean', 'sum', 'max', 'min']
    :return:
    """

    return np.sum((ground_truth-tensor).detach().numpy())

def attribution_objective_our(attr_func):
    def calculate_objective(image):
        return attr_func(image)
    return calculate_objective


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


def grad_norm(grad):
    """

    :param grad: numpy array
    :return:
    """
    grad_2d = grad.sum(axis=0)
    grad_max = grad_2d.max()
    grad_norm = grad_2d / grad_max
    return grad_norm

def grad_abs_norm(grad):
    """

    :param grad: numpy array
    :return:
    """
    grad_2d = np.abs(grad.sum(axis=0))
    grad_max = grad_2d.max()
    grad_norm = grad_2d / grad_max
    return grad_norm


def grad_abs_norm_2d(grad):
    grad_max = grad.max()
    grad_min = grad.min()
    grad_norm = (grad - grad_min) / (grad_max - grad_min)

    return grad_norm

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
def setting(model_name, path):
    model = load_model(model_name)

    # read data
    img_lr, img_hr,original = prepare_images(path)  # Change this image name
    # img_lr, img_hr = prepare_images('/content/gdrive/Othercomputers/My MacBook Pro/ori/LAM_Demo-main/test_images/1.png')  # Change this image name

    tensor_lr = PIL2Tensor(img_lr)[:3]
    tensor_hr = PIL2Tensor(img_hr)[:3]

    initial_data = _add_batch_one(tensor_lr)

    '''     =============  residual'''
    residual_model_1 = tensor_hr - model(_add_batch_one(tensor_lr))[0]  # tensor  [channel, size_x, size,_y]
    residual_model_2 = np.moveaxis(residual_model_1.detach().numpy(), 0, 2)  # array  [ size_x, size,_y, channel]
    residual_model_3 = cv2.cvtColor(residual_model_2, cv2.COLOR_BGR2GRAY)  # array rgb  [ size_x, size,_y, channel]
    print()

    return model, img_lr, img_hr, residual_model_3, initial_data,model(_add_batch_one(tensor_lr))[0],original,residual_model_1


def coordinate_plot(y_axis, x_axis,window_size,initial_data):
    x_1 = x_axis * window_size
    x_2 = (x_axis + 1) * window_size
    y_1 = y_axis * window_size
    y_2 = (y_axis + 1) * window_size
    input_rec = cv2.rectangle(single_255(initial_data.detach().numpy()[0][2]), (x_1, y_1), (x_2, y_2),
                              (255, 255, 0), 1)
    plt.imshow(input_rec)
    return x_1, x_2, y_1, y_2,input_rec

from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score





def clustering_index(original_data, labels):
    # 轮廓系数
    silhouette_avg = silhouette_score(original_data, labels)
    print(f" gmm Silhouette Coefficient: {silhouette_avg:.2f}")

    # 戴维斯-布尔丁指数
    davies_bouldin = davies_bouldin_score(original_data, labels)
    print(f" gmm Davies-Bouldin Index: {davies_bouldin:.2f}")

    # Calinski-Harabasz指数
    calinski_harabasz = calinski_harabasz_score(original_data, labels)
    print(f" gmm  Calinski-Harabasz Index: {calinski_harabasz:.2f}")
    return silhouette_avg,davies_bouldin,calinski_harabasz

def save_each_layer_grad(grad_list,image_name,save_path):
    for i in range(len(grad_list)):
        temp_1111 = grad_abs_norm(grad_list[i][0])
        temp_1111 = vis_saliency(temp_1111)
        temp_1111.save(save_path + "layers/{}_layer_{}.png".format(image_name,i))

def cv2_to_pil(img):
    image = Image.fromarray(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB))
    return image

def pil_to_cv2(img):
    image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return image

def plot_final_with_input(final_local_pill,x_1,x_2,y_1,y_2,factor,save_path,image_name):
        draw_img = pil_to_cv2(final_local_pill)
        cv2.rectangle(draw_img, (x_1 * factor, y_1 * factor), (x_2 * factor, y_2 * factor), (0, 0, 0), 1)
        position_pil = cv2_to_pil(draw_img)
        plt.imshow(np.array(position_pil))
        plt.title("contribution pixels")
        if os.path.exists(save_path):
            plt.savefig(save_path + "/final_with_box.png".format(image_name))
        else:
            os.makedirs(save_path)
        plt.show()


def plot_final_with_input_global(final_local_pill, save_path, image_name):
    plt.imshow(np.array(final_local_pill))
    plt.title("global contribution pixels")
    if os.path.exists(save_path):
        plt.savefig(save_path + "/gloal_with_input.png".format(image_name))
    else:
        os.makedirs(save_path)
    plt.show()


def gradient(img):

    # 读取图像

    # 使用Sobel算子计算x和y方向的梯度
    grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # 计算梯度的幅值和方向
    mag, angle = cv2.cartToPolar(grad_x, grad_y, angleInDegrees=True)
    return grad_x,grad_y
def neg2pos_24(data):
    max_val = np.max(data)
    min_val = np.min(data)

    # 计算缩放因子
    k = 2 / (max_val - min_val)

    # 应用变换
    transformed_data = k * (data - min_val) - 1
    return transformed_data



def save_mid_results(acc, diff, final, blend_abs_and_input,save_path, image_name):
    print("save imd ")
    folder_path =save_path
    if not os.path.exists(folder_path):
        # 如果不存在，创建它
        os.makedirs(folder_path)
        final.save(save_path + "/{}_final_pil_grad.png".format(image_name))
        diff.save(save_path + "/{}_diff.png".format(image_name))
        acc.save(save_path + "/{}_acc.png".format(image_name))
        blend_abs_and_input.save(save_path + "/{}_final_with_input.png".format(image_name))

    else:
        final.save(save_path + "/{}_final_pil_grad.png".format(image_name))
        diff.save(save_path + "/{}_diff.png".format(image_name))
        acc.save(save_path + "/{}_acc.png".format(image_name))






def save_E_cmap(E_cmap,save_path, image_name):
    print("save E_cmap ")
    if os.path.exists(save_path):
        E_cmap.save(save_path + "/{}_E_cmap.png".format(image_name))
    else:
        os.makedirs(save_path)
        E_cmap.save(save_path + "/{}_E_cmap.png".format(image_name))


def layer_gradient_channel_weight_Global(grads):
    weight_list = []
    for i in range(len(grads)):
        # 去掉批量维度
        grads_temp = grads[i].squeeze()
        # 计算通道的平均梯度
        channel_means = np.mean(grads_temp, axis=(1, 2))
        weight_list.append(channel_means)
    return weight_list


def eval_SR(original,super_res):


    # 假设 original 和 super_res 是已加载的图像，并且它们具有相同的维度
    # original = cv2.imread('original.png')
    # super_res = cv2.imread('super_res.png')

    # 计算 PSNR
    psnr = compare_psnr(original, super_res)

    # Calculate SSIM
    ssim = compare_ssim(original, super_res, channel_axis=-1, data_range=1.0)

    # 计算 MSE
    mse = np.mean((original - super_res) ** 2)

    # 以下指标可能需要您自行实现或找寻第三方库
    # EME, VIF, RSE, EPI/EIS, FSIM, Color Fidelity
    return psnr,ssim,mse
def gini(array):
    """Calculate the Gini coefficient of a numpy array."""
    # based on bottom eq:
    # http://www.statsdirect.com/help/generatedimages/equations/equation154.svg
    # from:
    # http://www.statsdirect.com/help/default.htm#nonparametric_methods/gini.htm
    # All values are treated equally, arrays must be 1d:
    array = array.flatten()
    if np.amin(array) < 0:
        # Values cannot be negative:
        array -= np.amin(array)
    # Values cannot be 0:
    array += 0.0000001
    # Values must be sorted:
    array = np.sort(array)
    # Index per array element:
    index = np.arange(1,array.shape[0]+1)
    # Number of array elements:
    n = array.shape[0]
    # Gini coefficient:
    return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))
