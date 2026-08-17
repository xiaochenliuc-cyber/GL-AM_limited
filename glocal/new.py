import numpy as np
from utils_common import grad_abs_norm,grad_abs_norm_2d,neg2pos_24
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from scipy.special import psi, polygamma
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from new_utils_global import calculate_psnr
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler
from new_center import match_centers
import os
import cv2
from sklearn.cluster import DBSCAN

from skimage.metrics import peak_signal_noise_ratio as psnr_pack
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import joblib


def calculate_centers(x_min,x_max,y_min,y_max):
    # 设定a, b, c, d的值
    a, b, c, d = x_min, x_max, y_min, y_max  # 取值范围为[-1,1]，可以替换为其他值

    # 计算中心点坐标
    x_center = (a + b) / 2
    y_center = (c + d) / 2

    # 计算每个象限的中心点坐标
    quadrant_centers = {
        "First Quadrant (Top Right)": ((b + x_center) / 2, (d + y_center) / 2),
        "Second Quadrant (Top Left)": ((a + x_center) / 2, (d + y_center) / 2),
        "Third Quadrant (Bottom Left)": ((a + x_center) / 2, (c + y_center) / 2),
        "Fourth Quadrant (Bottom Right)": ((b + x_center) / 2, (c + y_center) / 2),
    }

    # 输出每个象限的中心点坐标
    for quadrant, center in quadrant_centers.items():
        print(f"{quadrant} Center: {center}")
    return quadrant_centers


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


def plot_dirichlet_classification(data, original,output_hr,path,image_name):

    output_hr = output_hr.detach().numpy().transpose((1, 2, 0))

    psnr = calculate_psnr(grad_abs_norm(output_hr), grad_abs_norm(original))

    # psnr= psnr_pack(output_hr, original)

    # """ 绘制狄利克雷分类的热图 """
    # fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # axes = axes.flatten()
    # '''对每个类别绘制热图'''
    # for i in range(data.shape[-1]):
    #     sns.heatmap(data[:, :, i], ax=axes[i], cmap='jet', mask=np.isnan(data[:, :, i]),vmin=0, vmax=1)
    #     axes[i].set_title(f'Class {i + 1} Probability')
    #
    # plt.suptitle(title)
    # plt.tight_layout()
    # plt.show()

    # '''绘制分类图像'''


    classifications = np.argmax(data, axis=-1)

    # plt.imshow(classifications, cmap=cmap)  # 使用 'viridis' 色图
    # plt.colorbar(ticks=range(len(colors)))
    # plt.title("Classification ours")
    # plt.show()
    #
    #
    #
    #
    # '''散点图'''
    #
    # img = np.zeros((256, 256, 3), dtype=np.uint8)
    #
    # # 为每个分类指定一种颜色
    # colors = ['gray', 'blue', 'green', 'red',"white"]
    #
    # colors = [(128, 128, 128),  # gray
    #           (0, 0, 255),  # blue
    #           (0, 255, 0),  # green
    #           (255, 0, 0),  # red
    #           (255, 255, 255)]  # white
    #
    # # 根据分类填充颜色
    # for i in range(4):
    #     img[classifications == i] = colors[i]
    # # 未分类的像素赋予白色
    #
    # # 显示图像
    # plt.imshow(img)
    # plt.title('scatter our')
    # plt.axis('off')  # 关闭坐标轴
    # plt.show()





    # 设置颜色映射
    colors = ['white', 'blue', 'green', 'red']
    cmap = ListedColormap(colors)

    # 开始绘制图形
    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.axis('off')  # 关闭坐标轴
    plt.title("Original image")

    # 左侧展示原始样本点
    plt.subplot(1, 3, 2)
    plt.scatter(data.reshape(-1, 4)[:, 0], data.reshape(-1, 4)[:, 1], c=classifications, cmap=cmap, alpha=0.6,
                edgecolors='k')
    plt.title('Sample Distribution After Distance_based')
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)

    #
    # # 右侧展示聚类后的标签图
    # plt.subplot(1, 2, 2)
    # plt.imshow(classifications, cmap=cmap)
    # plt.show()



    '''sadsadasdas'''
    # right figure 2 右侧展示聚类后的标签图
    plt.subplot(1, 3, 3)
    plt.title('Distance-based classification')

    plt.imshow(classifications, cmap=cmap)


    # 检查聚类结果中每个类别的频率
    unique, counts = np.unique(classifications, return_counts=True)
    class_distribution = dict(zip(unique, counts))

    Useless_num = round((class_distribution[0]/65536)*100, 2)
    Positive_num = round((class_distribution[1]/65536)*100, 2)
    Informative_num = round((class_distribution[2]/65536)*100, 2)
    Misleading_num = round((class_distribution[3]/65536)*100, 2)


    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1),orientation='horizontal')

    cbar.set_ticklabels(['Useless {}%'.format(Useless_num), 'Positive {}%'.format(Positive_num),
                         'Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])

    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')

    cbar.set_label('Clusters of pixel', rotation=0, labelpad=-60)

    plt.imshow(classifications, cmap=cmap)


    plt.xlabel('PSNR: {} dB'.format(psnr))
    # plt.axis('off')

    # 显示图像
    plt.tight_layout()
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_distance.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_distance.png".format(image_name))
    plt.show()


def dirichlet_mle(data, max_iter=1000, tol=1e-6):
    """ 使用牛顿-拉夫森方法估计狄利克雷分布的参数 """

    N, K = data.shape

    # 初始化
    alpha = np.ones(K)

    # 迭代
    for _ in range(max_iter):
        alpha_old = alpha.copy()
        alpha_gradient = N * (psi(np.sum(alpha)) - psi(alpha)) + np.sum(np.log(data), axis=0)
        alpha_hessian = -N * polygamma(1, alpha)

        # 更新
        alpha -= alpha_gradient / alpha_hessian

        # 检查收敛
        if np.sqrt(np.sum((alpha - alpha_old) ** 2)) < tol:
            break

    return alpha

def alpha_normalization(alpha):
    sum_alpha = sum(alpha)
    normalized_alpha = [x / sum_alpha for x in alpha]
    return normalized_alpha

def calculate_similarity_probabilities_modified(array):
    # Defining the coordinates of points A, B, C, D
    # points = {'A': (0, 0), 'B': (0, 255), 'C': (255, 0), 'D': (255, 255)}
    points = {'A': (0, 0), 'B': (0, 1), 'C': (1, 0), 'D': (1, 1)}

    #    colors = ['red', 'green', 'blue', 'yellow']

    # Creating an array to store probabilities
    probabilities = np.zeros((array.shape[0], array.shape[1], 4))


    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            # Extracting the value from the array (assuming it's a tuple)
            value = array[i, j]

            # Calculating distances to A, B, C, D based on the value
            if value[0]!=0:
                distances = np.array([np.linalg.norm(np.array(value) - np.array(points[point])) for point in points])
                # Convert distances to unnormalized probabilities (inverse of distance)
                # Adding a small epsilon to avoid division by zero
                unnormalized_probs = 1 / (distances + 1e-8)
                # Normalize to make the sum of probabilities equal to 1
                normalized_probs = unnormalized_probs / unnormalized_probs.sum()
                probabilities[i, j] =normalized_probs

            else:
                probabilities[i, j] = np.array([0, 0, 0, 0])


    return probabilities

def posterior(prob_array ,alpha):
    scaling_factor=100
    pseudo_counts = prob_array * scaling_factor
    posterior_alpha = alpha + pseudo_counts
    sum_posterior_alpha = posterior_alpha.sum(axis=-1, keepdims=True)
    posterior_probs = posterior_alpha / sum_posterior_alpha
    return posterior_probs

def analysis_save(acc, diff, final, plot_final_with_input,save_path, image_name):
    print("save imd ")
    folder_path =save_path
    if not os.path.exists(folder_path):
        # 如果不存在，创建它
        os.makedirs(folder_path)
        final.save(save_path + "/{}_final_pil_grad.png".format(image_name))
        diff.save(save_path + "/{}_diff.png".format(image_name))
        acc.save(save_path + "/{}_acc.png".format(image_name))
        plot_final_with_input.save(save_path + "/{}_final_with_input.png".format(image_name))


    else:
        final.save(save_path + "/{}_final_pil_grad.png".format(image_name))
        diff.save(save_path + "/{}_diff.png".format(image_name))
        acc.save(save_path + "/{}_acc.png".format(image_name))
        plot_final_with_input.save(save_path + "/{}_final_with_input.png".format(image_name))

def analysis(error,cmap,original,output_hr, path,image_name):

    ''' load the data'''
    error = grad_abs_norm_2d(error)
    plt.imshow(error, cmap='jet')
    plt.title("error")
    plt.colorbar()
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/{}_error.png".format(image_name))
    else:
        plt.savefig(path + "/{}_error.png".format(image_name))
    # plt.show()



    rows = cmap.shape[0]  # 获取行数
    cols = cmap.shape[1]  # 获取列数

    # 初始化一个新的空数组，形状和内容类型与目标一致
    new_array = np.empty((rows, cols, 2))

    # 使用双重循环遍历每个位置
    for i in range(rows):
        for j in range(cols):
            # 在每个位置上，将对应的值组成一个元组并赋值给新数组
            # new_array[i, j] = (cmap[i, j]*255.0, error[i, j]*255.0)
            new_array[i, j] = (cmap[i, j], error[i, j])

    scaler = MinMaxScaler()
    # 对每一列进行归一化

    new_array = scaler.fit_transform(new_array.reshape(-1,2)).reshape((256,256,2))


    probabilities = calculate_similarity_probabilities_modified(new_array)
    probabilities = probabilities.reshape(256, 256, 4)

    # 使用之前计算的 sample_data 进行绘图
    #plot_dirichlet_classification(data, original,output_hr,path,image_name):
    plot_dirichlet_classification(probabilities,original,output_hr,path,image_name)

def norm_3d(arr):
    scaler = MinMaxScaler(feature_range=(0, 1))

    # 将数组缩放到 [0, 1]
    scaled_arr = scaler.fit_transform(arr)

    # 将 [0, 1] 缩放到 [-1, 1]
    normalized_arr = 2 * scaled_arr - 1
    return normalized_arr

def analysis_kmeans(error,camp,original,output_hr_ORI, path,image_name,model_name,IOR):

    output_hr = output_hr_ORI.detach().numpy().transpose((1, 2, 0))

    psnr = calculate_psnr(grad_abs_norm(output_hr), grad_abs_norm(original))
    ''' load the data'''
    # error = neg2pos_24(error)
    # error = grad_abs_norm_2d(error)

    # integrated_global_Cmap = neg2pos_24(camp)


    integrated_global_Cmap = camp

    rows = integrated_global_Cmap.shape[0]  # 获取行数
    cols = integrated_global_Cmap.shape[1]  # 获取列数

    # 初始化一个新的空数组，形状和内容类型与目标一致
    new_array = np.empty((rows, cols, 2))

    # 使用双重循环遍历每个位置
    for i in range(rows):
        for j in range(cols):
            # 在每个位置上，将对应的值组成一个元组并赋值给新数组
            new_array[i, j] = (integrated_global_Cmap[i, j], error[i, j])
            # new_array[i, j] = (integrated_global_Cmap[i, j], error[i, j])
    arr_reshape = new_array.reshape(-1,2)

    # pre_centers = calculate_centers(np.min(integrated_global_Cmap),np.max(integrated_global_Cmap),
    #                   np.min(error),np.max(error))
    # predefined_centers = np.array(list(pre_centers.values()))

    # predefined_centers = np.array([[0, 0], [0, 255], [255, 0], [255, 255]])
    # predefined_centers = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


    # 使用K-Means进行聚类
    # kmeans = KMeans(n_clusters=8, init=predefined_centers, n_init=1)


    kmeans = KMeans(n_clusters=4,n_init=1)
    # kmeans = KMeans(n_clusters=2,n_init=1)


    kmeans.fit(arr_reshape)

    labels = kmeans.labels_
    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/data/kmeans_{}_{}_{}.npy'.format(model_name,image_name,IOR))), exist_ok=True)
    np.save(os.path.join(path, 'clustering_model/data/kmeans_{}_{}_{}.npy'.format(model_name,image_name,IOR)),arr_reshape)

    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/kmeans_{}_{}_{}.pkl'.format(model_name,image_name,IOR))), exist_ok=True)
    joblib.dump(kmeans, os.path.join(path, 'clustering_model/kmeans_{}_{}_{}.pkl'.format(model_name,image_name,IOR)))



    silhouette_avg, davies_bouldin, calinski_harabasz = clustering_index(arr_reshape,labels)

    # def match_centers(old_centers, new_centers):
    # matches,distances = match_centers(predefined_centers, kmeans.cluster_centers_)
    # 创建新的256x256矩阵以存储聚类结果
    cluster_matrix = labels.reshape(256, 256)

    # 设置颜色映射
    # colors = ['red', 'green', 'blue', 'grey','black','orange','white','yellow']
    # colors = ['red', 'green', 'blue','grey']
    colors = ['grey', 'blue', 'green', 'red']
    # colors = ['red', 'green', 'red', 'green']

    # colors = ['green', 'red']



    # colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    cluster_colors = [colors[label] for label in labels]

    # 使用 ListedColormap 创建离散的颜色映射
    cmap = ListedColormap(colors)

    # 开始绘制图形
    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original image")
    plt.axis('off')  # 关闭坐标轴

    # plt.subplot(1, 4, 2)
    # plt.imshow(error,cmap = "seismic")
    # plt.colorbar()

    plt.title("Error")
    plt.axis('off')  # 关闭坐标轴


    # left figure 2 左侧展示原始样本点
    plt.subplot(1, 3, 2)
    plt.scatter(arr_reshape[:, 0], arr_reshape[:, 1], c=cluster_colors, alpha=0.6, edgecolors='k')
    plt.title('Sample Distribution After K-means')
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)

    # plt.scatter(final_means[:, 0], final_means[:, 1], c='yellow', s=100, marker='x', label='Centers')
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='yellow', s=100, marker='x', label='Centers')
    # plt.scatter(predefined_centers[:, 0], predefined_centers[:, 1], c='black', s=100, marker='o', label='Pre-Centers')

    plt.legend()
    plt.tight_layout()
    plt.title('K-means classification. {},{},{}'.format(round(silhouette_avg,2), round(davies_bouldin,2), round(calinski_harabasz,2)))



    # 检查聚类结果中每个类别的频率
    unique, counts = np.unique(cluster_matrix, return_counts=True)
    class_distribution = dict(zip(unique, counts))

    Useless_num = round((class_distribution[0]/65536)*100, 2)
    Positive_num = round((class_distribution[1]/65536)*100, 2)
    Informative_num = round((class_distribution[2]/65536)*100, 2)
    Misleading_num = round((class_distribution[3]/65536)*100, 2)

    #
    # Informative_num = round((class_distribution[0] / 65536) * 100, 2)
    # Misleading_num = round((class_distribution[1] / 65536) * 100, 2)


    # right figure 2 右侧展示聚类后的标签图

    plt.subplot(1, 3, 3)
    plt.imshow(cluster_matrix, cmap=cmap)

    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1),orientation='horizontal')
    # cbar = plt.colorbar(ticks=[0, 1], boundaries=np.arange(-0.5, 4, 1),orientation='horizontal')


    cbar.set_ticklabels(['Useless {}%'.format(Useless_num), 'Positive {}%'.format(Positive_num),
                         'Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])

    # cbar.set_ticklabels(['Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])

    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')

    cbar.set_label('Clusters of pixel', rotation=0, labelpad=-60)

    plt.title('{} Clustered Labels: k-means'.format(model_name))

    plt.xlabel('PSNR: {} dB'.format(psnr))
    # plt.axis('off')

    # 显示图像
    plt.tight_layout()
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_kmeans.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_kmeans.png".format(image_name))
    plt.show()
    print()

def analysis_gmm(error,camp, original, output_hr, path,image_name,model_name,IOR):

    output_hr = output_hr.detach().numpy().transpose((1, 2, 0))

    psnr =calculate_psnr(grad_abs_norm(output_hr), grad_abs_norm(original))

    integrated_global_Cmap = camp


    ''' load the data'''



    rows = integrated_global_Cmap.shape[0]  # 获取行数
    cols = integrated_global_Cmap.shape[1]  # 获取列数

    # 初始化一个新的空数组，形状和内容类型与目标一致
    new_array = np.empty((rows, cols, 2))

    # 使用双重循环遍历每个位置
    for i in range(rows):
        for j in range(cols):
            # 在每个位置上，将对应的值组成一个元组并赋值给新数组
            new_array[i, j] = (integrated_global_Cmap[i, j], error[i, j] )
    arr_reshape = new_array.reshape(-1,2)






    # 假设 arr 是已经给定的数组，这里我们创建一个示例数组来模拟
    arr = arr_reshape

    # 分别取第二维的两个值作为梯度（grad）和误差（error）
    grad_aaa = arr[:, 0]
    error_aaa = arr[:, 1]

    # 创建散点图，x轴为梯度，y轴为误差
    plt.figure(figsize=(10, 10))
    plt.scatter(grad_aaa, error_aaa, alpha=0.5)
    plt.title('Gradient vs Error')
    plt.xlabel('Gradient')
    plt.ylabel('Error')
    plt.grid(True)
    # plt.show()
    print()


    # pre_centers = calculate_centers(np.min(integrated_global_Cmap),np.max(integrated_global_Cmap),
    #                   np.min(error),np.max(error))
    # predefined_centers = np.array(list(pre_centers.values()))

    gmm = GaussianMixture(n_components=4)

    gmm.fit(arr_reshape)
    labels = gmm.predict(arr_reshape)
    final_means = gmm.means_
    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/data/gmm_{}_{}_{}.npy'.format(model_name,image_name,IOR))), exist_ok=True)
    np.save(os.path.join(path, 'clustering_model/data/gmm_{}_{}_{}.npy'.format(model_name,image_name,IOR)),arr_reshape)

    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/gmm_{}_{}_{}.pkl'.format(model_name,image_name,IOR))), exist_ok=True)
    joblib.dump(gmm, os.path.join(path, 'clustering_model/gmm_{}_{}_{}.pkl'.format(model_name,image_name,IOR)))






    silhouette_avg, davies_bouldin, calinski_harabasz = clustering_index(arr_reshape,labels)

    # matches,distance = match_centers(predefined_centers, final_means)

    # updated_labels = np.array([matches[label] for label in labels])


    # 创建新的256x256矩阵以存储聚类结果
    # cluster_matrix = updated_labels.reshape(256, 256)
    cluster_matrix = labels.reshape(256, 256)


    # 设置颜色映射
    colors = ['grey', 'blue', 'green', 'red']
    cluster_colors = [colors[label] for label in labels]


    # 使用 ListedColormap 创建离散的颜色映射
    cmap = ListedColormap(colors)

    # 开始绘制图形
    plt.figure(figsize=(26, 6))



    plt.subplot(1, 4, 1)
    plt.imshow(original)
    plt.title("Original image")
    plt.axis('off')  # 关闭坐标轴


    plt.subplot(1, 4, 2)
    plt.imshow(error,cmap="seismic")
    plt.title("Error")
    plt.colorbar()
    plt.axis('off')  # 关闭坐标轴


    # 左侧展示原始样本点

    plt.subplot(1,4, 3)
    plt.scatter(arr_reshape[:, 0], arr_reshape[:, 1], c=cluster_colors, alpha=0.6, edgecolors='k')
    # plt.title('Sample Distribution After GMM')
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)
    plt.scatter(final_means[:, 0], final_means[:, 1], c='yellow', s=100, marker='x', label='Centers')
    plt.legend()
    plt.tight_layout()
    plt.title('GMM classification.  {},{},{}'.format(round(silhouette_avg,2), round(davies_bouldin,2), round(calinski_harabasz,2)))



    # 检查聚类结果中每个类别的频率
    unique, counts = np.unique(cluster_matrix, return_counts=True)
    class_distribution = dict(zip(unique, counts))

    Useless_num = round((class_distribution[0] / 65536) * 100, 2)
    Positive_num = round((class_distribution[1] / 65536) * 100, 2)
    Informative_num = round((class_distribution[2] / 65536) * 100, 2)
    Misleading_num = round((class_distribution[3] / 65536) * 100, 2)

    plt.subplot(1, 4, 4)
    plt.imshow(cluster_matrix, cmap=cmap)




    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1), orientation='horizontal')

    cbar.set_ticklabels(['Useless {}%'.format(Useless_num), 'Positive {}%'.format(Positive_num),
                         'Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])


    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')

    cbar.set_label('Clusters of pixel', rotation=0, labelpad=-60)

    plt.title('{} Clustered Labels: GMM'.format(model_name))
    # plt.axis('off')  # 关闭坐标轴


    plt.xlabel('PSNR: {} dB'.format(psnr))



    # 创建色标
    # cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1))
    # cbar.set_ticklabels(['Useless', 'Positive', 'Informative', 'Misleading'])
    # plt.title('Clustered Labels: GMM')
    # plt.xlabel('PSNR: {} dB'.format(psnr))

    # 显示图像
    plt.tight_layout()
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_GMM.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_GMM.png".format(image_name))
    plt.show()





