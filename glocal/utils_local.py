import os
import numpy as np
from utils_common import grad_abs_norm,grad_abs_norm_2d,neg2pos_24
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from new_utils_global import calculate_psnr
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler
from utils_common import  clustering_index
import joblib

def layer_channel_weight(grads,IOR):
    if IOR=="local":
        weight_list = []
        for i in range(len(grads)):
            # 去掉批量维度
            grads_temp = grads[i].squeeze()
            # grads_ROI = grads[:,x_1:y_1,x_2:y_2]
            # 计算通道的平均梯度
            channel_means = np.mean(grads_temp, axis=(1, 2))
            weight_list.append(channel_means)
        return weight_list
    elif IOR == "arr":
        print()


    else:
        weight_list = []
        for i in range(len(grads)):
            # 去掉批量维度
            grads_temp = grads[i].squeeze()
            # grads_ROI = grads[:,x_1:y_1,x_2:y_2]
            # 计算通道的平均梯度
            channel_means = np.mean(grads_temp.detach().numpy(), axis=(1, 2))
            weight_list.append(channel_means)
        return weight_list

def difference_weight_global(layer_to_input):
    diff_arr = np.zeros((len(layer_to_input) - 1, layer_to_input.shape[1], layer_to_input.shape[2]))
    diff_arr_negative = np.zeros((len(layer_to_input) - 1, layer_to_input.shape[1], layer_to_input.shape[2]))


    for i in range(len(layer_to_input) - 1):
        pre = layer_to_input[i]
        later = layer_to_input[i + 1]
        diff_arr[i] = np.abs(later - pre)
        diff_arr_negative[i] =later - pre


    final_grad_mean = diff_arr
    return final_grad_mean,diff_arr_negative

def difference_weight(layer_to_input):
    diff_arr = np.zeros((len(layer_to_input) - 1, layer_to_input.shape[1], layer_to_input.shape[2],
                         layer_to_input.shape[3]))

    for i in range(len(layer_to_input) - 1):
        pre = layer_to_input[i]
        later = layer_to_input[i + 1]
        diff_arr[i] = later - pre

    final_grad_mean = diff_arr
    return final_grad_mean


def save_local_data(output_hr,original,residual_model_3,model_name,save_path):
    # 定义你想要检查的路径
    folder_path = save_path + '/data/'

    # 检查路径是否存在
    if not os.path.exists(folder_path):
        # 如果不存在，创建它
        os.makedirs(folder_path)
        np.save(
            folder_path + "/residual_model_3_{}.npy".format(model_name), residual_model_3)
        np.save(
            folder_path + "/original_{}.npy".format(model_name), original)
        np.save(
            folder_path + "/output_hr_{}.npy".format(model_name),  output_hr.detach().numpy().transpose((1, 2, 0)))





    else:
        np.save(
            folder_path + "/residual_model_3_{}.npy".format(model_name), residual_model_3)
        np.save(
            folder_path + "/original_{}.npy".format(model_name), original)
        np.save(
            folder_path + "/output_hr_{}.npy".format(model_name), output_hr.detach().numpy().transpose((1, 2, 0)))


def analysis_kmeans_local(error, camp, output_hr, original, path, image_name,model_name,IOR):
    output_hr = output_hr.detach().numpy().transpose((1, 2, 0))

    psnr = calculate_psnr(grad_abs_norm(output_hr), grad_abs_norm(original))

    ''' load the data'''
    # error = 2*grad_abs_norm_2d(error)-1

    # integrated_global_Cmap = 2*grad_abs_norm_2d(camp)-1
    integrated_global_Cmap = camp
    # error = grad_abs_norm_2d(error)
    error = neg2pos_24(error)
    rows = integrated_global_Cmap.shape[0]  # 获取行数
    cols = integrated_global_Cmap.shape[1]  # 获取列数

    # 初始化一个新的空数组，形状和内容类型与目标一致
    new_array = np.empty((rows, cols, 2))

    # 使用双重循环遍历每个位置
    for i in range(rows):
        for j in range(cols):
            # 在每个位置上，将对应的值组成一个元组并赋值给新数组
            new_array[i, j] = (integrated_global_Cmap[i, j], error[i, j])

    mask = new_array[:, :, 0] != 0

    arr_reshape = new_array[mask].reshape(-1, 2)

    # predefined_centers = np.array([[0, 0], [0, 255], [255, 0], [255, 255]])

    # predefined_centers = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    # predefined_centers = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


    # 使用高斯混合模型进行聚类
    # 创建归一化器
    # scaler = MinMaxScaler()
    # # 对每一列进行归一化
    # arr_reshape = scaler.fit_transform(arr_reshape)

    # 使用K-Means进行聚类
    # kmeans = KMeans(n_clusters=4, init=predefined_centers, n_init=1)
    kmeans = KMeans(n_clusters=4, n_init=1)

    kmeans.fit(arr_reshape)
    labels = kmeans.labels_


    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/data/kmeans_{}_{}_{}.npy'.format(model_name,image_name,IOR))), exist_ok=True)
    np.save(os.path.join(path, 'clustering_model/data/kmeans_{}_{}_{}.npy'.format(model_name,image_name,IOR)),new_array)

    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/kmeans_{}_{}_{}.pkl'.format(model_name,image_name,IOR))), exist_ok=True)
    joblib.dump(kmeans, os.path.join(path, 'clustering_model/kmeans_{}_{}_{}.pkl'.format(model_name,image_name,IOR)))


    silhouette_avg, davies_bouldin, calinski_harabasz = clustering_index(arr_reshape,labels)


    # 创建新的256x256矩阵以存储聚类结果，初始化为白色（这里使用4表示白色）
    cluster_matrix = np.full((256, 256), 4)  # 假设4代表白色

    # 将聚类标签放回原始位置
    cluster_matrix[mask] = labels



    filtered_matrix = cluster_matrix[cluster_matrix != 4]

    # 检查聚类结果中每个类别的频率
    unique, counts = np.unique(filtered_matrix, return_counts=True)
    class_distribution = dict(zip(unique, counts))

    Useless_num = round((class_distribution[0]/len(filtered_matrix))*100, 2)
    Positive_num = round((class_distribution[1]/len(filtered_matrix))*100, 2)
    Informative_num = round((class_distribution[2]/len(filtered_matrix))*100, 2)
    Misleading_num = round((class_distribution[3]/len(filtered_matrix))*100, 2)


    colors = ['gray', 'blue', 'green', 'red', 'white']
    cmap = ListedColormap(colors)


    colors_scatter = ['gray', 'blue', 'green', 'red']
    cmap_scatter = ListedColormap(colors_scatter)

    # 开始绘制图形
    plt.figure(figsize=(16, 6))

    # 左侧展示原始样本点
    plt.subplot(1, 2, 1)
    plt.scatter(arr_reshape[:, 0], arr_reshape[:, 1], c=labels, cmap=cmap_scatter, alpha=0.6, edgecolors='k')
    plt.title('K-means classification. {},{},{}'.format(round(silhouette_avg,2), round(davies_bouldin,2), round(calinski_harabasz,2)))
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='yellow', s=100, marker='x', label='Centers')
    plt.legend()
    plt.tight_layout()

    # 右侧展示聚类后的标签图
    plt.subplot(1, 2, 2)
    plt.imshow(cluster_matrix, cmap=cmap)
    plt.title('{} Cluster labels: K-means.  PSNR: {}'.format(model_name,psnr))

    num_contributed_pixels = np.sum(cluster_matrix != 4)

    plt.xlabel("Number of contributed pixels: {}".format(num_contributed_pixels))

    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1), orientation='horizontal')

    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')

    # 创建色标
    # cbar = plt.colorbar(ticks=[0, 1, 2, 3, 4], boundaries=np.arange(-0.5, 5, 1))
    # cbar.set_ticklabels(['Useless', 'Positive', ' Informative', 'Misleading'])
    cbar.set_ticklabels(['Useless {}%'.format(Useless_num), 'Positive {}%'.format(Positive_num),
                         'Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_kmeans_loacl.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_kmeans_loacl.png".format(image_name))
    plt.show()


def analysis_gmm_local(error, camp, output_hr, original, path, image_name,model_name,IOR):
    from sklearn.cluster import DBSCAN
    from sklearn import metrics
    from sklearn.datasets import make_blobs
    from sklearn.preprocessing import StandardScaler

    output_hr = output_hr.detach().numpy().transpose((1, 2, 0))

    psnr = calculate_psnr(grad_abs_norm(output_hr), grad_abs_norm(original))

    ''' load the data'''
    error = neg2pos_24(error)

    # integrated_global_Cmap = grad_abs_norm_2d(camp)
    #
    integrated_global_Cmap = camp

    rows = integrated_global_Cmap.shape[0]  # 获取行数
    cols = integrated_global_Cmap.shape[1]  # 获取列数

    # 初始化一个新的空数组，形状和内容类型与目标一致
    new_array = np.empty((rows, cols, 2))

    # 使用双重循环遍历每个位置
    for i in range(rows):
        for j in range(cols):
            # 在每个位置上，将对应的值组成一个元组并赋值给新数组
            new_array[i, j] = (integrated_global_Cmap[i, j] , error[i, j])
            # new_array[i, j] = (integrated_global_Cmap[i, j], error[i, j])
    mask = new_array[:, :, 0] != 0
    arr_reshape = new_array[mask].reshape(-1, 2)


    # 使用高斯混合模型进行聚类
    # 创建归一化器
    # scaler = MinMaxScaler()
    # # 对每一列进行归一化
    # arr_reshape = scaler.fit_transform(arr_reshape)


    gmm = GaussianMixture(n_components=4)
    gmm.fit(arr_reshape)
    labels = gmm.predict(arr_reshape)
    final_means = gmm.means_

    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/data/gmm_{}_{}_{}.npy'.format(model_name,image_name,IOR))), exist_ok=True)
    np.save(os.path.join(path, 'clustering_model/data/gmm_{}_{}_{}.npy'.format(model_name,image_name,IOR)),new_array)

    os.makedirs(os.path.dirname(os.path.join(path, 'clustering_model/gmm_{}_{}_{}.pkl'.format(model_name,image_name,IOR))), exist_ok=True)
    joblib.dump(gmm, os.path.join(path, 'clustering_model/gmm_{}_{}_{}.pkl'.format(model_name,image_name,IOR)))






    silhouette_avg, davies_bouldin, calinski_harabasz = clustering_index(arr_reshape,labels)




    predefined_points = {'A': np.array([0, 0]), 'B': np.array([0, 1]), 'C': np.array([1, 0]),
                         'D': np.array([1, 1])}
    means = gmm.means_
    matches = {}
    for i, mean in enumerate(means):
        closest_point = min(predefined_points, key=lambda x: np.linalg.norm(mean - predefined_points[x]))
        matches[i] = closest_point

    print()

    # 创建新的256x256矩阵以存储聚类结果，初始化为白色（这里使用4表示白色）
    cluster_matrix = np.full((256, 256), 4)  # 假设4代表白色

    # 将聚类标签放回原始位置
    cluster_matrix[mask] = labels



    # 开始绘制图形
    plt.figure(figsize=(16, 6))
    filtered_matrix = cluster_matrix[cluster_matrix != 4]

    # 检查聚类结果中每个类别的频率
    unique, counts = np.unique(filtered_matrix, return_counts=True)
    class_distribution = dict(zip(unique, counts))

    Useless_num = round((class_distribution[0]/len(filtered_matrix))*100, 2)
    Positive_num = round((class_distribution[1]/len(filtered_matrix))*100, 2)
    Informative_num = round((class_distribution[2]/len(filtered_matrix))*100, 2)
    Misleading_num = round((class_distribution[3]/len(filtered_matrix))*100, 2)




    # 设置颜色映射
    colors = ['gray', 'blue', 'green', 'red', 'white']
    cmap = ListedColormap(colors)


    colors_scatter = ['gray', 'blue', 'green', 'red']
    cmap_scatter = ListedColormap(colors_scatter)

    # 左侧展示原始样本点
    plt.subplot(1, 2, 1)
    plt.scatter(arr_reshape[:, 0], arr_reshape[:, 1], c=labels, cmap=cmap_scatter, alpha=0.6, edgecolors='k')
    plt.title('Sample Distribution After GMM')
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)
    plt.scatter(final_means[:, 0], final_means[:, 1], c='yellow', s=100, marker='x', label='Centers')
    plt.legend()
    plt.tight_layout()

    plt.title('GMM classification. {},{},{}'.format(round(silhouette_avg,2), round(davies_bouldin,2), round(calinski_harabasz,2)))


    # 右侧展示聚类后的标签图
    plt.subplot(1, 2, 2)
    plt.imshow(cluster_matrix, cmap=cmap)
    plt.title('{} Cluster labels: GMM. PSNR: {}'.format(model_name,psnr))

    num_contributed_pixels = np.sum(cluster_matrix != 4)

    plt.xlabel("Number of contributed pixels: {}".format(num_contributed_pixels))

    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 4, 1), orientation='horizontal')

    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')

    # # 创建色标
    # cbar = plt.colorbar(ticks=[0, 1, 2, 3], boundaries=np.arange(-0.5, 5, 1))
    cbar.set_ticklabels(['Useless {}%'.format(Useless_num), 'Positive {}%'.format(Positive_num),
                         'Informative {}%'.format(Informative_num), 'Misleading {}%'.format(Misleading_num)])
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_GMM_loacl.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_GMM_loacl.png".format(image_name))
    plt.show()

def calculate_probabilities_local(array):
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

def plot_dirichlet_classification_local(data,output_hr, original,path,image_name, title='Dirichlet Classification heatmap'):
    """ 绘制狄利克雷分类的热图 """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # axes = axes.flatten()
    # '''对每个类别绘制热图'''
    # for i in range(data.shape[-1]):
    #     sns.heatmap(data[:, :, i], ax=axes[i], cmap='jet', mask=np.isnan(data[:, :, i]),vmin=0, vmax=1)
    #     axes[i].set_title(f'Class {i + 1} Probability')
    #
    # plt.suptitle(title)
    # plt.tight_layout()
    # plt.show()

    output_hr = output_hr.detach().numpy().transpose((1, 2, 0))
    psnr = calculate_psnr(grad_abs_norm(output_hr),grad_abs_norm(original))

    '''new'''

    '''绘制分类图像'''

    colors = ['gray', 'blue', 'green', 'red',"white"]
    cmap = ListedColormap(colors)
    classifications = np.argmax(data, axis=-1)
    not_classified = np.all(data == 0, axis=-1)
    classifications[not_classified] = 4  # 白色类别的索引为4

    plt.imshow(classifications, cmap=cmap)  # 使用 'viridis' 色图g
    plt.colorbar(ticks=range(len(colors)))
    plt.title("Classification Distance-based local. PSNR: {}".format(psnr))
    plt.show()


    # 设置颜色映射
    colors = ['white', 'blue', 'green', 'red', 'gray']
    cmap = ListedColormap(colors)

    # 开始绘制图形
    plt.figure(figsize=(12, 10))





    # 左侧展示原始样本点
    plt.subplot(1, 2, 1)
    plt.scatter(data.reshape(-1, 4)[:, 0], data.reshape(-1, 4)[:, 1], c=classifications, cmap=cmap, alpha=0.6,
                edgecolors='k')
    plt.title('Sample Distribution After Distance_based')
    plt.xlabel('Cmap')
    plt.ylabel('Error')
    plt.grid(True)

    # 右侧展示聚类后的标签图
    plt.subplot(1, 2, 2)
    plt.imshow(classifications, cmap=cmap)
    plt.title('Cluster labels: Distancc-based. PSNR: {}'.format(psnr))
    num_contributed_pixels = np.sum(classifications != 4)

    plt.xlabel("Number of contributed pixels: {}".format(num_contributed_pixels))


    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3, 4], boundaries=np.arange(-0.5, 4, 1), orientation='horizontal')


    # 将色标的刻度标签位置设置到顶部
    cbar.ax.xaxis.set_ticks_position('top')

    # 将色标标签的位置设置到顶部（色标的标题位置）
    cbar.ax.xaxis.set_label_position('top')


    # 创建色标
    cbar = plt.colorbar(ticks=[0, 1, 2, 3, 4], boundaries=np.arange(-0.5, 5, 1))
    cbar.set_ticklabels(['Useless', 'Positive', ' Informative', 'Misleading', 'No contribution'])
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/Classification_{}_Distance-based_loacl.png".format(image_name))
    else:
        plt.savefig(path + "/Classification_{}_Distance-based_loacl.png".format(image_name))
    plt.show()


def analysis_distance_local(error,cmap,output_hr,original,path,image_name):

    ''' load the data'''
    error = grad_abs_norm_2d(error)
    plt.imshow(error, cmap='jet')
    plt.title("error")
    plt.colorbar()
    if not os.path.exists(path):
        os.makedirs(path)
        plt.savefig(path + "/{}_error_local.png".format(image_name))
    else:
        plt.savefig(path + "/{}_error_local.png".format(image_name))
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



    probabilities = calculate_probabilities_local(new_array)
    probabilities = probabilities.reshape(256, 256, 4)

    # 使用之前计算的 sample_data 进行绘图
    plot_dirichlet_classification_local(probabilities,output_hr, original,path,image_name)


