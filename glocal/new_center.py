import numpy as np


def match_centers(old_centers, new_centers):
    """
    将新类别中心与旧类别中心进行匹配。

    参数:
    old_centers: 旧类别中心坐标的数组。
    new_centers: 新类别中心坐标的数组。

    返回:
    一个字典，其中键为新类别中心的索引，值为匹配的旧类别中心的索引。
    """
    # 计算所有新旧中心之间的距离
    distances = np.array([[np.linalg.norm(new - old) for old in old_centers] for new in new_centers])
    print("Distance to each class: ", distances)

    # 用于存储配对结果的字典
    matches = {}

    # 循环直到所有新中心都被分配
    while len(matches) < len(new_centers):
        # 找到距离最小的新旧中心对
        min_dist = np.inf
        for i, new_center in enumerate(new_centers):
            if i in matches:
                continue
            for j, old_center in enumerate(old_centers):
                if j in matches.values():
                    continue
                if distances[i, j] < min_dist:
                    min_dist = distances[i, j]
                    min_i = i
                    min_j = j

        # 添加配对结果
        matches[min_i] = min_j

    return matches,distances



