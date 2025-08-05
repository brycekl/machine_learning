import numpy as np
import matplotlib.pyplot as plt


def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def kmeans(X, k, centroids=None, max_iter=100, plot=True):
    n_samples, n_features = X.shape

    if centroids is None:
        # 随机选择k个初始中心
        centroids = X[np.random.choice(n_samples, k, replace=False)]

    for iterI in range(max_iter):
        # 分配簇
        labels = np.array([np.argmin([euclidean_distance(x, c) for c in centroids]) for x in X])
        new_centroids = np.array(
            [X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i] for i in range(k)])

        # 收敛检查
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

        if plot:
            plt.scatter(X[:, 0], X[:, 1], c=labels)
            plt.show()

    return labels, centroids


def kmeans_plus_plus_init(X, k):
    n_samples = X.shape[0]
    centroids = []
    # 1. 随机选取第一个中心
    centroids.append(X[np.random.randint(n_samples)])

    # 2. 后续选择k-1个中心
    for _ in range(1, k):
        # 计算每个点到最近中心的距离平方
        dist_sq = np.array([min(euclidean_distance(x, c) ** 2 for c in centroids) for x in X])
        probabilities = dist_sq / dist_sq.sum()
        choice = np.random.choice(np.arange(n_samples), p=probabilities)
        centroids.append(X[choice])
        # cumulative_probs = probabilities.cumsum()
        # r = np.random.rand()
        # for idx, p in enumerate(cumulative_probs):
        #     if r < p:
        #         centroids.append(X[idx])
        #         break
    return np.array(centroids)


def kmeans_plus_plus(X, k, centroids=None, max_iter=100, plot=True):
    if centroids is None:
        centroids = kmeans_plus_plus_init(X, k)
    labels, centroids = kmeans(X, k, centroids, max_iter, plot)

    return labels, centroids


def sse(X, labels, centroids):
    return np.sum([
        np.sum((X[labels == i] - centroids[i]) ** 2)
        for i in range(len(centroids)) if np.any(labels == i)
    ])


def bi_kmeans(X, k, max_iter=100):
    n_samples = X.shape[0]
    # 初始整体为一个簇，0
    labels = np.zeros(n_samples, dtype=int)
    centroids = [X.mean(axis=0)]

    while len(centroids) < k:
        best_sse = float('inf')
        best_split = None
        best_labels = None
        best_centroids = None

        for cluster_idx in range(len(centroids)):
            cluster_points = X[labels == cluster_idx]
            if len(cluster_points) <= 1:
                continue
            # 对当前簇进行二分
            sub_labels, sub_centroids = kmeans(cluster_points, 2, None, max_iter, plot=False)
            split_sse = sse(cluster_points, sub_labels, sub_centroids)
            other_sse = sse(X[labels != cluster_idx], labels[labels != cluster_idx], centroids)
            total_sse = split_sse + other_sse

            if total_sse < best_sse:
                best_sse = total_sse
                best_split = cluster_idx
                best_labels = sub_labels
                best_centroids = sub_centroids

        # 更新标签
        new_cluster_idx = len(centroids)
        split_indices = np.where(labels == best_split)[0]
        labels[split_indices] = best_labels + new_cluster_idx
        labels[split_indices[best_labels == 0]] = best_split

        # 更新中心
        centroids[best_split] = best_centroids[0]
        centroids.append(best_centroids[1])

        plt.scatter(X[:, 0], X[:, 1], c=labels)
        plt.show()

    return labels, np.array(centroids)


if __name__ == "__main__":
    # 生成数据
    np.random.seed(np.random.randint(2025))
    X1 = np.random.randn(100, 2) + np.array([0, 0])
    X2 = np.random.randn(100, 2) + np.array([5, 5])
    X3 = np.random.randn(100, 2) + np.array([0, 5])
    X = np.vstack([X1, X2, X3])

    # print("K-Means:")
    # labels1, c1 = kmeans(X, 3)
    # print("Centroids:", c1)
    #
    # print("\nK-Means++:")
    # labels2, c2 = kmeans_plus_plus(X, 3)
    # print("Centroids:", c2)

    print("\nBi-KMeans:")
    labels3, c3 = bi_kmeans(X, 3)
    print("Centroids:", c3)
