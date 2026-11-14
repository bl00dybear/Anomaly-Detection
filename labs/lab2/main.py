import matplotlib.pyplot as plt
import numpy as np
from pyod.utils.data import generate_data_clusters
from pyod.models import knn, lof
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

def plot_anomaly_sigma_sweep_1d(ax, sigma_squared):
    a, b = 2, -1.25
    mu = 0.5
    rng = np.random.default_rng(0)

    eps = rng.normal(loc=mu, scale=np.sqrt(sigma_squared), size=25)
    x = np.linspace(0, 1, 25)
    regular_points = a*x + b + eps

    X = rng.normal(0.1, 2.5, size=5)
    x_high_varince = a*X + b + eps[:5]

    epss = rng.normal(0, 1, size=5)
    y_high_var = a*x[:5] + b + epss

    X_both = rng.normal(0.1, 2.5, size=5)
    eps_big = rng.normal(0, 1, size=5)
    high_both = a*X_both + b + eps_big

    x_all = np.concatenate([x, X, x[:5], X_both])
    y_all = np.concatenate([regular_points, x_high_varince, y_high_var, high_both])

    M = np.column_stack((x_all, np.ones(np.shape(x_all)[0])))

    H = M @ np.linalg.inv(M.T @ M) @ M.T
    leverage = np.diag(H)

    top = np.argsort(leverage)[-5:]

    ax.scatter(x, regular_points, label="regular")
    ax.scatter(X, x_high_varince, label="high var x")
    ax.scatter(x[:5], y_high_var, label="high var y")
    ax.scatter(X_both, high_both, label="high var x and y")
    ax.scatter(x_all[top], y_all[top], c="red", marker="x", s=100, label="top 5 leverage")
    ax.set_title(f"sigma^2 = {sigma_squared}")
    ax.grid(True)
    ax.legend()

def plot_anomaly_sigma_sweep_2d(ax, sigma_squared):
    a, b, c = 2, -1.5, -1.25
    mu = 0.5
    rng = np.random.default_rng(0)

    eps = rng.normal(loc=mu, scale=np.sqrt(sigma_squared), size=25)
    x1 = np.linspace(0, 1, 25)
    x2 = rng.uniform(0, 1, size=25)
    regular_points = a*x1 + b*x2 + c + eps

    X1 = rng.normal(0.1, 2.5, size=5)
    X2 = rng.normal(0.1, 2.5, size=5)
    x_high_varince = a*X1 + b*X2 + c + eps[:5]

    epss = rng.normal(0, 1, size=5)
    y_high_var = a*x1[:5] + b*x2[:5] + c + epss

    X1_both = rng.normal(0.1, 2.5, size=5)
    X2_both = rng.normal(0.1, 2.5, size=5)
    eps_big = rng.normal(0, 1, size=5)
    high_both = a*X1_both + b*X2_both + c + eps_big

    x1_all = np.concatenate([x1, X1, x1[:5], X1_both])
    x2_all = np.concatenate([x2, X2, x2[:5], X2_both])

    M = np.column_stack((x1_all, x2_all, np.ones(np.shape(x1_all)[0])))

    H = M @ np.linalg.inv(M.T @ M) @ M.T
    leverage = np.diag(H)

    top = np.argsort(leverage)[-5:]

    y_all = np.concatenate([regular_points, x_high_varince, y_high_var, high_both])

    ax.scatter(x1, x2, regular_points, label="regular")
    ax.scatter(X1, X2, x_high_varince, label="high var x")
    ax.scatter(x1[:5], x2[:5], y_high_var, label="high var y")
    ax.scatter(X1_both, X2_both, high_both, label="high var x and y")
    ax.scatter(x1_all[top], x2_all[top], y_all[top], c="red", marker="x", s=100, label="top 5 leverage")
    ax.set_title(f"sigma^2 = {sigma_squared}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8)

def task_1():
    _, axs = plt.subplots(1, 3, figsize=(18, 5))
    for ax, s2 in zip(axs, [0.1, 0.5, 1.0]):
        plot_anomaly_sigma_sweep_1d(ax, s2)
    plt.tight_layout()
    plt.savefig("./plots/ex1_1_1d.pdf")
    plt.close()

    fig, axs = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={"projection": "3d"})
    for ax, s2 in zip(axs, [0.1, 0.5, 1.0]):
        plot_anomaly_sigma_sweep_2d(ax, s2)
    fig.subplots_adjust(top=0.88, bottom=0.05, left=0.02, right=0.98, wspace=0.1)
    plt.savefig("./plots/ex1_1_2d.pdf")
    plt.close()




def generate_data():
    X_train, X_test, y_train, y_test = generate_data_clusters(
        n_train=400,
        n_test=200,
        n_clusters=2,
        n_features=2,
        contamination=0.1,
    )
    return X_train, X_test, y_train, y_test


def balanced_accuracy(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()

    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)

    return (tpr + tnr) / 2


def task_2():
    X_train, X_test, y_train, y_test = generate_data()

    for k in [1, 5, 20, 50, 100]:
        model = knn.KNN(n_neighbors=k)
        model = model.fit(X_train)

        y_train_hat = model.predict(X_train)
        y_test_hat = model.predict(X_test)

        ba_train = balanced_accuracy(y_train, y_train_hat)
        ba_test = balanced_accuracy(y_test, y_test_hat)

        print(f"[task 2] n_neighbors={k}: Balanced acc train: {ba_train}, test: {ba_test}")

        _, axs = plt.subplots(2, 2, figsize=(12, 10))

        axs[0, 0].scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="bwr")
        axs[0, 0].set_title("Train - ground truth")

        axs[0, 1].scatter(X_train[:, 0], X_train[:, 1], c=y_train_hat, cmap="bwr")
        axs[0, 1].set_title(f"Train - predicted (BA={ba_train:.3f})")

        axs[1, 0].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="bwr")
        axs[1, 0].set_title("Test - ground truth")

        axs[1, 1].scatter(X_test[:, 0], X_test[:, 1], c=y_test_hat, cmap="bwr")
        axs[1, 1].set_title(f"Test - predicted (BA={ba_test:.3f})")

        for ax in axs.ravel():
            ax.grid(True)

        plt.suptitle(f"KNN, n_neighbors={k}")
        plt.tight_layout()
        plt.savefig(f"./plots/ex2_k{k}.pdf")
        plt.close()


def task_3():
    X, _ = make_blobs(
        n_samples=[200, 100],
        n_features=2,
        centers=[(-10, -10), (10, 10)],
        cluster_std=[2, 6],
    )

    for k in [5, 20, 50]:
        knn_model = knn.KNN(contamination=0.07, n_neighbors=k)
        knn_model = knn_model.fit(X)
        y_hat_knn = knn_model.predict(X)

        lof_model = lof.LOF(contamination=0.07, n_neighbors=k)
        lof_model = lof_model.fit(X)
        y_hat_lof = lof_model.predict(X)

        _, axs = plt.subplots(1, 2, figsize=(12, 6))

        axs[0].scatter(X[:, 0], X[:, 1], c=y_hat_knn, cmap="bwr")
        axs[0].set_title("KNN")

        axs[1].scatter(X[:, 0], X[:, 1], c=y_hat_lof, cmap="bwr")
        axs[1].set_title("LOF")

        for ax in axs:
            ax.grid(True)

        plt.suptitle(f"n_neighbors={k}")
        plt.tight_layout()
        plt.savefig(f"./plots/ex3_k{k}.pdf")
        plt.close()


def task_4():
    data = loadmat("./data/cardio.mat")
    X = data["X"]
    y = data["y"].ravel()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)

    X_train, X_test = standardizer(X_train, X_test)

    contamination = y.mean()

    n_neighbors_list = np.linspace(30, 120, 10, dtype=int)
    train_scores = np.zeros((X_train.shape[0], len(n_neighbors_list)))
    test_scores = np.zeros((X_test.shape[0], len(n_neighbors_list)))

    for i, k in enumerate(n_neighbors_list):
        model = knn.KNN(contamination=contamination, n_neighbors=k)
        model = model.fit(X_train)

        y_train_hat = model.predict(X_train)
        y_test_hat = model.predict(X_test)

        ba_train = balanced_accuracy(y_train, y_train_hat)
        ba_test = balanced_accuracy(y_test, y_test_hat)

        print(f"[task 4] n_neighbors={k}: Balanced acc train: {ba_train}, test: {ba_test}")

        train_scores[:, i] = model.decision_scores_
        test_scores[:, i] = model.decision_function(X_test)

    train_scores_norm, test_scores_norm = standardizer(train_scores, test_scores)

    strategies = {
        "average": lambda scores: np.mean(scores, axis=1),
        "maximization": lambda scores: np.max(scores, axis=1),
    }

    for name, combine in strategies.items():
        train_final = combine(train_scores_norm)
        test_final = combine(test_scores_norm)

        threshold = np.quantile(train_final, 1 - contamination)

        y_train_hat = (train_final > threshold).astype(int)
        y_test_hat = (test_final > threshold).astype(int)

        ba_train = balanced_accuracy(y_train, y_train_hat)
        ba_test = balanced_accuracy(y_test, y_test_hat)

        print(f"[task 4] {name}: threshold={threshold}, BA train: {ba_train}, test: {ba_test}")


def main():
    task_1()
    task_2()
    task_3()
    task_4()

if __name__ == "__main__" :
    main()

# [task 2] n_neighbors=1: Balanced acc train: 0.5, test: 0.8383152173913043
# [task 2] n_neighbors=5: Balanced acc train: 0.9431818181818181, test: 1.0
# [task 2] n_neighbors=20: Balanced acc train: 0.9545454545454546, test: 0.96875
# [task 2] n_neighbors=50: Balanced acc train: 0.9545454545454546, test: 1.0
# [task 2] n_neighbors=100: Balanced acc train: 0.9545454545454546, test: 1.0
# [task 4] n_neighbors=30: Balanced acc train: 0.6688162326460199, test: 0.7330953477660065
# [task 4] n_neighbors=40: Balanced acc train: 0.687847421889975, test: 0.7484799631506218
# [task 4] n_neighbors=50: Balanced acc train: 0.6968564308989841, test: 0.7584177798249654
# [task 4] n_neighbors=60: Balanced acc train: 0.6978696021249213, test: 0.7537194841087057
# [task 4] n_neighbors=70: Balanced acc train: 0.7028806922423944, test: 0.7621602947950253
# [task 4] n_neighbors=80: Balanced acc train: 0.7118897012514034, test: 0.7790419161676647
# [task 4] n_neighbors=90: Balanced acc train: 0.7169007913688765, test: 0.7790419161676647
# [task 4] n_neighbors=100: Balanced acc train: 0.7174073769818451, test: 0.7805389221556887
# [task 4] n_neighbors=110: Balanced acc train: 0.7224184670993181, test: 0.7797904191616767
# [task 4] n_neighbors=120: Balanced acc train: 0.7184205482077823, test: 0.7797904191616767
# [task 4] average: threshold=0.9205757611868449, BA train: 0.7068786111339302, test: 0.7544679871027177
# [task 4] maximization: threshold=1.0123546516932926, BA train: 0.7219118814863495, test: 0.7790419161676647
