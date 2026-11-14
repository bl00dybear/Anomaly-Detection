import os

import matplotlib.pyplot as plt
import numpy as np
from pyod.models import dif, iforest, loda
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.datasets import make_blobs
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split


def loda_scores(X_train, X_test, projections, n_bins):
    scores = np.zeros((X_test.shape[0], len(projections)))

    for i, w in enumerate(projections):
        proj_train = X_train @ w
        proj_test = X_test @ w

        lo, hi = proj_train.min() - 1, proj_train.max() + 1

        counts, edges = np.histogram(proj_train, bins=n_bins, range=(lo, hi))
        probs = counts / counts.sum()

        idx = np.digitize(proj_test, edges) - 1
        inside = (idx >= 0) & (idx < n_bins)
        scores[inside, i] = probs[idx[inside]]

    return scores.mean(axis=1)


def task_1():
    rng = np.random.default_rng(0)

    X_train, _ = make_blobs(n_samples=500, n_features=2, centers=[(0, 0)], cluster_std=1.0)

    projections = rng.multivariate_normal([0, 0], np.eye(2), size=5)
    projections = projections / np.linalg.norm(projections, axis=1, keepdims=True)

    X_test = rng.uniform(-3, 3, size=(500, 2))

    bins_list = [5, 10, 20, 50]
    _, axs = plt.subplots(1, len(bins_list), figsize=(20, 5))

    for ax, n_bins in zip(axs, bins_list):
        scores = loda_scores(X_train, X_test, projections, n_bins)

        print(f"[task 1] n_bins={n_bins}: min score={scores.min():.4f}, max score={scores.max():.4f}")

        sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap="viridis")
        ax.set_title(f"n_bins = {n_bins}")
        ax.grid(True)
        plt.colorbar(sc, ax=ax)

    plt.suptitle("LODA")
    plt.tight_layout()
    plt.savefig("./plots/ex1.pdf")
    plt.close()





def generate_data(centers):
    n_features = len(centers[0])

    X_train, _ = make_blobs(
        n_samples=[500, 500],
        n_features=n_features,
        centers=centers,
        cluster_std=1.0,
    )

    X_test = np.random.uniform(-10, 20, size=(1000, n_features))

    return X_train, X_test


def fit_and_plot(X_train, X_test, file_name):
    n_features = X_train.shape[1]

    iforest_model = iforest.IForest(contamination=0.02)
    iforest_model = iforest_model.fit(X_train)
    iforest_scores = iforest_model.decision_function(X_test)

    dif_model = dif.DIF(contamination=0.02, hidden_neurons=[1024, 2048])
    dif_model = dif_model.fit(X_train)
    dif_scores = dif_model.decision_function(X_test)

    loda_model = loda.LODA(contamination=0.02, n_bins=50)
    loda_model = loda_model.fit(X_train)
    loda_model_scores = loda_model.decision_function(X_test)

    subplot_kw = {"projection": "3d"} if n_features == 3 else {}
    fig, axs = plt.subplots(1, 3, figsize=(18, 5), subplot_kw=subplot_kw)

    sc = axs[0].scatter(*X_test.T, c=iforest_scores, cmap="viridis")
    axs[0].set_title("IForest")
    plt.colorbar(sc, ax=axs[0])

    sc = axs[1].scatter(*X_test.T, c=dif_scores, cmap="viridis")
    axs[1].set_title("DIF")
    plt.colorbar(sc, ax=axs[1])

    sc = axs[2].scatter(*X_test.T, c=loda_model_scores, cmap="viridis")
    axs[2].set_title("LODA")
    plt.colorbar(sc, ax=axs[2])

    for ax in axs:
        ax.grid(True)

    # because DIF forward the data through an nn before IF, the artefacts thta appears are the same artefact as in the first plot, but in the dimension of the output of the nn. this is also why i tried a  big dimension of output, 
    # to see if the effect fades out, but sincerly i did not observe anything concludent, only small ajustments 

    # for LODA the artefacts appears due to the standard projection on [0,1] and [1,0] vectors, baisically the thing that did not appear in ex 1, where we projected on more axes than dimensions

    if n_features == 3:
        fig.subplots_adjust(top=0.88, bottom=0.05, left=0.02, right=0.95, wspace=0.15)
    else:
        plt.tight_layout()
    plt.savefig(file_name)
    plt.close()


def task_2():
    X_train, X_test = generate_data([(10, 0), (0, 10)])
    fit_and_plot(X_train, X_test, "./plots/ex2.pdf")

    X_train, X_test = generate_data([(0, 10, 0), (10, 0, 10)])
    fit_and_plot(X_train, X_test, "./plots/ex2_3d.pdf")





def balanced_accuracy(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()

    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)

    return (tpr + tnr) / 2


def task_3():
    data = loadmat("./data/shuttle.mat")
    X = data["X"]
    y = data["y"].ravel()

    contamination = y.mean()

    n_splits = 10
    iforest_ba, iforest_auc = [], []
    loda_ba, loda_auc = [], []
    dif_ba, dif_auc = [], []

    for split in range(n_splits):
        X_train, X_test, _, y_test = train_test_split(X, y, test_size=0.4)

        X_train, X_test = standardizer(X_train, X_test)

        iforest_model = iforest.IForest(contamination=contamination)
        iforest_model = iforest_model.fit(X_train)
        iforest_ba.append(balanced_accuracy(y_test, iforest_model.predict(X_test)))
        iforest_auc.append(roc_auc_score(y_true=y_test, y_score=iforest_model.decision_function(X_test)))

        loda_model = loda.LODA(contamination=contamination)
        loda_model = loda_model.fit(X_train)
        loda_ba.append(balanced_accuracy(y_test, loda_model.predict(X_test)))
        loda_auc.append(roc_auc_score(y_true=y_test, y_score=loda_model.decision_function(X_test)))

        dif_model = dif.DIF(contamination=contamination)
        dif_model = dif_model.fit(X_train)
        dif_ba.append(balanced_accuracy(y_test, dif_model.predict(X_test)))
        dif_auc.append(roc_auc_score(y_true=y_test, y_score=dif_model.decision_function(X_test)))

        print(f"[task 3] split {split + 1}/{n_splits} done")

    print(f"[task 3] IForest: mean BA = {np.mean(iforest_ba)}, mean ROC AUC = {np.mean(iforest_auc)}")
    print(f"[task 3] LODA: mean BA = {np.mean(loda_ba)}, mean ROC AUC = {np.mean(loda_auc)}")
    print(f"[task 3] DIF: mean BA = {np.mean(dif_ba)}, mean ROC AUC = {np.mean(dif_auc)}")


def main():
    task_1()
    task_2()
    task_3()

if __name__ == "__main__":
    main()


# [task 1] n_bins=5: min score=0.1000, max score=0.5448
# [task 1] n_bins=10: min score=0.0328, max score=0.2996
# [task 1] n_bins=20: min score=0.0180, max score=0.1564
# [task 1] n_bins=50: min score=0.0060, max score=0.0700
# [task 3] split 1/10 done
# [task 3] split 2/10 done
# [task 3] split 3/10 done
# [task 3] split 4/10 done
# [task 3] split 5/10 done
# [task 3] split 6/10 done
# [task 3] split 7/10 done
# [task 3] split 8/10 done
# [task 3] split 9/10 done
# [task 3] split 10/10 done
# [task 3] IForest: mean BA = 0.9723500697877118, mean ROC AUC = 0.9969592311648041
# [task 3] LODA: mean BA = 0.6107059409059763, mean ROC AUC = 0.5379854019253456
# [task 3] DIF: mean BA = 0.8008221922200015, mean ROC AUC = 0.9682679989961432