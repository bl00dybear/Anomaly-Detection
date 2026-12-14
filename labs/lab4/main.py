import matplotlib.pyplot as plt
import numpy as np
from pyod.models import deep_svdd, ocsvm
from pyod.utils.data import generate_data
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def balanced_accuracy(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()

    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)

    return (tpr + tnr) / 2


def pyod_to_sklearn(labels):
    return 1 - 2 * labels


def sklearn_to_pyod(labels):
    return (-1 * labels + 1) / 2


def plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, title, file_name):
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), subplot_kw={"projection": "3d"})

    panels = [
        (axs[0, 0], X_train, y_train, "Train - ground truth"),
        (axs[0, 1], X_train, y_train_pred, "Train - predicted"),
        (axs[1, 0], X_test, y_test, "Test - ground truth"),
        (axs[1, 1], X_test, y_test_pred, "Test - predicted"),
    ]

    for ax, X, y, subtitle in panels:
        ax.scatter(*X[y == 0].T, c="blue", label="inlier")
        ax.scatter(*X[y == 1].T, c="red", label="outlier")
        ax.set_title(subtitle)
        ax.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(file_name)
    plt.close()


def task_1():
    contamination = 0.15

    X_train, X_test, y_train, y_test = generate_data(
        n_train=300,
        n_test=200,
        n_features=3,
        contamination=contamination,
    )

    linear_model = ocsvm.OCSVM(kernel="linear", contamination=contamination)
    linear_model = linear_model.fit(X_train)

    y_test_pred = linear_model.predict(X_test)
    test_scores = linear_model.decision_function(X_test)

    ba = balanced_accuracy(y_test, y_test_pred)
    auc = roc_auc_score(y_true=y_test, y_score=test_scores)

    print(f"[task 1] OCSVM linear: BA = {ba}, ROC AUC = {auc}")

    y_train_pred = linear_model.labels_

    plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, "OCSVM - linear kernel", "./plots/ex1_ocsvm_linear.pdf")



    rbf_model = ocsvm.OCSVM(kernel="rbf", contamination=contamination)
    rbf_model = rbf_model.fit(X_train)

    y_test_pred = rbf_model.predict(X_test)
    test_scores = rbf_model.decision_function(X_test)

    ba = balanced_accuracy(y_test, y_test_pred)
    auc = roc_auc_score(y_true=y_test, y_score=test_scores)

    print(f"[task 1] OCSVM rbf: BA = {ba}, ROC AUC = {auc}")

    y_train_pred = rbf_model.labels_

    plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, "OCSVM - rbf kernel", "./plots/ex1_ocsvm_rbf.pdf")



    deep_svdd_model = deep_svdd.DeepSVDD(n_features=X_train.shape[1], contamination=contamination, verbose=0)
    deep_svdd_model = deep_svdd_model.fit(X_train)

    y_test_pred = deep_svdd_model.predict(X_test)
    test_scores = deep_svdd_model.decision_function(X_test)

    ba = balanced_accuracy(y_test, y_test_pred)
    auc = roc_auc_score(y_true=y_test, y_score=test_scores)

    print(f"[task 1] DeepSVDD: BA = {ba}, ROC AUC = {auc}")

    y_train_pred = deep_svdd_model.labels_

    plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, "DeepSVDD", "./plots/ex1_deep_svdd.pdf")


def generate_centered_data(n, n_features, contamination, offset):
    n_outliers = int(n * contamination)
    n_inliers = n - n_outliers

    inliers = np.random.randn(n_inliers, n_features)
    outliers = np.random.uniform(-offset, offset, size=(n_outliers, n_features))

    X = np.concatenate([inliers, outliers])
    y = np.concatenate([np.zeros(n_inliers), np.ones(n_outliers)])

    return X, y


def task_1_harder():
    contamination = 0.15

    X_train, y_train = generate_centered_data(300, 3, contamination, offset=5)
    X_test, y_test = generate_centered_data(200, 3, contamination, offset=5)

    linear_model = ocsvm.OCSVM(kernel="linear", contamination=contamination)
    linear_model = linear_model.fit(X_train)

    y_test_pred = linear_model.predict(X_test)
    test_scores = linear_model.decision_function(X_test)

    ba = balanced_accuracy(y_test, y_test_pred)
    auc = roc_auc_score(y_true=y_test, y_score=test_scores)

    print(f"[task 1 harder] OCSVM linear: BA = {ba}, ROC AUC = {auc}")

    y_train_pred = linear_model.labels_

    plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, "OCSVM - linear kernel (centered data)", "./plots/ex1_harder_ocsvm_linear.pdf")

    rbf_model = ocsvm.OCSVM(kernel="rbf", contamination=contamination)
    rbf_model = rbf_model.fit(X_train)

    y_test_pred = rbf_model.predict(X_test)
    test_scores = rbf_model.decision_function(X_test)

    ba = balanced_accuracy(y_test, y_test_pred)
    auc = roc_auc_score(y_true=y_test, y_score=test_scores)

    print(f"[task 1 harder] OCSVM rbf: BA = {ba}, ROC AUC = {auc}")

    y_train_pred = rbf_model.labels_

    plot_labels(X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, "OCSVM - rbf kernel (centered data)", "./plots/ex1_harder_ocsvm_rbf.pdf")


def task_2():
    data = loadmat("./data/cardio.mat")
    X = data["X"]
    y = data["y"].ravel()

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4, stratify=y)

    print(f"[task 2] train: {X_train.shape}, test: {X_test.shape}, train contamination = {y_train.mean()}")

    contamination = y_train.mean()

    nu_values = [contamination, 0.05, 0.1, 0.2, 0.3, 0.5]
    gamma_values = ["scale", "auto", 0.001, 0.01, 0.1, 1]

    param_grid = [
        {
            "ocsvm__kernel": ["linear"],
            "ocsvm__nu": nu_values,
        },
        {
            "ocsvm__kernel": ["rbf", "poly", "sigmoid"],
            "ocsvm__gamma": gamma_values,
            "ocsvm__nu": nu_values,
        },
    ]

    y_train_sk = pyod_to_sklearn(y_train)
    y_test_sk = pyod_to_sklearn(y_test)

    pipeline = Pipeline([
        ("ocsvm", OneClassSVM()),
    ])

    grid_search = GridSearchCV(pipeline, param_grid, scoring="balanced_accuracy", refit=True)
    grid_search = grid_search.fit(X_train, y_train_sk)

    best_model = grid_search.best_estimator_
    y_test_pred = best_model.predict(X_test)

    ba = balanced_accuracy(y_test_sk, y_test_pred)

    print(f"[task 2] without scaler - best params: {grid_search.best_params_}")
    print(f"[task 2] without scaler - best CV BA = {grid_search.best_score_}, test BA = {ba}")

    scaled_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM()),
    ])

    scaled_grid_search = GridSearchCV(scaled_pipeline, param_grid, scoring="balanced_accuracy", refit=True)
    scaled_grid_search = scaled_grid_search.fit(X_train, y_train_sk)

    scaled_best_model = scaled_grid_search.best_estimator_
    y_test_pred = scaled_best_model.predict(X_test)

    ba = balanced_accuracy(y_test_sk, y_test_pred)

    print(f"[task 2] with scaler - best params: {scaled_grid_search.best_params_}")
    print(f"[task 2] with scaler - best CV BA = {scaled_grid_search.best_score_}, test BA = {ba}")


def evaluate(model, X_train, X_test, y_test, name):
    model = model.fit(X_train)

    ba = balanced_accuracy(y_test, model.predict(X_test))
    auc = roc_auc_score(y_true=y_test, y_score=model.decision_function(X_test))

    print(f"[task 3] {name}: BA = {ba}, ROC AUC = {auc}")


def task_3():
    data = loadmat("./data/shuttle.mat")
    X = data["X"]
    y = data["y"].ravel()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, stratify=y)

    X_train, X_test = standardizer(X_train, X_test)

    contamination = y_train.mean()
    n_features = X_train.shape[1]

    ocsvm_model = ocsvm.OCSVM(kernel="rbf", contamination=contamination)
    evaluate(ocsvm_model, X_train, X_test, y_test, "OCSVM rbf")

    deep_svdd_model = deep_svdd.DeepSVDD(n_features=n_features, contamination=contamination, verbose=0)
    evaluate(deep_svdd_model, X_train, X_test, y_test, "DeepSVDD default")

    deep_svdd_model = deep_svdd.DeepSVDD(n_features=n_features, hidden_neurons=[16, 8], contamination=contamination, verbose=0)
    evaluate(deep_svdd_model, X_train, X_test, y_test, "DeepSVDD [16, 8]")

    deep_svdd_model = deep_svdd.DeepSVDD(n_features=n_features, hidden_neurons=[64, 32, 16], contamination=contamination, verbose=0)
    evaluate(deep_svdd_model, X_train, X_test, y_test, "DeepSVDD [64, 32, 16]")

    deep_svdd_model = deep_svdd.DeepSVDD(n_features=n_features, hidden_neurons=[256, 128, 64, 32], contamination=contamination, verbose=0)
    evaluate(deep_svdd_model, X_train, X_test, y_test, "DeepSVDD [256, 128, 64, 32]")

    deep_svdd_model = deep_svdd.DeepSVDD(n_features=n_features, hidden_neurons=[8, 4], use_ae=True, contamination=contamination, verbose=0)
    evaluate(deep_svdd_model, X_train, X_test, y_test, "DeepSVDD autoencoder [8, 4]")


def main():
    task_1()
    task_1_harder()
    task_2()
    task_3()


if __name__ == "__main__":
    main()

# ex1.4: the point here is that if we do not have anomalies all around normal data, linear kernel and 
# rbf kerner performs approximativly the same. the classic way of generating data with generate_data()
# function is that inliners are centerd in a corner and is linera aeparable. considering this, i generated 
# a centerd dataset (outliers are all around inliers) and in this case rbf kernel performs better

# [task 1] OCSVM linear: BA = 1.0, ROC AUC = 1.0
# [task 1] OCSVM rbf: BA = 0.9970588235294118, ROC AUC = 1.0
# [task 1] DeepSVDD: BA = 0.861764705882353, ROC AUC = 0.970392156862745
# [task 1 harder] OCSVM linear: BA = 0.6588235294117647, ROC AUC = 0.5260784313725491
# [task 1 harder] OCSVM rbf: BA = 0.9019607843137255, ROC AUC = 0.9747058823529412
# [task 2] train: (732, 21), test: (1099, 21), train contamination = 0.09562841530054644
# [task 2] without scaler - best params: {'ocsvm__gamma': 0.001, 'ocsvm__kernel': 'rbf', 'ocsvm__nu': 0.3}
# [task 2] without scaler - best CV BA = 0.8795142387926005, test BA = 0.8806124000076003
# [task 2] with scaler - best params: {'ocsvm__gamma': 0.001, 'ocsvm__kernel': 'rbf', 'ocsvm__nu': 0.3}
# [task 2] with scaler - best CV BA = 0.8824768798666967, test BA = 0.8780947766440556
# [task 3] OCSVM rbf: BA = 0.9741743983461333, ROC AUC = 0.9931700846891109
# [task 3] DeepSVDD default: BA = 0.5028348505870454, ROC AUC = 0.44047283479412164
# [task 3] DeepSVDD [16, 8]: BA = 0.5253760895699205, ROC AUC = 0.5248745343727897
# [task 3] DeepSVDD [64, 32, 16]: BA = 0.5003147696406411, ROC AUC = 0.69810514597706
# [task 3] DeepSVDD [256, 128, 64, 32]: BA = 0.6061390061309435, ROC AUC = 0.8422396972375026
# [task 3] DeepSVDD autoencoder [8, 4]: BA = 0.966705399601664, ROC AUC = 0.987255208733609