import numpy as np
import matplotlib.pyplot as plt


def task_1():
    n = 500

    mu = np.array([5, 10, 2])
    sigma = np.array([
        [3, 2, 2],
        [2, 10, 1],
        [2, 1, 2]
    ])

    X = np.random.multivariate_normal(mean=mu, cov=sigma, size=n)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2])
    plt.savefig("./plots/1.pdf")
    plt.close()

    X_centered = X - np.mean(X, axis=0)

    cov = (X_centered.T @ X_centered) / n

    eigvals, P = np.linalg.eigh(cov)

    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    P = P[:, idx]

    print(f"Eigenvalues: {eigvals}")

    explained_var = eigvals / np.sum(eigvals)
    cum_explained_var = np.cumsum(explained_var)

    x = np.arange(1, len(eigvals) + 1)

    plt.bar(x, explained_var, label="Individual explained variance")
    plt.step(x, cum_explained_var, where="mid", label="Cumulative explained variance", color="red")
    plt.xticks(x)
    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.legend()
    plt.savefig("./plots/2.pdf")
    plt.close()

    X_proj = X_centered @ P

    contamination = 0.1

    for k, name in [(2, "3rd"), (1, "2nd")]:
        dev = np.abs(X_proj[:, k] - np.mean(X_proj[:, k]))

        threshold = np.quantile(dev, 1 - contamination)

        y_hat = (dev > threshold).astype(int)

        print(f"Anomalies on {name} PC: {np.sum(y_hat)}")

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_hat, cmap='bwr')
        ax.set_title(f"Anomalies based on the {name} principal component")
        plt.savefig(f"./plots/3_pc{k + 1}.pdf")
        plt.close()

    X_norm = X_proj / np.sqrt(eigvals)

    center = np.mean(X_norm, axis=0)
    scores = np.sum((X_norm - center) ** 2, axis=1)

    threshold = np.quantile(scores, 1 - contamination)

    y_hat = (scores > threshold).astype(int)

    print(f"Anomalies on normalized distance: {np.sum(y_hat)}")

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y_hat, cmap='bwr')
    ax.set_title("Anomalies based on normalized distance")
    plt.savefig("./plots/4.pdf")
    plt.close()





def main():
    task_1()


if __name__ == "__main__":
    main()