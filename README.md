# Evolution-Strategies
import numpy as np

# ================================
#  Hàm mục tiêu cần tối ưu
# ================================
def sphere(x):
    return np.sum(x**2)


# ================================
# 1. ES đơn giản (μ + λ)
# ================================
def ES(mu=5, lamb=20, dim=10, sigma=0.1, max_iter=150):
    population = np.random.randn(mu, dim)
    fitness = np.array([sphere(x) for x in population])

    history = []

    for _ in range(max_iter):
        offspring = []
        for _ in range(lamb):
            p = population[np.random.randint(mu)]
            child = p + sigma * np.random.randn(dim)
            offspring.append(child)

        offspring = np.array(offspring)
        off_fit = np.array([sphere(x) for x in offspring])

        combined = np.vstack([population, offspring])
        comb_fit = np.concatenate([fitness, off_fit])

        best_idx = np.argsort(comb_fit)[:mu]
        population = combined[best_idx]
        fitness = comb_fit[best_idx]

        history.append(fitness[0])  # best mỗi vòng

    return history


# ================================
# 2. SGES: học sigma theo từng chiều
# ================================
def SGES(mu=5, lamb=20, dim=10, max_iter=150):
    population = np.random.randn(mu, dim)
    sigma = np.ones(dim) * 0.1

    fitness = np.array([sphere(x) for x in population])
    history = []

    for _ in range(max_iter):

        offspring = []
        for _ in range(lamb):
            p = population[np.random.randint(mu)]
            child = p + sigma * np.random.randn(dim)
            offspring.append(child)

        offspring = np.array(offspring)
        off_fit = np.array([sphere(x) for x in offspring])

        # Cập nhật sigma từng chiều theo 1/5 rule mở rộng
        success = (off_fit < np.mean(fitness)).astype(float)
        if np.mean(success) > 0.2:  # tốt hơn 1/5
            sigma *= 1.05
        else:
            sigma *= 0.95

        combined = np.vstack([population, offspring])
        comb_fit = np.concatenate([fitness, off_fit])

        best_idx = np.argsort(comb_fit)[:mu]
        population = combined[best_idx]
        fitness = comb_fit[best_idx]

        history.append(fitness[0])

    return history


# ================================
# 3. CMA-ES
# ================================
def CMA_ES(dim=10, max_iter=150, lamb=20):
    mu = lamb // 2

    # khởi tạo
    x_mean = np.zeros(dim)
    sigma = 0.3
    C = np.eye(dim)

    # trọng số
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)

    mueff = 1 / np.sum(weights ** 2)

    # hằng số học
    cc = (4 + mueff / dim) / (dim + 4 + 2 * mueff / dim)
    cs = (mueff + 2) / (dim + mueff + 5)
    c1 = 2 / ((dim + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((dim + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (dim + 1)) - 1) + cs

    pc = np.zeros(dim)
    ps = np.zeros(dim)

    history = []

    for _ in range(max_iter):
        # sinh mẫu
        arz = np.random.randn(lamb, dim)
        ary = arz @ np.linalg.cholesky(C).T
        arx = x_mean + sigma * ary

        fitness = np.array([sphere(x) for x in arx])

        order = np.argsort(fitness)
        best = arx[order[0]]
        history.append(fitness[order[0]])

        x_old = x_mean.copy()
        x_mean = np.sum(weights[:, None] * arx[order[:mu]], axis=0)

        y = (x_mean - x_old) / sigma

        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (np.linalg.inv(np.linalg.cholesky(C)) @ y)

        hsig = int((np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2 * len(history))) / 1.4) < (1.4 + 2 / (dim + 1)))
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y

        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc)) + \
            cmu * sum(weights[i] * np.outer(ary[order[i]], ary[order[i]]) for i in range(mu))

        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / np.sqrt(dim) - 1))

    return history


# ================================
#  CHẠY SO SÁNH
# ================================
ES_hist = ES()
SGES_hist = SGES()
CMA_hist = CMA_ES()

print("Hoàn thành so sánh!")
print("ES cuối:", ES_hist[-1])
print("SGES cuối:", SGES_hist[-1])
print("CMA-ES cuối:", CMA_hist[-1])
