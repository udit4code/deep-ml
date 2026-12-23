import numpy as np

def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q):
    mu_p = np.asarray(mu_p, dtype=np.float64)
    mu_q = np.asarray(mu_q, dtype=np.float64)
    sigma_p = np.asarray(sigma_p, dtype=np.float64)
    sigma_q = np.asarray(sigma_q, dtype=np.float64)

    if np.any(sigma_p <= 0) or np.any(sigma_q <= 0):
        raise ValueError("sigma_p and sigma_q must be strictly positive.")

    log_ratio = np.log(sigma_q) - np.log(sigma_p)
    var_ratio = (sigma_p ** 2) / (2.0 * sigma_q ** 2)
    mean_term = ((mu_p - mu_q) ** 2) / (2.0 * sigma_q ** 2)
    return log_ratio + var_ratio + mean_term - 0.5