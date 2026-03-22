import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm
import time
from scipy.interpolate import griddata

# Market parameters
S0 = 100.0 # Initial asset price
r = 0.05 # Risk-free interest rate

# Heston model parameters
v0 = 0.04 # Initial variance
kappa = 2.0 # Mean reversion speed
theta = 0.04 # Long-term variance
xi = 0.3 # Volatility of variance
rho = -0.7 # Correlation

# Grid
strikes = np.linspace(70, 130, 25) # 25 strikes from 70 to 130
maturities = np.linspace(0.1, 2.0, 10) # 10 maturities from 0.1 to 2 years

# Black-Scholes call price
def black_scholes_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) *  T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# Implied volatility via Brent's method
def implied_volatility(price, S, K, T, r):
    if price < 1e-10:
        return np.nan
    
    objective = lambda sigma: black_scholes_call(S, K, T, r, sigma) - price

    try:
        return brentq(objective, 1e-15, 10.0, xtol=1e-10) # Calculates a volatility (only between 0.0001% and 500%)
    except:
        return np.nan
    
# Heston characteristic function
def heston_characteristic(phi, S0, v0, kappa, theta, xi, rho, r, T, j):
    i = complex(0, 1)

    if j == 1:
        u = 0.5
        b = kappa - rho * xi
    else:
        u = -0.5
        b = kappa
    
    a = kappa * theta
    d = np.sqrt((rho * xi * i * phi - b)**2 - xi**2 * (2 * u * i * phi - phi**2))
    g = (b - rho * xi * i * phi + d) / (b - rho * xi * i * phi - d)

    C = r * i * phi * T + (a / xi**2) * ((b - rho * xi * i * phi + d) *  T - 2 * np.log((1 - g * np.exp(d * T)) / (1 - g)))
    D = ((b - rho * xi * i * phi + d) / xi**2) * ((1 - np.exp(d * T)) / (1- g * np.exp(d * T)))

    return np.exp(C + D * v0 + i * phi * np.log(S0))

# Heston probabilities via numerical integration
def heston_P(j, S0, v0, kappa, theta, xi, rho, r, T, K):
    integrand = lambda phi: np.real(
        np.exp(-complex(0, 1) * phi * np.log(K)) *
        heston_characteristic(phi, S0, v0, kappa, theta, xi, rho, r, T, j) /
        (complex(0, 1) * phi)
    )
    integral, _ = quad(integrand, 1e-6, 500)
    return 0.5 + integral / np.pi

# Analytical call price via Heston formula
def heston_call_analytical(S0, v0, kappa, theta, xi, rho, r, T, K):
    P1 = heston_P(1, S0, v0, kappa, theta, xi, rho, r, T, K)
    P2 = heston_P(2, S0, v0, kappa, theta, xi, rho, r, T, K)
    return S0 * P1 - K * np.exp(-r * T) * P2

start = time.time()

# Compute implied volatility surface
print("Computing volatility surface...")
IV = np.zeros((len(maturities), len(strikes)))

for i, T in enumerate(maturities):
    for j, K in enumerate(strikes):
        price = heston_call_analytical(S0, v0, kappa, theta, xi, rho, r, T, K)
        IV[i, j] = implied_volatility(price, S0, K, T, r)
print("Done!")
print(f"Computation time: {time.time() - start:.2f}s")

# Interpolate NaN values using nearest neighbor
mask = np.isnan(IV)
if mask.any():
    K_grid_flat, T_grid_flat = np.meshgrid(strikes, maturities)
    points = np.array([(K_grid_flat[~mask], T_grid_flat[~mask])]).T.reshape(-1, 2)
    values = IV[~mask]
    IV[mask] = griddata(points, values, (K_grid_flat[mask], T_grid_flat[mask]), method="nearest")

# Plot volatility surface
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

K_grid, T_grid = np.meshgrid(strikes, maturities)

IV_masked = np.ma.masked_invalid(IV)

ax.plot_surface(K_grid, T_grid, IV_masked * 100, cmap='viridis', alpha=0.8)

ax.set_title("Heston Model - Implied Volatility Surface", fontsize=14)
ax.set_xlabel("Strike (K)")
ax.set_ylabel("Maturity (T)")
ax.set_zlabel("Implied Volatility (%)")

plt.tight_layout()
plt.savefig("volatility_surface.png", dpi=150, bbox_inches='tight')
plt.show()