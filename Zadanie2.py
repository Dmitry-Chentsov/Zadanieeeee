import math
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

C_LIGHT = 299_792_458.0  #скорость света

@dataclass
class DipoleParams:
    f_hz: float
    two_l_over_lambda: float

class ThinDipolePattern:
    #Расчёт F(θ), Dmax и D(θ)
    def __init__(self, params: DipoleParams):
        self.f = float(params.f_hz)
        self.two_l_over_lambda = float(params.two_l_over_lambda)
        self.lambda_ = C_LIGHT / self.f
        self.k = 2.0 * math.pi / self.lambda_
        self.l = (self.two_l_over_lambda / 2.0) * self.lambda_
        self.kl = self.k * self.l

    def _field_factor(self, theta: np.ndarray) -> np.ndarray:
        numer = np.cos(self.kl * np.cos(theta)) - np.cos(self.kl)
        denom = np.sin(theta)
        out = np.empty_like(theta, dtype=float)

        small = np.isclose(denom, 0.0, atol=1e-12)
        large = ~small

        out[large] = np.abs(numer[large] / denom[large])

        eps = np.maximum(theta[small], 1e-12)
        out[small] = np.abs((self.kl * eps / 2.0) * np.sin(self.kl))
        return out

    def compute_F(self, n_points: int = 2001):
        theta = np.linspace(1e-8, math.pi - 1e-8, n_points)
        factor = self._field_factor(theta)
        F = factor / np.max(factor)
        return theta, F

    def compute_Dmax(self, F: np.ndarray, theta: np.ndarray) -> float:
        integrand = (F**2) * np.sin(theta)
        integral = np.trapezoid(integrand, theta)
        return 2.0 / integral

    def compute_D(self, F: np.ndarray, Dmax: float) -> np.ndarray:
        return (F**2) * Dmax

def load_farfield_txt(path: str):
    #Загрузка данных ЭМ-модели из текстового файла.
    data = np.loadtxt(path)
    theta_deg = data[:,0]
    D_lin = data[:,1]
    theta_rad = np.deg2rad(theta_deg)
    return theta_rad, D_lin

def plot_all(theta, D_lin, D_db,
             theta_sim=None, D_lin_sim=None):
    #1. Декартовый график (разы)
    plt.figure(figsize=(7,5))
    plt.plot(theta, D_lin, label='Аналитика (разы)', lw=1.6)
    if theta_sim is not None and D_lin_sim is not None:
        plt.plot(theta_sim, D_lin_sim, '--', label='ЭМ-модель (разы)')
    plt.xlabel('θ, рад')
    plt.ylabel('D (разы)')
    plt.title('Диаграмма направленности (декартовая, разы)')
    plt.grid(True, ls=':')
    plt.legend()
    plt.show()

    #2. Декартовый график (дБ)
    plt.figure(figsize=(7,5))
    plt.plot(theta, D_db, label='Аналитика (дБ)', lw=1.6)
    if theta_sim is not None and D_lin_sim is not None:
        plt.plot(theta_sim, 10*np.log10(np.maximum(D_lin_sim,1e-12)),
                 '--', label='ЭМ-модель (дБ)')
    plt.xlabel('θ, рад')
    plt.ylabel('D (дБ)')
    plt.title('Диаграмма направленности (декартовая, дБ)')
    plt.grid(True, ls=':')
    plt.legend()
    plt.show()

    #3. Полярный график (разы)
    plt.figure(figsize=(6,6))
    ax = plt.subplot(111, projection='polar')
    ax.plot(theta, D_lin, label='Аналитика (разы)')
    if theta_sim is not None and D_lin_sim is not None:
        ax.plot(theta_sim, D_lin_sim, '--', label='ЭМ-модель (разы)')
    ax.set_title('Полярная диаграмма (разы)')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.grid(True, ls=':')
    ax.legend(loc='upper right')
    plt.show()

    #4. Полярный график (дБ)
    plt.figure(figsize=(6,6))
    ax = plt.subplot(111, projection='polar')
    ax.plot(theta, D_db, label='Аналитика (дБ)')
    if theta_sim is not None and D_lin_sim is not None:
        ax.plot(theta_sim, 10*np.log10(np.maximum(D_lin_sim,1e-12)),
                 '--', label='ЭМ-модель (дБ)')
    ax.set_title('Полярная диаграмма (дБ)')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.grid(True, ls=':')
    ax.legend(loc='upper right')
    plt.show()

def main():
    #Параметры из варианта:
    params = DipoleParams(f_hz=10.5e9, two_l_over_lambda=0.9)
    model = ThinDipolePattern(params)

    theta, F = model.compute_F()
    Dmax = model.compute_Dmax(F, theta)
    Dmax_db = 10.0 * math.log10(Dmax)
    D_lin = model.compute_D(F, Dmax)
    D_db = 10.0 * np.log10(np.maximum(D_lin, 1e-12))

    print(f"f = {params.f_hz/1e9:.3f} ГГц, 2l/λ = {params.two_l_over_lambda:.3f}")
    print(f"Dmax = {Dmax:.6f} (разы)")
    print(f"Dmax = {Dmax_db:.3f} дБ")

    #Загрузка данных ЭМ-модели из txt
    em_file = r"C:\farfield.txt"
    try:
        theta_sim, D_lin_sim = load_farfield_txt(em_file)
    except Exception as e:
        print(f"Не удалось загрузить файл ЭМ-модели: {e}")
        theta_sim, D_lin_sim = None, None

    plot_all(theta, D_lin, D_db, theta_sim, D_lin_sim)

if __name__ == "__main__":
    main()