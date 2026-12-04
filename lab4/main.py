import numpy as np
import matplotlib.pyplot as plt


# Задана функція моделі вологості ґрунту
def M(t):
    return 50.0 * np.exp(-0.1 * t) + 5.0 * np.sin(t)


# 1. Аналітична похідна: M'(t) = -5 * exp(-0.1 * t) + 5 * cos(t)
def M_exact_derivative(t):
    return -5.0 * np.exp(-0.1 * t) + 5.0 * np.cos(t)


# Центральна різницева формула для чисельного диференціювання
def central_diff(t0, h):
    return (M(t0 + h) - M(t0 - h)) / (2.0 * h)


if __name__ == "__main__":
    t0 = 1.0
    exact_val = M_exact_derivative(t0)
    print(f"1. Точне значення похідної в точці t0 = {t0}: {exact_val:.6f}\n")

    # 2. Дослідження залежності похибки від кроку h (від 1e-20 до 10^3)
    h_values = np.logspace(-20, 3, 500)
    errors = [abs(central_diff(t0, h) - exact_val) for h in h_values]

    best_idx = np.argmin(errors)
    h0 = h_values[best_idx]
    R0 = errors[best_idx]
    print(f"2. Оптимальний крок h0 = {h0:.2e}")
    print(f"   Мінімальна абсолютна похибка R0 = {R0:.2e}\n")

    # 3. Прийняти значення кроку h = 1e-3 (або 0.01 за методичкою, візьмемо 0.001)
    h_fixed = 1e-3
    h_double = 2.0 * h_fixed
    h_quadruple = 4.0 * h_fixed

    # 4-5. Обчислення значення похідної та похибки R1
    d_h = central_diff(t0, h_fixed)
    d_2h = central_diff(t0, h_double)
    d_4h = central_diff(t0, h_quadruple)

    R1 = abs(d_h - exact_val)
    print(f"3-5. При кроці h = {h_fixed}:")
    print(f"     Діюче значення D(h) = {d_h:.6f}")
    print(f"     Абсолютна похибка R1 = {R1:.2e}\n")

    # 6. Метод Рунге-Ромберга (p = 2)
    p = 2
    d_rr = d_h + (d_h - d_2h) / (2 ** p - 1)
    R2 = abs(d_rr - exact_val)
    print(f"6. Метод Рунге-Ромберга:")
    print(f"     Уточнене значення D_RR = {d_rr:.6f}")
    print(f"     Похибка R2 = {R2:.2e}\n")

    # 7. Метод Ейткена та оцінка порядку точності p
    d_eitken = (d_2h ** 2 - d_4h * d_h) / (2.0 * d_2h - (d_4h + d_h))
    R3 = abs(d_eitken - exact_val)

    p_estimated = np.log(abs((d_4h - d_2h) / (d_2h - d_h))) / np.log(2.0)
    print(f"7. Метод Ейткена:")
    print(f"     Уточнене значення D* = {d_eitken:.6f}")
    print(f"     Похибка R3 = {R3:.2e}")
    print(f"     Оцінений порядок точності p = {p_estimated:.4f}\n")

    # 8. Побудова графіків
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.loglog(h_values, errors, color='blue', linewidth=2, label='Похибка R(h)')
    plt.scatter([h0], [R0], color='red', s=80, zorder=5, label=f'Оптимальний h0={h0:.1e}')
    plt.title("Залежність похибки від кроку h")
    plt.xlabel("Крок h")
    plt.ylabel("Абсолютна похибка R")
    plt.grid(True, which="both", ls="--")
    plt.legend()

    plt.subplot(1, 2, 2)
    t_plot = np.linspace(0, 20, 200)
    plt.plot(t_plot, M(t_plot), color='green', linewidth=2, label='M(t)')
    plt.scatter([t0], [M(t0)], color='red', s=80, zorder=5, label='Точка t0 = 1.0')
    plt.title("Модель вологості ґрунту M(t)")
    plt.xlabel("Час t")
    plt.ylabel("M(t)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()