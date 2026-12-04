import math
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# Пункт 1: Задача Коші dy/dx = f(x, y), y(a) = y0 на [a, b]
# Рівняння: y' = y - x^2 + 1, y(0) = 0.5, x in [0, 2]
# Аналітичний розв'язок: y(x) = (x + 1)^2 - 0.5 * exp(x)
# =========================================================
def f(x: float, y: float) -> float:
    return y - x ** 2 + 1.0


def y_exact(x: float) -> float:
    return (x + 1.0) ** 2 - 0.5 * math.exp(x)


def rk4_step(x: float, y: float, h: float) -> float:
    k1 = f(x, y)
    k2 = f(x + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(x + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(x + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# =========================================================
# ЧАСТИНА 1: Метод прогнозу та корекції Адамса 2-го порядку
# =========================================================
def adams2_predictor_corrector(a: float, b: float, y0: float, h: float, corr_eps: float = 1e-12):
    n_steps = int(round((b - a) / h))
    xs = [a + i * h for i in range(n_steps + 1)]
    ys = [0.0] * (n_steps + 1)
    diff_pc = [0.0] * (n_steps + 1)   # y_corr - y_pred
    est_err = [0.0] * (n_steps + 1)   # -(1/6)*(y_corr - y_pred)

    ys[0] = y0
    if n_steps >= 1:
        # Стартовий вузол y1 знаходимо за допомогою методу Рунге-Кутта
        ys[1] = rk4_step(xs[0], ys[0], h)

    for n in range(1, n_steps):
        fn = f(xs[n], ys[n])
        fn_prev = f(xs[n - 1], ys[n - 1])

        # Прогноз (предикатор Адамса 2-го порядку)
        y_pred = ys[n] + 0.5 * h * (3.0 * fn - fn_prev)

        # Корекція (ітераційний коректор Адамса 2-го порядку)
        y_corr = y_pred
        for _ in range(10):
            y_next_it = ys[n] + 0.5 * h * (f(xs[n + 1], y_corr) + fn)
            if abs(y_next_it - y_corr) <= corr_eps:
                y_corr = y_next_it
                break
            y_corr = y_next_it

        ys[n + 1] = y_corr
        diff_pc[n + 1] = y_corr - y_pred
        est_err[n + 1] = -(1.0 / 6.0) * (y_corr - y_pred)

    return np.array(xs), np.array(ys), np.array(diff_pc), np.array(est_err)


# Пункт 5: Автоматичний вибір кроку h(x) для методу Адамса 2-го порядку
def adams2_adaptive(a: float, b: float, y0: float, h_init: float = 0.05, eps: float = 1e-6):
    x = a
    y = y0
    h = h_init

    xs = [x]
    ys = [y]
    hs = [h]

    # Перший крок виконуємо через РК4, щоб мати дві попередні точки для Адамса-2
    y1 = rk4_step(x, y, h)
    x += h
    y = y1
    xs.append(x)
    ys.append(y)
    hs.append(h)

    while x < b - 1e-14:
        if x + h > b:
            h = b - x

        x_prev, y_prev = xs[-2], ys[-2]
        fn = f(x, y)
        fn_prev = f(x_prev, y_prev)

        y_pred = y + 0.5 * h * (3.0 * fn - fn_prev)
        y_corr = y_pred
        for _ in range(10):
            y_it = y + 0.5 * h * (f(x + h, y_corr) + fn)
            if abs(y_it - y_corr) <= 1e-13:
                y_corr = y_it
                break
            y_corr = y_it

        local_err = abs((1.0 / 6.0) * (y_corr - y_pred))

        if local_err > eps and h > 1e-6:
            # Зменшуємо крок удвічі та перераховуємо опорний вузол через РК4
            h *= 0.5
            x_anchor = xs[-2]
            y_anchor = ys[-2]
            y_mid = rk4_step(x_anchor, y_anchor, h)
            xs[-1] = x_anchor + h
            ys[-1] = y_mid
            hs[-1] = h
            x, y = xs[-1], ys[-1]
            continue

        x_next = x + h
        xs.append(x_next)
        ys.append(y_corr)
        hs.append(h)

        # Якщо похибка занадто мала (< eps / 8), збільшуємо крок удвічі через РК4-підготовку
        if local_err < eps / 8.0 and x_next + 2.0 * h <= b:
            h_new = 2.0 * h
            y_step = rk4_step(x_next, y_corr, h_new)
            x = x_next + h_new
            y = y_step
            xs.append(x)
            ys.append(y)
            hs.append(h_new)
            h = h_new
        else:
            x, y = x_next, y_corr

    return np.array(xs), np.array(ys), np.array(hs)


# =========================================================
# ЧАСТИНА 2: Метод Рунге-Кутта 4-го порядку та правило Рунге
# =========================================================
def solve_rk4(a: float, b: float, y0: float, h: float):
    n_steps = int(round((b - a) / h))
    xs = np.array([a + i * h for i in range(n_steps + 1)])
    ys = np.zeros(n_steps + 1)
    ys[0] = y0
    for n in range(n_steps):
        ys[n + 1] = rk4_step(xs[n], ys[n], h)
    return xs, ys


def exact_error_rk4(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    y_true = np.array([y_exact(float(x)) for x in xs])
    return ys - y_true


# Пункт 8: Оцінка локальної похибки за методом Рунге: (16/15) * (y_n^{h/2} - y_n^h)
def runge_error_rk4(a: float, b: float, y0: float, h: float):
    xs_h, ys_h = solve_rk4(a, b, y0, h)
    _, ys_h2 = solve_rk4(a, b, y0, h / 2.0)
    ys_h2_coarse = ys_h2[::2]
    phi_runge = (16.0 / 15.0) * (ys_h2_coarse - ys_h)
    return xs_h, phi_runge


# Пункт 9: Автоматичний вибір кроку h(x) для методу Рунге-Кутта 4-го порядку
def rk4_adaptive(a: float, b: float, y0: float, h_init: float = 0.1, eps: float = 1e-8):
    x = a
    y = y0
    h = h_init
    k_const = 2 ** (4 + 1)  # k = 32 для s = 4

    xs = [x]
    ys = [y]
    hs = [h]

    while x < b - 1e-14:
        if x + h > b:
            h = b - x

        y_full = rk4_step(x, y, h)
        y_half = rk4_step(x, y, 0.5 * h)
        y_two_halves = rk4_step(x + 0.5 * h, y_half, 0.5 * h)

        err_est = (16.0 / 15.0) * abs(y_two_halves - y_full)

        if err_est > eps and h > 1e-7:
            h *= 0.5
            continue

        x = x + h
        y = y_two_halves
        xs.append(x)
        ys.append(y)
        hs.append(h)

        if err_est <= eps / k_const and x < b:
            h *= 2.0

    return np.array(xs), np.array(ys), np.array(hs)


if __name__ == "__main__":
    a, b, y0 = 0.0, 2.0, 0.5
    h_base = 1e-2

    print("1. Задача Коші: dy/dx = y - x^2 + 1, y(0) = 0.5 на [0, 2]")
    print("   Аналітичний розв'язок: y(x) = (x + 1)^2 - 0.5 * exp(x)\n")

    # ==========================================================
    # ЧАСТИНА 1: Адамс 2-го порядку (прогноз і корекція)
    # ==========================================================
    xs_ad, ys_ad, diff_pc, est_err_ad = adams2_predictor_corrector(a, b, y0, h=h_base)
    y_true_ad = np.array([y_exact(float(x)) for x in xs_ad])
    err_exact_ad = ys_ad - y_true_ad

    print("ЧАСТИНА 1. Метод прогнозу і корекції Адамса 2-го порядку (h = 1e-2):")
    print(f"   Макс. |y_n - y(x_n)|               = {np.max(np.abs(err_exact_ad)):.4e}")
    print(f"   Макс. |y_кор - y_пр|               = {np.max(np.abs(diff_pc)):.4e}")
    print(f"   Макс. оцінка похибки |R2_кор|      = {np.max(np.abs(est_err_ad)):.4e}")

    eps_ad = 1e-6
    xs_ad_adap, ys_ad_adap, hs_ad_adap = adams2_adaptive(a, b, y0, h_init=0.05, eps=eps_ad)
    err_ad_adap = np.max(np.abs(ys_ad_adap - np.array([y_exact(float(x)) for x in xs_ad_adap])))
    print(f"   Адаптивний крок (eps = {eps_ad:.0e}): вузлів = {len(xs_ad_adap)}, "
          f"h in [{np.min(hs_ad_adap):.4e}; {np.max(hs_ad_adap):.4e}], макс. похибка = {err_ad_adap:.4e}\n")

    # ==========================================================
    # ЧАСТИНА 2: Метод Рунге-Кутта 4-го порядку
    # ==========================================================
    xs_rk, ys_rk = solve_rk4(a, b, y0, h=h_base)
    err_exact_rk = exact_error_rk4(xs_rk, ys_rk)
    xs_runge, phi_runge = runge_error_rk4(a, b, y0, h=h_base)

    print("ЧАСТИНА 2. Метод Рунге-Кутта 4-го порядку (h = 1e-2):")
    print(f"   Макс. |y_n - y(x_n)|               = {np.max(np.abs(err_exact_rk)):.4e}")
    print(f"   Макс. похибка за Рунге |(16/15)..| = {np.max(np.abs(phi_runge)):.4e}")

    print("   Дослідження залежності похибки РК4 від величини кроку h:")
    step_list = [0.1, 0.05, 0.02, 0.01, 0.005]
    max_errs_by_step = []
    for h_test in step_list:
        xt, yt = solve_rk4(a, b, y0, h_test)
        me = float(np.max(np.abs(exact_error_rk4(xt, yt))))
        max_errs_by_step.append(me)
        print(f"      h = {h_test:<7.3f} -> max |phi_n| = {me:.4e}")

    eps_rk = 1e-8
    max_runge_now = float(np.max(np.abs(phi_runge)))
    h_opt_est = h_base * ((eps_rk / max_runge_now) ** 0.25) if max_runge_now > 0 else h_base
    print(f"   Оцінка оптимального кроку для точності {eps_rk:.0e}: h_opt ≈ {h_opt_est:.4e}")

    xs_rk_adap, ys_rk_adap, hs_rk_adap = rk4_adaptive(a, b, y0, h_init=0.1, eps=eps_rk)
    err_rk_adap = np.max(np.abs(exact_error_rk4(xs_rk_adap, ys_rk_adap)))
    print(f"   Адаптивний крок РК4 (eps = {eps_rk:.0e}): вузлів = {len(xs_rk_adap)}, "
          f"h in [{np.min(hs_rk_adap):.4e}; {np.max(hs_rk_adap):.4e}], макс. похибка = {err_rk_adap:.4e}")

    # ==========================================================
    # ПОБУДОВА ВСІХ ГРАФІКІВ (ЧАСТИНА 1 ТА ЧАСТИНА 2)
    # ==========================================================
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    # Ч.1, п.3: Локальна похибка Адамса 2 за точним розв'язком
    axes[0, 0].plot(xs_ad, err_exact_ad, color="tab:blue", linewidth=1.8)
    axes[0, 0].set_title("Ч.1 (п.3): Похибка Адамса-2 y_n - y(x_n)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("phi_n")
    axes[0, 0].grid(True)

    # Ч.1, п.4: Оцінка похибки за різницею (y_кор - y_пр)
    axes[0, 1].plot(xs_ad[1:], diff_pc[1:], color="tab:orange", label="y_кор - y_пр")
    axes[0, 1].plot(xs_ad[1:], est_err_ad[1:], "--", color="tab:red", label="-(1/6)(y_кор - y_пр)")
    axes[0, 1].set_title("Ч.1 (п.4): Оцінка похибки (y_кор - y_пр)")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("Оцінка похибки")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Ч.1, п.5: Залежність автоматичного кроку h(x) для Адамса-2
    axes[0, 2].step(xs_ad_adap, hs_ad_adap, where="post", color="tab:green", linewidth=1.8)
    axes[0, 2].set_title("Ч.1 (п.5): Автоматичний крок h(x) Адамс-2")
    axes[0, 2].set_xlabel("x")
    axes[0, 2].set_ylabel("h(x)")
    axes[0, 2].grid(True)

    # Ч.2, п.7: Локальна похибка РК4 за точним розв'язком
    axes[1, 0].plot(xs_rk, err_exact_rk, color="tab:purple", linewidth=1.8)
    axes[1, 0].set_title("Ч.2 (п.7): Похибка РК4 y_n - y(x_n)")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("phi_n")
    axes[1, 0].grid(True)

    # Ч.2, п.8: Локальна похибка РК4 за методом Рунге
    axes[1, 1].plot(xs_runge, phi_runge, color="tab:brown", linewidth=1.8)
    axes[1, 1].set_title("Ч.2 (п.8): Похибка РК4 за методом Рунге")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("phi_Рунге")
    axes[1, 1].grid(True)

    # Ч.2, п.9: Залежність автоматичного кроку h(x) для РК4
    axes[1, 2].step(xs_rk_adap, hs_rk_adap, where="post", color="tab:cyan", linewidth=1.8)
    axes[1, 2].set_title("Ч.2 (п.9): Автоматичний крок h(x) РК4")
    axes[1, 2].set_xlabel("x")
    axes[1, 2].set_ylabel("h(x)")
    axes[1, 2].grid(True)

    plt.tight_layout()
    plt.show()