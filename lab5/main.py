import math
import numpy as np
import matplotlib.pyplot as plt

# 1. Підінтегральна функція навантаження на сервер f(x)
def f(x):
    return 50.0 + 20.0 * np.sin(np.pi * x / 12.0) + 5.0 * np.exp(-0.2 * (x - 12.0) ** 2)

# 2. Точне аналітичне значення інтегралу на відрізку [a, b]
def exact_integral(a, b):
    part1 = 50.0 * (b - a)
    part2 = -20.0 * (12.0 / np.pi) * (np.cos(np.pi * b / 12.0) - np.cos(np.pi * a / 12.0))
    sqrt_k = math.sqrt(0.2)
    part3 = 5.0 * (math.sqrt(math.pi) / (2.0 * sqrt_k)) * (
        math.erf(sqrt_k * (b - 12.0)) - math.erf(sqrt_k * (a - 12.0))
    )
    return part1 + part2 + part3

# 3. Складова квадратурна формула Сімпсона (N - парне)
def simpson(a, b, N):
    if N % 2 != 0:
        raise ValueError("N повинно бути парним числом!")
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    y = f(x)
    return (h / 3.0) * (y[0] + 4.0 * np.sum(y[1:N:2]) + 2.0 * np.sum(y[2:N-1:2]) + y[N])

# 9. Адаптивний алгоритм на основі формули Сімпсона
def adaptive_simpson(a, b, delta):
    eval_count = 0

    def eval_f(x):
        nonlocal eval_count
        eval_count += 1
        return float(f(x))

    def recurse(x0, x1, f0, f_mid, f1, whole_I, tol):
        xm = 0.5 * (x0 + x1)
        xl = 0.5 * (x0 + xm)
        xr = 0.5 * (xm + x1)
        fl = eval_f(xl)
        fr = eval_f(xr)

        h = x1 - x0
        left_I = (h / 12.0) * (f0 + 4.0 * fl + f_mid)
        right_I = (h / 12.0) * (f_mid + 4.0 * fr + f1)
        two_halves = left_I + right_I

        if abs(whole_I - two_halves) <= tol:
            return two_halves
        else:
            return (
                recurse(x0, xm, f0, fl, f_mid, left_I, tol / 2.0) +
                recurse(xm, x1, f_mid, fr, f1, right_I, tol / 2.0)
            )

    mid = 0.5 * (a + b)
    fa = eval_f(a)
    fmid = eval_f(mid)
    fb = eval_f(b)
    initial_I = ((b - a) / 6.0) * (fa + 4.0 * fmid + fb)

    result = recurse(a, b, fa, fmid, fb, initial_I, delta)
    return result, eval_count


if __name__ == "__main__":
    a, b = 0.0, 24.0

    # Пункт 1: Постановка задачі
    print("1. Моделювання накопиченого навантаження на сервер:")
    print(f"   Функція: f(x) = 50 + 20*sin(pi*x/12) + 5*exp(-0.2*(x-12)^2)")
    print(f"   Інтервал часу: [{a}; {b}] год\n")

    # Пункт 2: Точне значення інтегралу
    I0 = exact_integral(a, b)
    print(f"2. Точне значення інтегралу I0 = {I0:.15f}\n")

    # Пункт 3: Демонстрація роботи складової формули Сімпсона
    N_demo = 10
    I_demo = simpson(a, b, N_demo)
    print(f"3. Перевірка формули Сімпсона при N = {N_demo}:")
    print(f"   I({N_demo}) = {I_demo:.15f}, похибка = {abs(I_demo - I0):.2e}\n")

    # Пункт 4: Дослідження залежності похибки від N = 10..1000 (крок 2)
    N_values = np.arange(10, 1002, 2)
    errors_N = np.array([abs(simpson(a, b, int(N)) - I0) for N in N_values])

    target_eps = 1e-12
    valid_indices = np.where(errors_N <= target_eps)[0]
    if len(valid_indices) > 0:
        idx_opt = valid_indices[0]
        N_opt = int(N_values[idx_opt])
        eps_opt = errors_N[idx_opt]
    else:
        idx_opt = int(np.argmin(errors_N))
        N_opt = int(N_values[idx_opt])
        eps_opt = errors_N[idx_opt]

    print(f"4. Оптимальне розбиття N_opt (для eps <= 1e-12): N_opt = {N_opt}")
    print(f"   Досягнута похибка eps_opt = {eps_opt:.2e}\n")

    # Пункт 5: Вибір N0 ≈ N_opt / 10, кратним 8 (мінімум 16, щоб N0/4 >= 4)
    N0 = max(16, int(round((N_opt / 10.0) / 8.0) * 8))
    I_N0 = simpson(a, b, N0)
    eps0 = abs(I_N0 - I0)
    print(f"5. Обране N0 (кратне 8, ≈ N_opt/10): N0 = {N0}")
    print(f"   I(N0) = {I_N0:.15f}")
    print(f"   Похибка eps0 = {eps0:.2e}\n")

    # Пункт 6: Метод Рунге-Ромберга (для N0 та N0/2)
    I_N0_2 = simpson(a, b, N0 // 2)
    I_R = I_N0 + (I_N0 - I_N0_2) / 15.0
    epsR = abs(I_R - I0)
    print(f"6. Метод Рунге-Ромберга (N0={N0}, N0/2={N0//2}):")
    print(f"   I_R  = {I_R:.15f}")
    print(f"   Похибка epsR = {epsR:.2e}\n")

    # Пункт 7: Метод Ейткена (для N0, N0/2, N0/4) та порядок методу p
    I_N0_4 = simpson(a, b, N0 // 4)
    denom = 2.0 * I_N0_2 - (I_N0 + I_N0_4)
    I_E = (I_N0_2 ** 2 - I_N0 * I_N0_4) / denom
    p_est = (1.0 / math.log(2.0)) * math.log(abs((I_N0_4 - I_N0_2) / (I_N0_2 - I_N0)))
    epsE = abs(I_E - I0)
    print(f"7. Метод Ейткена (N0={N0}, N0/2={N0//2}, N0/4={N0//4}):")
    print(f"   I_E  = {I_E:.15f}")
    print(f"   Оцінений порядок точності p = {p_est:.4f}")
    print(f"   Похибка epsE = {epsE:.2e}\n")

    # Пункт 8: Порівняльний аналіз похибок
    print("8. Аналіз зміни похибки при N0 =", N0)
    print(f"   Базова формула Сімпсона (eps0): {eps0:.2e}")
    print(f"   Метод Рунге-Ромберга (epsR):    {epsR:.2e} (покращення у {eps0/epsR:.1f} разів)")
    print(f"   Метод Ейткена (epsE):           {epsE:.2e} (покращення у {eps0/epsE:.1f} разів)\n")

    # Пункт 9: Адаптивний алгоритм та дослідження від параметра delta
    deltas = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
    adapt_errors = []
    adapt_evals = []

    print("9. Дослідження адаптивного алгоритму:")
    print(f"   {'delta':<12} | {'I_adapt':<20} | {'Похибка eps':<14} | {'Обчислень f(x)'}")
    print("   " + "-" * 68)
    for d in deltas:
        I_ad, count = adaptive_simpson(a, b, d)
        err = abs(I_ad - I0)
        adapt_errors.append(err)
        adapt_evals.append(count)
        print(f"   {d:<12.0e} | {I_ad:<20.15f} | {err:<14.2e} | {count}")

    # Побудова графіків (сітка 2x2)
    plt.figure(figsize=(13, 9))

    # Графік 1: Функція навантаження f(x)
    plt.subplot(2, 2, 1)
    x_plot = np.linspace(a, b, 300)
    plt.plot(x_plot, f(x_plot), color='tab:blue', linewidth=2, label='f(x)')
    plt.fill_between(x_plot, f(x_plot), alpha=0.15, color='tab:blue')
    plt.title("1. Навантаження на сервер f(x)")
    plt.xlabel("Час, x (год)")
    plt.ylabel("Навантаження, f(x)")
    plt.grid(True)
    plt.legend()

    # Графік 2: Залежність похибки формули Сімпсона від N
    plt.subplot(2, 2, 2)
    plt.semilogy(N_values, errors_N, color='purple', linewidth=1.8, label='Похибка ε(N)')
    plt.axhline(y=target_eps, color='gray', linestyle='--', label='Поріг 1e-12')
    plt.scatter([N_opt], [eps_opt], color='red', zorder=5, label=f'N_opt = {N_opt}')
    plt.title("2. Точність формули Сімпсона ε(N)")
    plt.xlabel("Число розбиттів N")
    plt.ylabel("Абсолютна похибка ε")
    plt.grid(True, which="both", ls="--")
    plt.legend()

    # Графік 3: Залежність похибки адаптивного алгоритму від delta
    plt.subplot(2, 2, 3)
    plt.loglog(deltas, adapt_errors, marker='o', color='green', linewidth=2, label='Фактична похибка ε')
    plt.loglog(deltas, deltas, color='red', linestyle=':', label='Лінія ε = δ')
    plt.title("3. Адаптивний алгоритм: похибка ε від δ")
    plt.xlabel("Параметр точності δ")
    plt.ylabel("Абсолютна похибка ε")
    plt.grid(True, which="both", ls="--")
    plt.legend()

    # Графік 4: Кількість викликів функції f(x) від delta
    plt.subplot(2, 2, 4)
    plt.semilogx(deltas, adapt_evals, marker='s', color='darkorange', linewidth=2, label='Кількість викликів f(x)')
    plt.title("4. Обчислювальні витрати адаптивного алгоритму")
    plt.xlabel("Параметр точності δ")
    plt.ylabel("Кількість обчислень f(x)")
    plt.grid(True, which="both", ls="--")
    plt.legend()

    plt.tight_layout()
    plt.show()