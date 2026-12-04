import math
import os
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def F(x: float) -> float:
    return math.sin(2.0 * x) - 0.3 * x + 0.2


def dF(x: float) -> float:
    return 2.0 * math.cos(2.0 * x) - 0.3


def d2F(x: float) -> float:
    return -4.0 * math.sin(2.0 * x)


def tabulate_function(a: float, b: float, h: float, filename: str):
    xs = [round(a + i * h, 10) for i in range(int(round((b - a) / h)) + 1)]
    ys = [F(x) for x in xs]
    with open(filename, "w", encoding="utf-8") as f:
        f.write("x\t\tF(x)\n")
        for x, y in zip(xs, ys):
            f.write(f"{x:10.4f}\t{y:14.8f}\n")
    return xs, ys


def find_initial_roots(xs, ys):
    inc_root = dec_root = None
    for i in range(len(xs) - 1):
        y1, y2 = ys[i], ys[i + 1]
        if y1 * y2 <= 0.0 and y1 != y2:
            x_cross = xs[i] - y1 * (xs[i + 1] - xs[i]) / (y2 - y1)
            if y1 < 0.0 and y2 >= 0.0 and inc_root is None:
                inc_root = x_cross
            elif y1 > 0.0 and y2 <= 0.0 and dec_root is None:
                dec_root = x_cross
    return inc_root, dec_root


def converged(x_prev: float, x_curr: float, eps: float) -> bool:
    return abs(F(x_curr)) < eps and abs(x_curr - x_prev) < eps


def solve_simple_iteration(x0: float, eps: float = 1e-10, max_iter: int = 1000):
    x = x0
    for k in range(1, max_iter + 1):
        df = dF(x)
        tau = -0.3 / df if abs(df) > 1e-3 else -0.2
        x_next = x + tau * F(x)
        if converged(x, x_next, eps):
            return x_next, k, True
        x = x_next
    return x, max_iter, False


def solve_newton(x0: float, eps: float = 1e-10, max_iter: int = 200):
    x = x0
    for k in range(1, max_iter + 1):
        x_next = x - F(x) / dF(x)
        if converged(x, x_next, eps):
            return x_next, k, True
        x = x_next
    return x, max_iter, False


def solve_chebyshev(x0: float, eps: float = 1e-10, max_iter: int = 200):
    x = x0
    for k in range(1, max_iter + 1):
        fx, dfx, d2fx = F(x), dF(x), d2F(x)
        x_next = x - fx / dfx - 0.5 * (fx ** 2) * d2fx / (dfx ** 3)
        if converged(x, x_next, eps):
            return x_next, k, True
        x = x_next
    return x, max_iter, False


def solve_chord(x0: float, eps: float = 1e-10, max_iter: int = 200):
    x_prev, x_curr = x0 - 0.1, x0
    for k in range(1, max_iter + 1):
        f_prev, f_curr = F(x_prev), F(x_curr)
        x_next = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        if converged(x_curr, x_next, eps):
            return x_next, k, True
        x_prev, x_curr = x_curr, x_next
    return x_curr, max_iter, False


def solve_parabolas(x0: float, eps: float = 1e-10, max_iter: int = 200):
    x2, x1, x0_cur = x0 - 0.2, x0 - 0.1, x0
    for k in range(1, max_iter + 1):
        f2, f1, f0_v = F(x2), F(x1), F(x0_cur)
        d1 = (f1 - f2) / (x1 - x2)
        d2 = (f0_v - f1) / (x0_cur - x1)
        a_div = (d2 - d1) / (x0_cur - x2)
        b_div = d2 + a_div * (x0_cur - x1)
        disc = b_div ** 2 - 4.0 * a_div * f0_v
        sqrt_disc = math.sqrt(disc) if disc >= 0 else abs(b_div)
        c1 = (-b_div + sqrt_disc) / (2.0 * a_div)
        c2 = (-b_div - sqrt_disc) / (2.0 * a_div)
        x_next = x0_cur + (c1 if abs(c1) < abs(c2) else c2)
        if converged(x0_cur, x_next, eps):
            return x_next, k, True
        x2, x1, x0_cur = x1, x0_cur, x_next
    return x0_cur, max_iter, False


def solve_inverse_interpolation(x0: float, eps: float = 1e-10, max_iter: int = 200):
    x_a, x_b, x_c = x0 - 0.2, x0 - 0.1, x0
    for k in range(1, max_iter + 1):
        ya, yb, yc = F(x_a), F(x_b), F(x_c)
        x_next = (
            (yb * yc / ((ya - yb) * (ya - yc))) * x_a
            + (ya * yc / ((yb - ya) * (yb - yc))) * x_b
            + (ya * yb / ((yc - ya) * (yc - yb))) * x_c
        )
        if converged(x_c, x_next, eps):
            return x_next, k, True
        x_a, x_b, x_c = x_b, x_c, x_next
    return x_c, max_iter, False


def read_polynomial_coeffs(filename: str) -> list[float]:
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return [float(v) for v in lines[1].split()]


def eval_polynomial(coeffs_desc: list[float], x: float) -> float:
    res = 0.0
    for c in coeffs_desc:
        res = res * x + c
    return res


def horner_val_deriv(coeffs_desc: list[float], x: float):
    b, c = coeffs_desc[0], 0.0
    for k in range(1, len(coeffs_desc)):
        c = c * x + b
        b = b * x + coeffs_desc[k]
    return b, c


def newton_horner(coeffs_desc: list[float], x0: float, eps: float = 1e-12, max_iter: int = 200):
    x = x0
    for k in range(1, max_iter + 1):
        px, dpx = horner_val_deriv(coeffs_desc, x)
        x_next = x - px / dpx
        p_next, _ = horner_val_deriv(coeffs_desc, x_next)
        if abs(p_next) < eps and abs(x_next - x) < eps:
            return x_next, k, True
        x = x_next
    return x, max_iter, False


def lin_complex_roots(coeffs_desc: list[float], alpha0: float = 0.8, beta0: float = 1.8, eps: float = 1e-12, max_iter: int = 2000):
    a = list(reversed(coeffs_desc))  # [a_0, a_1, ..., a_m]
    m = len(a) - 1
    if m < 2:
        raise ValueError("Степінь многочлена має бути не менше 2.")

    alpha, beta = float(alpha0), float(beta0)

    for k in range(1, max_iter + 1):
        p = -2.0 * alpha
        q = alpha ** 2 + beta ** 2

        b = [0.0] * (m + 1)
        b[m] = a[m]
        if m - 1 >= 0:
            b[m - 1] = a[m - 1] - p * b[m]
        for i in range(m - 2, -1, -1):
            b[i] = a[i] - p * b[i + 1] - q * b[i + 2]

        r0 = b[0]
        r1 = b[1]

        if abs(b[2]) < 1e-15:
            return alpha, beta, k, False

        q_target = q + r0 / b[2]
        p_target = p + (r1 - (r0 / b[2]) * (b[3] if m >= 3 else 0.0)) / b[2]

        diff_pq = abs(q_target - q) + abs(p_target - p)
        relax = 1.0 if diff_pq < 0.2 else 0.35

        q_new = q + relax * (q_target - q)
        p_new = p + relax * (p_target - p)

        alpha_new = -0.5 * p_new
        disc = q_new - alpha_new ** 2
        if disc < 0.0:
            q_new = alpha_new ** 2 + max(beta ** 2 * 0.5, 1e-3)
            disc = q_new - alpha_new ** 2
        beta_new = math.sqrt(disc)

        if abs(alpha_new - alpha) <= eps and abs(beta_new - beta) <= eps and abs(r0) <= eps and abs(r1) <= eps:
            return alpha_new, beta_new, k, True

        alpha, beta = alpha_new, beta_new

    return alpha, beta, max_iter, False


if __name__ == "__main__":
    a, b, h, eps = -3.0, 3.0, 0.1, 1e-10
    xs_tab, ys_tab = tabulate_function(a, b, h, os.path.join(BASE_DIR, "tabulation.txt"))
    x0_inc, x0_dec = find_initial_roots(xs_tab, ys_tab)
    print(f"1. Табуляція виконана. Корінь при зростанні x0 ≈ {x0_inc:.6f}, при спаданні x0 ≈ {x0_dec:.6f}\n")

    methods = [
        ("Проста ітерація", solve_simple_iteration),
        ("Ньютон", solve_newton),
        ("Чебишев", solve_chebyshev),
        ("Хорди", solve_chord),
        ("Параболи", solve_parabolas),
        ("Зворотна інтерполяція", solve_inverse_interpolation),
    ]

    for title, x_init in [("Корінь 1 (зростання)", x0_inc), ("Корінь 2 (спадання)", x0_dec)]:
        print(f"2–4. {title} (x0 = {x_init:.6f}, eps = {eps:.0e}):")
        for name, fn in methods:
            root, iters, ok = fn(x_init, eps=eps)
            print(f"   {name:<24} | x* = {root:.12f} | |F(x*)| = {abs(F(root)):.2e} | ітерацій: {iters} ({ok})")
        print()

    poly_file = os.path.join(BASE_DIR, "polynomial_coeffs.txt")
    with open(poly_file, "w", encoding="utf-8") as f:
        f.write("3\n1 -3 7 -5\n")
    coeffs = read_polynomial_coeffs(poly_file)
    print(f"5–7. Многочлен {coeffs}, P(1) = {eval_polynomial(coeffs, 1.0):.2e}")

    r_root, r_iters, _ = newton_horner(coeffs, x0=1.5)
    print(f"8. Ньютон + Горнер: дійсний корінь x* = {r_root:.12f}, ітерацій: {r_iters}")

    al, be, c_iters, _ = lin_complex_roots(coeffs)
    print(f"9. Метод Ліна: комплексні корені {al:.12f} ± {be:.12f}i, ітерацій: {c_iters}")

    plt.figure(figsize=(11, 4.5))
    plt.subplot(1, 2, 1)
    xp = np.linspace(a, b, 400)
    plt.plot(xp, [F(v) for v in xp], label="F(x)")
    plt.axhline(0, color="black", lw=1)
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    qp = np.linspace(-1, 3, 300)
    plt.plot(qp, [eval_polynomial(coeffs, v) for v in qp], color="green", label="P(x)")
    plt.axhline(0, color="black", lw=1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()