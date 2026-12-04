import os
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def exploratory_search(func, base_x: np.ndarray, step: np.ndarray, q: float, eps1: float, allow_step_shrink: bool = True):
    x = base_x.copy()
    step = step.copy()
    f_curr = func(x)
    n = len(x)

    for i in range(n):
        while True:
            improved = False
            for sign in (1.0, -1.0):
                trial = x.copy()
                trial[i] += sign * step[i]
                f_trial = func(trial)
                if f_trial < f_curr:
                    x = trial
                    f_curr = f_trial
                    improved = True
                    break

            if improved:
                break

            if not allow_step_shrink:
                break

            step[i] /= q
            if step[i] < eps1:
                step[i] = 0.0
                break

    return x, step, f_curr


def hooke_jeeves(
    func,
    x0: list[float],
    delta_x: list[float],
    q: float = 2.0,
    p: float = 2.0,
    eps1: float = 1e-8,
    eps2: float = 1e-12,
    max_iter: int = 5000,
):
    x_base = np.array(x0, dtype=float)
    step = np.array(delta_x, dtype=float)
    trajectory = [x_base.copy()]
    steps_count = 0

    for k in range(1, max_iter + 1):
        x_exp, step, f_exp = exploratory_search(func, x_base, step, q, eps1, allow_step_shrink=True)

        if np.allclose(x_exp, x_base, atol=0.0, rtol=0.0):
            # Усі координати не покращились навіть після зменшення кроку
            if np.linalg.norm(step) < eps1:
                break
            continue

        trajectory.append(x_exp.copy())
        steps_count += 1

        f_base = func(x_base)
        if np.linalg.norm(step) < eps1 and abs(f_exp - f_base) < eps2:
            x_base = x_exp
            break

        # Пошук по зразку
        while True:
            x_pattern = x_exp + p * (x_exp - x_base)
            x_after_pattern, _, f_after = exploratory_search(
                func, x_pattern, step, q, eps1, allow_step_shrink=False
            )

            if f_after < f_exp:
                x_base = x_exp.copy()
                x_exp = x_after_pattern.copy()
                f_exp = f_after
                trajectory.append(x_exp.copy())
                steps_count += 1

                if abs(func(x_base) - f_exp) < eps2 and np.linalg.norm(step) < eps1:
                    break
            else:
                x_base = x_exp.copy()
                break

        if np.linalg.norm(step) < eps1 and abs(func(x_base) - f_base) < eps2:
            break

    return x_base, func(x_base), steps_count, trajectory


# Пункт 3: Тестова цільова функція Розенброка
def rosenbrock(x: np.ndarray) -> float:
    return 100.0 * (x[0] ** 2 - x[1]) ** 2 + (x[0] - 1.0) ** 2


# Пункт 1 та 4: Система нелінійних рівнянь (m = 2) та цільова функція Phi(X)
def f1(x1: float, x2: float) -> float:
    return x1 ** 2 + x2 ** 2 - 4.0


def f2(x1: float, x2: float) -> float:
    return x1 - x2 - 1.0


def phi_system(x: np.ndarray) -> float:
    v1 = f1(float(x[0]), float(x[1]))
    v2 = f2(float(x[0]), float(x[1]))
    return v1 ** 2 + v2 ** 2


if __name__ == "__main__":
    # 3. Тестування методу Хука-Дживса на функції Розенброка
    x_ros, f_ros, steps_ros, _ = hooke_jeeves(
        rosenbrock,
        x0=[-1.2, 0.0],
        delta_x=[0.2, 0.2],
        q=2.0,
        p=2.0,
        eps1=1e-8,
        eps2=1e-12,
    )
    print("3. Тест на функції Розенброка (X0 = (-1.2, 0.0)):")
    print(f"   Мінімум у точці X* = ({x_ros[0]:.10f}, {x_ros[1]:.10f}), f(X*) = {f_ros:.3e}, кроків: {steps_ros}\n")

    # 1, 4, 5. Розв'язок системи нелінійних рівнянь через Phi(X)
    x0_sys = [1.5, 0.5]
    delta_sys = [0.2, 0.2]
    q_val, p_val = 2.0, 2.0
    eps1_val, eps2_val = 1e-8, 1e-12

    x_sol, phi_sol, steps_sys, traj = hooke_jeeves(
        phi_system,
        x0=x0_sys,
        delta_x=delta_sys,
        q=q_val,
        p=p_val,
        eps1=eps1_val,
        eps2=eps2_val,
    )

    traj_file = os.path.join(BASE_DIR, "trajectory.txt")
    with open(traj_file, "w", encoding="utf-8") as f:
        f.write("step\tx1\t\tx2\t\tPhi(x1,x2)\n")
        for idx, pt in enumerate(traj):
            f.write(f"{idx}\t{pt[0]:.12f}\t{pt[1]:.12f}\t{phi_system(pt):.6e}\n")

    print("1, 4–5. Система нелінійних рівнянь: f1(x1, x2) = x1^2 + x2^2 - 4 = 0, f2(x1, x2) = x1 - x2 - 1 = 0")
    print(f"   Початкове наближення X0 = ({x0_sys[0]}, {x0_sys[1]}), q = {q_val}, p = {p_val}, eps1 = {eps1_val:.0e}, eps2 = {eps2_val:.0e}")
    print(f"   Знайдений розв'язок X* = ({x_sol[0]:.10f}, {x_sol[1]:.10f})")
    print(f"   Phi(X*) = {phi_sol:.3e}, f1(X*) = {f1(x_sol[0], x_sol[1]):.3e}, f2(X*) = {f2(x_sol[0], x_sol[1]):.3e}")
    print(f"   Число кроків на траєкторії спуску: {steps_sys} (точок у траєкторії: {len(traj)})")
    print(f"   Координати траєкторії записано у файл: '{os.path.basename(traj_file)}'")

    # 1. Побудова графіків рівнянь системи та траєкторії спуску
    plt.figure(figsize=(11, 4.8))

    plt.subplot(1, 2, 1)
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    plt.plot(2.0 * np.cos(theta), 2.0 * np.sin(theta), label="x1^2 + x2^2 - 4 = 0", linewidth=2)
    x1_line = np.linspace(-2.5, 2.5, 200)
    plt.plot(x1_line, x1_line - 1.0, label="x1 - x2 - 1 = 0", linewidth=2)
    plt.scatter([x0_sys[0]], [x0_sys[1]], color="orange", zorder=5, label="X^(0)")
    plt.scatter([x_sol[0]], [x_sol[1]], color="red", zorder=6, label="Розв'язок X*")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Графіки рівнянь системи")
    plt.xlabel("x1")
    plt.ylabel("x2")

    plt.subplot(1, 2, 2)
    traj_arr = np.array(traj)
    g1 = np.linspace(-2.5, 2.5, 160)
    g2 = np.linspace(-2.5, 2.5, 160)
    G1, G2 = np.meshgrid(g1, g2)
    Z = (G1 ** 2 + G2 ** 2 - 4.0) ** 2 + (G1 - G2 - 1.0) ** 2
    plt.contour(G1, G2, Z, levels=25, cmap="viridis")
    plt.plot(traj_arr[:, 0], traj_arr[:, 1], "o-", color="red", markersize=4, linewidth=1.5, label="Траєкторія спуску")
    plt.scatter([x_sol[0]], [x_sol[1]], color="black", zorder=6, label="Мінімум Phi(X)")
    plt.grid(True)
    plt.legend()
    plt.title("Траєкторія спуску методу Хука-Дживса")
    plt.xlabel("x1")
    plt.ylabel("x2")

    plt.tight_layout()
    plt.show()