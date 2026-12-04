import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_diagonally_dominant_system(n: int = 100, x_val: float = 2.5, seed: int = 42):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-10.0, 10.0, size=(n, n))
    A = raw.copy()

    off_diag_sum = np.sum(np.abs(raw), axis=1) - np.abs(np.diag(raw))
    # Строге діагональне переважання: a_ii > sum_{j != i} |a_ij|
    np.fill_diagonal(A, off_diag_sum + rng.uniform(10.0, 20.0, size=n))

    x_exact = np.full(n, x_val, dtype=float)
    B = mat_vec_mul(A, x_exact)

    matrix_path = os.path.join(BASE_DIR, "matrix_A.txt")
    vector_path = os.path.join(BASE_DIR, "vector_B.txt")

    with open(matrix_path, "w", encoding="utf-8") as f_mat:
        f_mat.write(f"{n}\n")
        for i in range(n):
            f_mat.write(" ".join(f"{val:.12f}" for val in A[i]) + "\n")

    with open(vector_path, "w", encoding="utf-8") as f_vec:
        f_vec.write(f"{n}\n")
        for val in B:
            f_vec.write(f"{val:.12f}\n")

    return matrix_path, vector_path, x_exact


# 1. Зчитування матриці A з текстового файлу
def read_matrix_from_file(filename: str) -> np.ndarray:
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    n = int(lines[0])
    data = np.fromstring(" ".join(lines[1:n + 1]), sep=" ", dtype=float)
    return data.reshape((n, n))


# 2. Зчитування вектора B з текстового файлу
def read_vector_from_file(filename: str) -> np.ndarray:
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    n = int(lines[0])
    data = np.fromstring(" ".join(lines[1:n + 1]), sep=" ", dtype=float)
    return data[:n]


# 3. Обчислення добутку матриці на вектор
def mat_vec_mul(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    return A @ x


# 4. Обчислення норми вектора (максимальна / чебишевська норма ||v||_inf)
def vec_norm(v: np.ndarray) -> float:
    return float(np.max(np.abs(v)))


# 5. Обчислення норми матриці (за замовчуванням ||A||_inf = max_i sum_j |a_ij|)
def mat_norm(A: np.ndarray, norm_type: str = "inf") -> float:
    if norm_type == "inf":
        return float(np.max(np.sum(np.abs(A), axis=1)))
    elif norm_type == "1":
        return float(np.max(np.sum(np.abs(A), axis=0)))
    elif norm_type == "fro":
        return float(np.linalg.norm(A, ord="fro"))
    else:
        raise ValueError("Невідомий тип норми матриці. Використовуйте 'inf', '1' або 'fro'.")


# 6. Метод простої ітерації: X^(k+1) = (E - tau * A) * X^(k) + tau * f
def solve_simple_iteration(A: np.ndarray, f: np.ndarray, x0: np.ndarray, eps: float = 1e-14, max_iter: int = 50000):
    norm_A = mat_norm(A, norm_type="inf")
    max_diag = float(np.max(np.abs(np.diag(A))))
    tau = min(1.0 / max_diag, 1.0 / norm_A)
    x = x0.copy()
    iterations = 0

    for k in range(1, max_iter + 1):
        iterations = k
        Ax = mat_vec_mul(A, x)
        x_next = x - tau * (Ax - f)

        if not np.all(np.isfinite(x_next)):
            raise OverflowError(f"Розбіжність методу простої ітерації на ітерації {k}.")

        diff_norm = vec_norm(x_next - x)
        x = x_next

        if diff_norm <= eps:
            res_norm = vec_norm(mat_vec_mul(A, x) - f)
            if res_norm <= eps:
                break

    return x, iterations, tau


# 7. Метод Якобі: x_i^(k+1) = (f_i - sum_{j != i} a_ij * x_j^(k)) / a_ii
def solve_jacobi(A: np.ndarray, f: np.ndarray, x0: np.ndarray, eps: float = 1e-14, max_iter: int = 50000):
    n = A.shape[0]
    diag = np.diag(A)
    off_diag = A.copy()
    np.fill_diagonal(off_diag, 0.0)

    x = x0.copy()
    iterations = 0

    for k in range(1, max_iter + 1):
        iterations = k
        x_next = (f - mat_vec_mul(off_diag, x)) / diag
        diff_norm = vec_norm(x_next - x)
        x = x_next

        if diff_norm <= eps:
            res_norm = vec_norm(mat_vec_mul(A, x) - f)
            if res_norm <= eps:
                break

    return x, iterations


# 8. Метод Зейделя: використовує вже оновлені компоненти x_j^(k+1) для j < i
def solve_seidel(A: np.ndarray, f: np.ndarray, x0: np.ndarray, eps: float = 1e-14, max_iter: int = 50000):
    n = A.shape[0]
    x = x0.copy()
    iterations = 0

    for k in range(1, max_iter + 1):
        iterations = k
        x_prev = x.copy()
        for i in range(n):
            s1 = float(np.dot(A[i, :i], x[:i]))
            s2 = float(np.dot(A[i, i + 1:], x_prev[i + 1:]))
            x[i] = (float(f[i]) - s1 - s2) / float(A[i, i])

        diff_norm = vec_norm(x - x_prev)
        if diff_norm <= eps:
            res_norm = vec_norm(mat_vec_mul(A, x) - f)
            if res_norm <= eps:
                break

    return x, iterations


if __name__ == "__main__":
    n = 100
    x_given_val = 2.5
    eps0 = 1e-14

    # Пункт 1: Генерація матриці A з діагональним переважанням та вектора B у текстові файли
    mat_file, vec_file, x_true = generate_diagonally_dominant_system(n=n, x_val=x_given_val, seed=42)
    print(f"1. Згенеровано матрицю {n}x{n} з діагональним переважанням та вектор B (для x_i = {x_given_val}).")
    print(f"   Збережено у файли: '{os.path.basename(mat_file)}', '{os.path.basename(vec_file)}'\n")

    # Пункт 2: Зчитування A і B та обчислення норм
    A_read = read_matrix_from_file(mat_file)
    B_read = read_vector_from_file(vec_file)
    norm_A_inf = mat_norm(A_read, "inf")
    print(f"2. Зчитано A та B. Норма матриці ||A||_inf = {norm_A_inf:.6f}\n")

    # Пункт 3: Початкове наближення x_i^(0) = 1.0
    x0 = np.ones(n, dtype=float)
    print(f"3. Задано початкове наближення x_i^(0) = 1.0 (для всіх i=1..{n}).\n")

    # Пункт 4: Розв'язання методами простої ітерації, Якобі та Зейделя з точністю eps0 = 1e-14
    x_si, iter_si, tau_used = solve_simple_iteration(A_read, B_read, x0, eps=eps0)
    err_si_exact = vec_norm(x_si - x_true)
    res_si = vec_norm(mat_vec_mul(A_read, x_si) - B_read)

    x_jac, iter_jac = solve_jacobi(A_read, B_read, x0, eps=eps0)
    err_jac_exact = vec_norm(x_jac - x_true)
    res_jac = vec_norm(mat_vec_mul(A_read, x_jac) - B_read)

    x_sei, iter_sei = solve_seidel(A_read, B_read, x0, eps=eps0)
    err_sei_exact = vec_norm(x_sei - x_true)
    res_sei = vec_norm(mat_vec_mul(A_read, x_sei) - B_read)

    print(f"4. Результати ітераційних методів (eps0 = {eps0:.0e}):\n")
    print(f"   [Метод простої ітерації, tau = {tau_used:.6e}]")
    print(f"     Кількість ітерацій: {iter_si}")
    print(f"     Перші 5 компонент: {np.round(x_si[:5], 12)}")
    print(f"     Відхилення від точного розв'язку: {err_si_exact:.2e}, нев'язка ||AX-B||_inf: {res_si:.2e}\n")

    print(f"   [Метод Якобі]")
    print(f"     Кількість ітерацій: {iter_jac}")
    print(f"     Перші 5 компонент: {np.round(x_jac[:5], 12)}")
    print(f"     Відхилення від точного розв'язку: {err_jac_exact:.2e}, нев'язка ||AX-B||_inf: {res_jac:.2e}\n")

    print(f"   [Метод Зейделя]")
    print(f"     Кількість ітерацій: {iter_sei}")
    print(f"     Перші 5 компонент: {np.round(x_sei[:5], 12)}")
    print(f"     Відхилення від точного розв'язку: {err_sei_exact:.2e}, нев'язка ||AX-B||_inf: {res_sei:.2e}")