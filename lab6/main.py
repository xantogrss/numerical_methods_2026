import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_system_files(n: int = 100, x_val: float = 2.5, seed: int = 42):
    rng = np.random.default_rng(seed)
    # Генеруємо випадкову матрицю з діагональним переважанням для стійкого LU-розкладу
    raw = rng.uniform(-10.0, 10.0, size=(n, n))
    row_sums = np.sum(np.abs(raw), axis=1)
    A = raw.copy()
    for i in range(n):
        A[i, i] = row_sums[i] + rng.uniform(10.0, 20.0)

    x_exact = np.full(n, x_val, dtype=float)
    B = np.zeros(n, dtype=float)
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += A[i, j] * x_exact[j]
        B[i] = s

    matrix_path = os.path.join(BASE_DIR, "matrix_A.txt")
    vector_path = os.path.join(BASE_DIR, "vector_B.txt")

    with open(matrix_path, "w", encoding="utf-8") as f_mat:
        f_mat.write(f"{n}\n")
        for i in range(n):
            f_mat.write(" ".join(f"{A[i, j]:.12f}" for j in range(n)) + "\n")

    with open(vector_path, "w", encoding="utf-8") as f_vec:
        f_vec.write(f"{n}\n")
        for i in range(n):
            f_vec.write(f"{B[i]:.12f}\n")

    return matrix_path, vector_path, x_exact


# 1. Зчитування матриці A з текстового файлу
def read_matrix_from_file(filename: str) -> np.ndarray:
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    n = int(lines[0])
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        vals = [float(v) for v in lines[i + 1].split()]
        A[i, :] = vals[:n]
    return A


# 2. Зчитування вектора B з текстового файлу
def read_vector_from_file(filename: str) -> np.ndarray:
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    n = int(lines[0])
    B = np.zeros(n, dtype=float)
    for i in range(n):
        B[i] = float(lines[i + 1].split()[0])
    return B


# 3. Знаходження LU-розкладу матриці A (L - нижня трикутна, U - верхня трикутна з 1 на діагоналі)
def lu_decomposition(A: np.ndarray):
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    U = np.zeros((n, n), dtype=float)

    for i in range(n):
        U[i, i] = 1.0

    for k in range(n):
        # Елементи k-го стовпця матриці L: i >= k
        for i in range(k, n):
            s = sum(L[i, j] * U[j, k] for j in range(k))
            L[i, k] = A[i, k] - s

        if abs(L[k, k]) < 1e-18:
            raise ZeroDivisionError(f"Нульовий діагональний елемент L[{k}, {k}] при LU-розкладі.")

        # Елементи k-го рядка матриці U: i > k
        for i in range(k + 1, n):
            s = sum(L[k, j] * U[j, i] for j in range(k))
            U[k, i] = (A[k, i] - s) / L[k, k]

    return L, U


# 4. Запис LU-розкладу матриці A у текстовий файл
def save_lu_to_file(L: np.ndarray, U: np.ndarray, filename: str):
    n = L.shape[0]
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Розмірність матриці: {n}x{n}\n\n")
        f.write("Матриця L (нижня трикутна):\n")
        for i in range(n):
            f.write(" ".join(f"{L[i, j]:.12f}" for j in range(n)) + "\n")
        f.write("\nМатриця U (верхня трикутна з одиницями на діагоналі):\n")
        for i in range(n):
            f.write(" ".join(f"{U[i, j]:.12f}" for j in range(n)) + "\n")


# 5. Розв'язання системи AX = B за допомогою LU-розкладу (LZ = B, UX = Z)
def solve_lu(L: np.ndarray, U: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = B.shape[0]
    Z = np.zeros(n, dtype=float)
    X = np.zeros(n, dtype=float)

    # Прямий хід: LZ = B
    Z[0] = B[0] / L[0, 0]
    for k in range(1, n):
        s = sum(L[k, j] * Z[j] for j in range(k))
        Z[k] = (B[k] - s) / L[k, k]

    # Зворотний хід: UX = Z (оскільки u_{ii} = 1)
    X[n - 1] = Z[n - 1]
    for k in range(n - 2, -1, -1):
        s = sum(U[k, j] * X[j] for j in range(k + 1, n))
        X[k] = Z[k] - s

    return X


# 6. Обчислення добутку матриці на вектор
def mat_vec_mul(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    res = np.zeros(n, dtype=float)
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += A[i, j] * x[j]
        res[i] = s
    return res


# 7. Обчислення норми вектора (чебишевська / максимальна норма ||v||_inf)
def vec_norm(v: np.ndarray) -> float:
    return float(np.max(np.abs(v)))


# Ітераційний метод уточнення розв'язку СЛАР з використанням готового LU-розкладу
def iterative_refinement(A: np.ndarray, L: np.ndarray, U: np.ndarray, B: np.ndarray, x0: np.ndarray, eps0: float = 1e-14, max_iter: int = 100):
    x = x0.copy()
    iterations = 0

    for k in range(1, max_iter + 1):
        iterations = k
        Ax = mat_vec_mul(A, x)
        R = B - Ax  # вектор нев'язки R = B - A*X^(k-1)
        dX = solve_lu(L, U, R)  # розв'язуємо A * dX = R через наявний LU-розклад
        x = x + dX

        if vec_norm(dX) <= eps0 and vec_norm(mat_vec_mul(A, x) - B) <= eps0:
            break

    return x, iterations


if __name__ == "__main__":
    n = 100
    x_given_val = 2.5

    # Пункт 1: Генерація матриці A та вектора B у текстові файли
    mat_file, vec_file, x_true = generate_system_files(n=n, x_val=x_given_val, seed=42)
    print(f"1. Згенеровано матрицю {n}x{n} та вектор B (для заданого x_i = {x_given_val}).")
    print(f"   Файли збережено: '{os.path.basename(mat_file)}', '{os.path.basename(vec_file)}'\n")

    # Пункт 2: Зчитування A і B, обчислення LU-розкладу та запис у файл
    A_read = read_matrix_from_file(mat_file)
    B_read = read_vector_from_file(vec_file)
    L_mat, U_mat = lu_decomposition(A_read)
    lu_file = os.path.join(BASE_DIR, "lu_decomposition.txt")
    save_lu_to_file(L_mat, U_mat, lu_file)
    print(f"2. Виконано LU-розклад та записано матриці L і U у файл '{os.path.basename(lu_file)}'.\n")

    # Пункт 3: Розв'язання системи AX = B за допомогою LU-розкладу
    X_lu = solve_lu(L_mat, U_mat, B_read)
    print("3. Розв'язок СЛАР методом LU-розкладу отримано:")
    print(f"   Перші 5 компонент X_lu: {np.round(X_lu[:5], 12)}")
    print(f"   Максимальне відхилення від заданого розв'язку (x_i = {x_given_val}): {vec_norm(X_lu - x_true):.2e}\n")

    # Пункт 4: Оцінка точності знайденого розв'язку
    Ax_lu = mat_vec_mul(A_read, X_lu)
    eps_signed_max = float(np.max(Ax_lu - B_read))
    eps_abs_max = vec_norm(Ax_lu - B_read)
    print("4. Оцінка точності розв'язку після LU-розкладу:")
    print(f"   eps = max_i (sum_j a_ij * x_j - b_i) = {eps_signed_max:.2e}")
    print(f"   max_i |sum_j a_ij * x_j - b_i|       = {eps_abs_max:.2e}\n")

    # Пункт 5: Ітераційний метод уточнення розв'язку з точністю eps0 = 1e-14
    eps0 = 1e-14
    X_refined, iter_count = iterative_refinement(A_read, L_mat, U_mat, B_read, X_lu, eps0=eps0)
    Ax_ref = mat_vec_mul(A_read, X_refined)
    eps_ref_signed = float(np.max(Ax_ref - B_read))
    eps_ref_abs = vec_norm(Ax_ref - B_read)

    print(f"5. Ітераційне уточнення розв'язку (eps0 = {eps0:.0e}):")
    print(f"   Кількість ітерацій уточнення: {iter_count}")
    print(f"   Перші 5 компонент X_refined: {np.round(X_refined[:5], 15)}")
    print(f"   eps після уточнення (max(AX - B)) = {eps_ref_signed:.2e}")
    print(f"   max_i |AX - B| після уточнення     = {eps_ref_abs:.2e}")
    print(f"   Відхилення від точного x_i = {x_given_val} : {vec_norm(X_refined - x_true):.2e}")