
from fractions import Fraction


def fmt(x):
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def gauss_solve(input_matrix, show_steps=False):

    a = [
        [Fraction(x) for x in row]
        for row in input_matrix
    ]

    m = len(a)
    n = len(a[0]) - 1

    if m == 0 or n < 1:
        raise ValueError("Матрица не должна быть пустой.")

    if any(len(row) != n + 1 for row in a):
        raise ValueError("Некорректная матрица.")

    initial_matrix = [row.copy() for row in a]
    steps = []

    def save_step(title, operation, explanation, row=None, pivot_col=None):
        steps.append({
            "title": title,
            "operation": operation,
            "explanation": explanation,
            "matrix": [r.copy() for r in a],
            "changed_row": row,
            "pivot_col": pivot_col
        })

    save_step(
        "Исходная матрица",
        "Начальное состояние",
        "Записываем коэффициенты системы и свободные члены "
        "в расширенную матрицу."
    )

    pivot_cols = []
    pivot_row = 0

    for col in range(n):

        if pivot_row >= m:
            break

        candidate = None

        for r in range(pivot_row, m):
            if a[r][col] != 0:
                candidate = r
                break

        if candidate is None:
            continue

        # Перестановка строк
        if candidate != pivot_row:

            a[pivot_row], a[candidate] = (
                a[candidate],
                a[pivot_row]
            )

            save_step(
                "Перестановка строк",
                f"R{pivot_row+1} ↔ R{candidate+1}",
                "Меняем строки местами, чтобы получить "
                "ненулевой ведущий элемент.",
                pivot_row,
                col
            )

        pivot = a[pivot_row][col]

        # Нормализация ведущей строки
        if pivot != 1:

            a[pivot_row] = [
                x / pivot
                for x in a[pivot_row]
            ]

            save_step(
                "Нормализация строки",
                f"R{pivot_row+1} = R{pivot_row+1} / ({fmt(pivot)})",
                "Делим всю строку на ведущий элемент. "
                "Теперь ведущий элемент равен единице.",
                pivot_row,
                col
            )

        # Обнуление остальных элементов столбца
        for r in range(m):

            if r == pivot_row:
                continue

            factor = a[r][col]

            if factor == 0:
                continue

            a[r] = [
                x - factor * y
                for x, y in zip(a[r], a[pivot_row])
            ]

            sign = "-" if factor > 0 else "+"

            save_step(
                "Обнуление коэффициента",
                f"R{r+1} = R{r+1} {sign} {fmt(abs(factor))}·R{pivot_row+1}",
                f"В строке {r+1} обнуляем коэффициент "
                f"при x{col+1}, используя ведущую строку.",
                r,
                col
            )

        pivot_cols.append(col)
        pivot_row += 1

    # Вычисление рангов
    rank_a = len(pivot_cols)

    inconsistent = any(
        all(value == 0 for value in row[:n])
        and row[n] != 0
        for row in a
    )

    rank_aug = rank_a + int(inconsistent)

    save_step(
        "Итоговая матрица",
        "Преобразование завершено",
        "Все необходимые преобразования выполнены. "
        "По полученной матрице определяем количество решений."
    )

    # Нет решений
    if rank_a < rank_aug:

        return {
            "status": "none",
            "rank_a": rank_a,
            "rank_aug": rank_aug,
            "matrix": a,
            "steps": steps,
            "pivot_cols": pivot_cols,
            "free_cols": [],
            "solution": None
        }

    # Свободные переменные
    free_cols = [
        j for j in range(n)
        if j not in pivot_cols
    ]

    # Единственное решение
    if rank_a == n:

        solution = [
            Fraction(0)
            for _ in range(n)
        ]

        for r, col in enumerate(pivot_cols):
            solution[col] = a[r][n]

        return {
            "status": "unique",
            "rank_a": rank_a,
            "rank_aug": rank_aug,
            "matrix": a,
            "steps": steps,
            "pivot_cols": pivot_cols,
            "free_cols": free_cols,
            "solution": solution
        }

    # Бесконечно много решений
    return {
        "status": "infinite",
        "rank_a": rank_a,
        "rank_aug": rank_aug,
        "matrix": a,
        "steps": steps,
        "pivot_cols": pivot_cols,
        "free_cols": free_cols,
        "solution": None
    }


def verify_solution(matrix, solution):

    results = []

    for i, row in enumerate(matrix):

        left = sum(
            row[j] * solution[j]
            for j in range(len(solution))
        )

        right = row[-1]

        results.append({
            "equation": i + 1,
            "left": left,
            "right": right,
            "correct": left == right
        })

    return results
