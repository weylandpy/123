
import streamlit as st
import pandas as pd
import numpy as np

from solver import gauss_solve, fmt, verify_solution


st.set_page_config(
    page_title="Решатель СЛАУ",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Решатель систем линейных уравнений методом Гаусса-Жордана с пошаговым решением.")
st.caption("Создан Галиахметовым Романом, студентом 1 курса направления 'Информационные системы и технологии'")


def render_matrix(matrix, changed_row=None, pivot_col=None):
    """Отображает матрицу с подсветкой изменённой строки."""

    html = """
    <style>
    .matrix-table {
        border-collapse: collapse;
        margin: 15px 0;
        font-size: 16px;
    }
    .matrix-table td {
        padding: 10px 16px;
        text-align: center;
        border-bottom: 1px solid #555;
    }
    .matrix-table .changed {
        background-color: #244b3a;
    }
    .matrix-table .pivot {
        color: #ffd166;
        font-weight: bold;
    }
    .matrix-table .rhs {
        border-left: 2px solid #999;
    }
    </style>
    <table class="matrix-table">
    """

    for i, row in enumerate(matrix):
        html += "<tr>"

        for j, value in enumerate(row):
            classes = []

            if i == changed_row:
                classes.append("changed")

            if j == len(row) - 1:
                classes.append("rhs")

            if j == pivot_col:
                classes.append("pivot")

            class_text = " ".join(classes)
            html += f'<td class="{class_text}">{fmt(value)}</td>'

        html += "</tr>"

    html += "</table>"

    st.markdown(html, unsafe_allow_html=True)


def format_general_solution(result):
    """Формирует общее решение системы."""

    matrix = result["matrix"]
    pivot_cols = result["pivot_cols"]
    free_cols = result["free_cols"]

    n = len(matrix[0]) - 1

    for j in free_cols:
        st.latex(f"x_{j + 1} = t_{j + 1}")

    for i, pivot_col in enumerate(pivot_cols):
        rhs = matrix[i][-1]
        terms = [fmt(rhs)]

        for free_col in free_cols:
            coeff = -matrix[i][free_col]

            if coeff == 0:
                continue

            sign = "+" if coeff > 0 else "-"
            magnitude = abs(coeff)

            if magnitude == 1:
                coefficient_text = ""
            else:
                coefficient_text = fmt(magnitude)

            terms.append(
                f" {sign} {coefficient_text}t_{free_col + 1}"
            )

        expression = "".join(terms)

        st.latex(f"x_{pivot_col + 1} = {expression}")


# Настройки матрицы
st.subheader("1. Ввод системы")

col1, col2 = st.columns(2)

with col1:
    rows = st.number_input(
        "Количество уравнений",
        min_value=1,
        max_value=10,
        value=3
    )

with col2:
    cols = st.number_input(
        "Количество неизвестных",
        min_value=1,
        max_value=10,
        value=3
    )


if "matrix_data" not in st.session_state:
    st.session_state.matrix_data = [
        [2, 1, -1, 8],
        [-3, -1, 2, -11],
        [-2, 1, 2, -3]
    ]

# Если изменились размеры матрицы
if (
    len(st.session_state.matrix_data) != rows
    or len(st.session_state.matrix_data[0]) != cols + 1
):
    st.session_state.matrix_data = [
        [0 for _ in range(cols + 1)]
        for _ in range(rows)
    ]


columns = [f"x{i + 1}" for i in range(cols)] + ["b"]

df = pd.DataFrame(
    st.session_state.matrix_data,
    columns=columns
)

edited_df = st.data_editor(
    df,
    num_rows="fixed",
    use_container_width=True,
    key="matrix_editor"
)

matrix = edited_df.values.tolist()

st.caption("Последний столбец b содержит свободные члены уравнений.")


# Решение
if st.button("Решить систему", type="primary", use_container_width=True):

    try:
        result = gauss_solve(matrix)

        st.session_state.result = result
        st.session_state.original_matrix = matrix
        st.session_state.step_index = 0

    except Exception as error:
        st.error(f"Ошибка при решении: {error}")


# Вывод результата
if "result" in st.session_state:

    result = st.session_state.result
    original_matrix = st.session_state.original_matrix

    st.divider()
    st.subheader("2. Результат")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Ранг матрицы A", result["rank_a"])

    with col2:
        st.metric("Ранг расширенной матрицы", result["rank_aug"])

    if result["status"] == "unique":

        st.success("Система имеет единственное решение.")

        for i, value in enumerate(result["solution"]):
            st.latex(f"x_{i + 1} = {fmt(value)}")

        st.subheader("Проверка подстановкой")

        checks = verify_solution(
            original_matrix,
            result["solution"]
        )

        for check in checks:
            if check["correct"]:
                st.success(
                    f'{check["equation"]}: '
                    f'{fmt(check["left"])} = {fmt(check["right"])}'
                )
            else:
                st.error(
                    f'{check["equation"]}: '
                    f'{fmt(check["left"])} ≠ {fmt(check["right"])}'
                )

        # Сравнение с NumPy
        if len(original_matrix) == len(original_matrix[0]) - 1:

            try:
                A = np.array(
                    [row[:-1] for row in original_matrix],
                    dtype=float
                )

                b = np.array(
                    [row[-1] for row in original_matrix],
                    dtype=float
                )

                numpy_solution = np.linalg.solve(A, b)

                st.subheader("Сравнение с NumPy")

                for i, value in enumerate(numpy_solution):
                    st.write(
                        f"x{i + 1}: {value:.6f}"
                    )

            except np.linalg.LinAlgError:
                st.info("NumPy не смог вычислить решение этой матрицы.")

    elif result["status"] == "infinite":

        st.warning("Система имеет бесконечно много решений.")

        st.write("Общее решение:")

        format_general_solution(result)

    else:

        st.error("Система не имеет решений.")
        st.write(
            "Ранг матрицы коэффициентов не равен рангу расширенной матрицы."
        )


    # Пошаговое решение
    st.divider()
    st.subheader("3. Пошаговое решение")

    steps = result.get("steps", [])

    if not steps:
        st.error(
            "История шагов пуста. Проверь, что в solver.py "
            "добавлено сохранение шагов."
        )

    else:

        show_all = st.checkbox(
            "Показать все шаги сразу",
            value=False
        )

        if show_all:

            for i, step in enumerate(steps):

                with st.container(border=True):

                    st.markdown(
                        f"### Шаг {i + 1}. {step['title']}"
                    )

                    if step["operation"]:
                        st.code(step["operation"])

                    st.write(step["explanation"])

                    render_matrix(
                        step["matrix"],
                        step.get("changed_row"),
                        step.get("pivot_col")
                    )

        else:

            if "step_index" not in st.session_state:
                st.session_state.step_index = 0

            index = st.session_state.step_index
            index = max(0, min(index, len(steps) - 1))

            st.session_state.step_index = index

            step = steps[index]

            st.progress(
                (index + 1) / len(steps),
                text=f"Шаг {index + 1} из {len(steps)}"
            )

            with st.container(border=True):

                st.markdown(
                    f"### {step['title']}"
                )

                if step["operation"]:
                    st.code(step["operation"])

                st.write(step["explanation"])

                render_matrix(
                    step["matrix"],
                    step.get("changed_row"),
                    step.get("pivot_col")
                )

            previous_col, next_col = st.columns(2)

            with previous_col:
                if st.button(
                    "← Предыдущий шаг",
                    disabled=index == 0,
                    use_container_width=True
                ):
                    st.session_state.step_index -= 1
                    st.rerun()

            with next_col:
                if st.button(
                    "Следующий шаг →",
                    disabled=index == len(steps) - 1,
                    use_container_width=True
                ):
                    st.session_state.step_index += 1
                    st.rerun()
