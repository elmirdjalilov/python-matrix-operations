import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Задача 1: Сумма произведений матриц на векторы
def sum_prod(x: List[np.ndarray], v: List[np.ndarray]) -> np.ndarray:
    if len(x) != len(v):
        raise ValueError("Количество матриц и векторов должно совпадать")
    
    result = np.zeros_like(v[0])
    for matrix, vector in zip(x, v):
        result += matrix @ vector
    return result

def test_sum_prod():
    # Тест 1
    x1 = [np.array([[1, 2], [3, 4]])]
    v1 = [np.array([[1], [2]])]
    result1 = sum_prod(x1, v1)
    expected1 = np.array([[5], [11]])
    assert np.allclose(result1, expected1)
    
    # Тест 2
    x2 = [np.array([[1, 0], [0, 1]]), np.array([[2, 0], [0, 2]])]
    v2 = [np.array([[1], [1]]), np.array([[1], [1]])]
    result2 = sum_prod(x2, v2)
    expected2 = np.array([[3], [3]])
    assert np.allclose(result2, expected2)
    
    print("Тесты задачи 1 пройдены!")

# Задача 2: Бинаризация матрицы
def binarize(M: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (M > threshold).astype(int)

def test_binarize():
    M = np.array([[0.1, 0.6], [0.4, 0.9]])
    result = binarize(M, 0.5)
    expected = np.array([[0, 1], [0, 1]])
    assert np.array_equal(result, expected)
    print("Тесты задачи 2 пройдены!")

# Задача 3: Уникальные элементы строк и столбцов
def unique_rows(mat: np.ndarray) -> List[np.ndarray]:
    return [np.unique(row) for row in mat]

def unique_columns(mat: np.ndarray) -> List[np.ndarray]:
    return [np.unique(col) for col in mat.T]

def test_unique():
    mat = np.array([[1, 2, 1], [3, 3, 4], [1, 2, 3]])
    
    row_uniques = unique_rows(mat)
    col_uniques = unique_columns(mat)
    
    assert len(row_uniques) == 3
    assert len(col_uniques) == 3
    print("Тесты задачи 3 пройдены!")

# Задача 4: Статистика и гистограммы матрицы
def matrix_statistics(m: int, n: int):
    matrix = np.random.normal(0, 1, (m, n))
    
    row_means = np.mean(matrix, axis=1)
    row_vars = np.var(matrix, axis=1)
    
    col_means = np.mean(matrix, axis=0)
    col_vars = np.var(matrix, axis=0)
    
    print(f"Математическое ожидание по строкам: {row_means}")
    print(f"Дисперсия по строкам: {row_vars}")
    print(f"Математическое ожидание по столбцам: {col_means}")
    print(f"Дисперсия по столбцам: {col_vars}")
    
    # Построение гистограмм
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    for i in range(min(3, m)):
        axes[0, 0].hist(matrix[i, :], alpha=0.7, label=f'Строка {i+1}')
    axes[0, 0].set_title('Гистограммы строк')
    axes[0, 0].legend()
    
    for j in range(min(3, n)):
        axes[0, 1].hist(matrix[:, j], alpha=0.7, label=f'Столбец {j+1}')
    axes[0, 1].set_title('Гистограммы столбцов')
    axes[0, 1].legend()
    
    axes[1, 0].hist(row_means, alpha=0.7, color='red')
    axes[1, 0].set_title('Распределение средних по строкам')
    
    axes[1, 1].hist(col_means, alpha=0.7, color='green')
    axes[1, 1].set_title('Распределение средних по столбцам')
    
    plt.tight_layout()
    plt.show()
    
    return matrix

# Задача 5: Шахматный порядок
def chess(m: int, n: int, a: float, b: float) -> np.ndarray:
    matrix = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            if (i + j) % 2 == 0:
                matrix[i, j] = a
            else:
                matrix[i, j] = b
    return matrix

def test_chess():
    result = chess(2, 2, 1, 0)
    expected = np.array([[1, 0], [0, 1]])
    assert np.array_equal(result, expected)
    print("Тесты задачи 5 пройдены!")

# Задача 6: Отрисовка прямоугольника и овала
def draw_rectangle(a: int, b: int, m: int, n: int, 
                  rectangle_color: Tuple[int, int, int], 
                  background_color: Tuple[int, int, int]) -> np.ndarray:
    image = np.full((m, n, 3), background_color, dtype=np.uint8)
    
    center_x, center_y = n // 2, m // 2
    
    x_start = max(0, center_x - a // 2)
    x_end = min(n, center_x + a // 2)
    y_start = max(0, center_y - b // 2)
    y_end = min(m, center_y + b // 2)
    
    image[y_start:y_end, x_start:x_end] = rectangle_color
    return image

def draw_ellipse(a: int, b: int, m: int, n: int,
                ellipse_color: Tuple[int, int, int],
                background_color: Tuple[int, int, int]) -> np.ndarray:
    image = np.full((m, n, 3), background_color, dtype=np.uint8)
    
    center_x, center_y = n // 2, m // 2
    
    for i in range(m):
        for j in range(n):
            if ((j - center_x) ** 2) / (a ** 2) + ((i - center_y) ** 2) / (b ** 2) <= 1:
                image[i, j] = ellipse_color
    return image

def test_drawing():
    rect = draw_rectangle(10, 8, 20, 20, (255, 0, 0), (0, 0, 0))
    assert rect.shape == (20, 20, 3)
    
    ellipse = draw_ellipse(8, 6, 20, 20, (0, 255, 0), (0, 0, 0))
    assert ellipse.shape == (20, 20, 3)
    print("Тесты задачи 6 пройдены!")

# Задача 7: Анализ временного ряда
def time_series_analysis(series: np.ndarray, window: int = 3):
    """Анализ временного ряда"""
    mean = np.mean(series)
    variance = np.var(series)
    std = np.std(series)
    
    print(f"Математическое ожидание: {mean:.4f}")
    print(f"Дисперсия: {variance:.4f}")
    print(f"СКО: {std:.4f}")
    
    # Локальные экстремумы
    local_maxima = []
    local_minima = []
    
    for i in range(1, len(series) - 1):
        if series[i] > series[i-1] and series[i] > series[i+1]:
            local_maxima.append((i, series[i]))
        elif series[i] < series[i-1] and series[i] < series[i+1]:
            local_minima.append((i, series[i]))
    
    print(f"Локальные максимумы: {local_maxima}")
    print(f"Локальные минимумы: {local_minima}")
    
    moving_avg = []
    for i in range(len(series) - window + 1):
        moving_avg.append(np.mean(series[i:i + window]))
    
    plt.figure(figsize=(12, 6))
    plt.plot(series, label='Исходный ряд', alpha=0.7)
    plt.plot(range(window - 1, len(series)), moving_avg, 
             label=f'Скользящее среднее (окно={window})', linewidth=2)
    
    if local_maxima:
        max_indices, max_values = zip(*local_maxima)
        plt.scatter(max_indices, max_values, color='red', label='Локальные максимумы')
    
    if local_minima:
        min_indices, min_values = zip(*local_minima)
        plt.scatter(min_indices, min_values, color='blue', label='Локальные минимумы')
    
    plt.legend()
    plt.grid(True)
    plt.title('Анализ временного ряда')
    plt.show()
    
    return {
        'mean': mean,
        'variance': variance,
        'std': std,
        'local_maxima': local_maxima,
        'local_minima': local_minima,
        'moving_average': np.array(moving_avg)
    }

# Задача 8: One-hot encoding
def one_hot_encoding(labels: np.ndarray) -> np.ndarray:
    """Выполняет one-hot encoding для вектора меток"""
    n_classes = len(np.unique(labels))
    n_samples = len(labels)
    
    encoding = np.zeros((n_samples, n_classes))
    
    for i, label in enumerate(labels):
        encoding[i, label] = 1
    
    return encoding

def test_one_hot():
    labels = np.array([0, 2, 3, 0])
    result = one_hot_encoding(labels)
    expected = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0]
    ])
    assert np.array_equal(result, expected)
    print("Тесты задачи 8 пройдены!")

if __name__ == "__main__":
    # Запуск тестов
    test_sum_prod()
    test_binarize()
    test_unique()
    test_chess()
    test_drawing()
    test_one_hot()
    
    # Демонстрация задачи 4
    print("\n--- Демонстрация задачи 4 ---")
    matrix = matrix_statistics(5, 5)
    
    # Демонстрация задачи 7
    print("\n--- Демонстрация задачи 7 ---")
    time_series = np.array([1, 3, 7, 1, 2, 6, 0, 4, 2, 5, 8, 3])
    analysis = time_series_analysis(time_series, window=3)
    
    print("\nВсе задачи выполнены успешно!")