# Лабораторная работа №1. Softmax

Реализованы следующие версии построчного Softmax:
- Naive CPU;
- OpenMP (1, 2 и 4 потока);
- OpenMP + SIMD;
- CUDA.

## Аппаратная конфигурация

CPU: AMD Ryzen 5 5500U (6 ядер, 12 потоков), Debian WSL2.

GPU: NVIDIA Tesla T4, Google Colab.

## Запуск

Для запуска CPU-версий необходимы GCC, OpenMP и Python 3.

```bash
python3 run.py cpu --physical 6
```

Для запуска CUDA используется блокнот `Softmax_Lab1_GPU.ipynb` в Google Colab.

## Измерения

Для каждого размера выполняются 3 прогревающих и 11 измерительных запусков. В качестве итогового времени используется медиана.

Результаты экспериментов находятся в папке `results`.