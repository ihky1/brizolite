# Nano v5.1 Joint 17M · Apple M1 та Modal

Один запуск на кожному пристрої, seed 17, обидва штрафи,
12 800 записів, 400 кроків і дві валідації, два потоки CPU.
Усі моделі стартують із joint-17 v4.1. Хеші навчальних даних збігаються.
Час охоплює формування корпусу, завантаження локальної моделі, кеш і навчання
з валідацією. Запуск Python та запис файлів не враховані.

| Пристрій | Корпус | Модель і кеш | Навчання з валідацією | Сума | DEV | Критерії |
|---|---:|---:|---:|---:|---:|---:|
| [M1 CPU](../checkpoints/nano-v51/cpu/pilot.json) | 0.71 с | 25.76 с | 45.33 с | 71.80 с | 91.8% | 98% |
| [M1 MPS](../checkpoints/nano-v51/mps/pilot.json) | 0.71 с | 35.09 с | 48.23 с | 84.02 с | 91.8% | 98% |
| [Kaggle Tesla T4](../checkpoints/nano-v51/kaggle-gpu/pilot.json) | 1.48 с | 16.75 с | 12.94 с | 31.16 с | 91.8% | 98% |
| [Modal NVIDIA A10](../checkpoints/nano-v51/modal/pilot.json) | 1.10 с | 10.14 с | 8.31 с | 19.55 с | 91.8% | 98% |

[Успішний запуск](https://modal.com/apps/ihky1/main/ap-nM9leOeYblinadycqZ5jwo)
зайняв 49,31 с від відкриття застосунку до отримання ваг, включно з
передачею пакета. Цей час виключає локальне створення ZIP, попередню
збірку образу та приблизно десять хвилин очікування окремого запиту
лише на L4. Після його зупинки Modal обрав A10 з трьох дозволених GPU.
За часом навчання з валідацією A10 випередила CPU у 5,45 раза,
за сумою обчислювальних етапів — у 3,67 раза. Це одиничні заміри.
[CPU і Modal в Inspector](http://127.0.0.1:8765/#modal51).

MPS синхронізується перед кожним вимірюванням часу. На MPS PyTorch
попереджає про відсутність детермінованого index_put_with_accumulate_mps
на зворотному проході. Тому за однакового seed можливі відмінності ваг.
Це порівняння конкретного тренування. Inspector завантажує обидва набори
ваг для локального інференсу на CPU.

```sh
python -m experiments.pilot51 --device mps --out runs/pilot/mps
python -m experiments.pilot51 --device cpu --out runs/pilot/cpu
python -m experiments.compare_devices51 --local
```

[Порівняння в Inspector](http://127.0.0.1:8765/#mps51)

## Modal

[Офіційні вимоги GPU](https://modal.com/docs/guide/gpu) включають
платіжний метод. До запуску перевірте безкоштовні кредити та Workspace
spend limit $0 у [Usage & Billing](https://modal.com/docs/guide/budgets).
Змінна середовища лише підтверджує перевірку, вона не встановлює бюджет.
Для запуску використовуйте Python із пакетом modal та авторизованим профілем.

```sh
MODAL_PROFILE=brizolite MODAL_ZERO_SPEND_CONFIRMED=yes python experiments/modal51.py
python -m experiments.compare_devices51
```

Один контейнер на L4, A10 або T4, до 600 секунд виконання, без повторів. Перший запуск
може додатково потребувати збірки образу. Витрати та застосовані кредити
перевіряються через modal billing summary. У контейнері PyTorch 2.8.0,
на M1 2.16.0. Transformers 4.57.3 на обох платформах.
