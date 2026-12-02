# PagedAttention на CPU: непрерывное и страничное размещение KV-кэша

Задание: [P23 «PagedAttention: управление памятью KV-кэша»](https://distsys.ru/osukhoroslov/nis2/src/branch/main/project-tasks/p23-pagedattention.md)

В проекте сравниваем два способа размещения. Непрерывный аллокатор заранее занимает область под запрос, а страничный выдает блоки по мере роста последовательности; на одинаковом пуле проверим вместимость, фрагментацию и цену чтения на CPU.

Ко второй точке страничный KV-кэш подключен к CPU-обработчику. Демонстрационный прогон показывает динамический пакет, вытеснение запроса и его продолжение после пересчёта кэша.

Основа проекта: W. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023

## Участники

- Галимов Денис Русланович
- Подхватилин Григорий Дмитриевич
- Сеннов Егор Андреевич

## Запуск второй контрольной точки

Нужен Python 3.12 или новее.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
.venv/bin/python prototype/demo.py
.venv/bin/python prototype/check_demo.py
```

Прогон читает [вход и параметры](prototype/demo.json), печатает состав пакета и записывает `steps.csv`, `requests.csv` и `summary.md` в `results/runs/checkpoint2/`. Проверка сверяет сценарий с ручным расчётом и генерацией без кэша.

## Технические проверки аллокаторов

Для запуска нужен Python 3.12 или новее. Версию NumPy берем из `requirements.txt`, а команды выполняем из корня репозитория, чтобы скрипт видел прототип и окружение `.venv`.

Быстрая проверка на Linux/macOS:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prototype/check.py --skip-memory
```

Через Make:

```sh
make install
make check-fast
```

Полная проверка с пулом на 4 ГиБ:

```sh
make check
```

Для пула на 1 ГиБ:

```sh
make check MEM_GIB=1
```

Интерпретатор можно выбрать при установке окружения. Для Linux/macOS подойдет `make install PYTHON=python3.12`; без Make запускайте скрипт напрямую, убрав `--skip-memory` и при необходимости добавив `--mem-gib 1`.

При успехе скрипт возвращает код 0. В конце он печатает «итог: все проверки пройдены», а при расхождении с ожидаемым результатом перечисляет ошибки и завершает работу с кодом 1.

Проверка памяти заполняет оба массива K/V. Так мы заставляем ОС выделить физические страницы и измеряем рост пикового RSS; если свободно меньше примерно 6 ГиБ, уменьшаем пул или выбираем быстрый запуск.

Время чтения зависит от конкретной машины. Фиксированного порога для этого замера нет: он показывает стоимость среза и сборки блоков на текущем компьютере, но сам по себе не доказывает ускорение обработчика.

## Навигация

- [prototype/kvcache.py](prototype/kvcache.py) - два аллокатора и вычисление внимания
- [prototype/check.py](prototype/check.py) - технические проверки первой точки
- [results/checks/checkpoint1.txt](results/checks/checkpoint1.txt) - исходный журнал команды, macOS
- [nis/project.md](nis/project.md) - что реализуем и как проверим результат
- [nis/experiment-plan.md](nis/experiment-plan.md) - нагрузки, конфигурации и метрики
- [nis/checkpoints/01.md](nis/checkpoints/01.md) - результаты первой точки и оставшиеся риски
- [nis/checkpoints/02.md](nis/checkpoints/02.md) - демонстрация, измерения и проверки второй точки
