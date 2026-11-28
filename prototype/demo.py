import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from serve import TinyModel, serve


DEMO_CONFIG = Path(__file__).with_name("demo.json")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(steps, requests, pool_bytes):
    generated = sum(len(r.generated) for r in requests)
    elapsed_ms = sum(s["step_ns"] for s in steps) / 1e6
    metrics = [
        ("Размер массивов K/V, байт", pool_bytes),
        ("Обработано запросов", sum(r.status == "completed" for r in requests)),
        ("Запросов больше пула", sum(r.status == "too_large" for r in requests)),
        ("Шагов / выходных токенов", f"{len(steps)} / {generated}"),
        ("Средний размер пакета", f"{mean(s['batch_size'] for s in steps):.2f}"),
        ("Пиковое использование, слотов K/V", max(s["used_slots"] for s in steps)),
        ("Пиковая внутренняя фрагментация, слотов", max(s["waste_slots"] for s in steps)),
        ("Отказов при приёме / при росте",
         f"{sum(s['admission_no_space'] for s in steps)} / {sum(s['growth_failures'] for s in steps)}"),
        ("Вытеснений", sum(r.evictions for r in requests)),
        ("Суммарное время шагов, мс", f"{elapsed_ms:.3f}"),
        ("Среднее время шага, мс", f"{elapsed_ms / len(steps):.3f}"),
    ]
    rows = "\n".join(f"| {metric} | {value} |" for metric, value in metrics)
    return f"# Сводка демонстрационного прогона\n\n| Метрика | Значение |\n|---|---:|\n{rows}\n", elapsed_ms


def main():
    parser = argparse.ArgumentParser(description="Демонстрационный прогон страничного KV-кэша")
    parser.add_argument("--config", type=Path, default=DEMO_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("results/runs/checkpoint2"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    steps, requests, pool_bytes = serve(TinyModel(**config["model"]), config["requests"], **config["pool"])

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "steps.csv", steps)
    write_csv(args.output / "requests.csv", [
        {
            "request_id": r.request_id,
            "arrival_step": r.arrival_step,
            "first_admit_step": r.first_admit_step,
            "first_token_step": r.first_token_step,
            "finish_step": r.finish_step,
            "prompt_tokens": len(r.prompt),
            "output_tokens": len(r.generated),
            "generated": json.dumps(r.generated),
            "evictions": r.evictions,
            "status": r.status,
        }
        for r in requests
    ])
    summary, elapsed_ms = summarize(steps, requests, pool_bytes)
    (args.output / "summary.md").write_text(summary, encoding="utf-8")

    print("Шаг | Пакет | В очереди | Занято слотов | Вытеснен")
    for row in steps:
        print(f"{row['step']:>3} | {row['batch']:5} | {row['queue_len']:>9} | "
              f"{row['used_slots']:>13} | {row['evicted'] or '-'}")
    for request in requests:
        print(f"{request.request_id}: {request.generated}, {request.status}")
    print(f"Всего: {len(steps)} шагов, {sum(len(r.generated) for r in requests)} токенов, {elapsed_ms:.3f} мс")
    print(f"Журналы и сводка: {args.output.as_posix()}")


if __name__ == "__main__":
    main()
