import json

from check import expect, failed
from demo import DEMO_CONFIG
from serve import TinyModel, serve


def main():
    config = json.loads(DEMO_CONFIG.read_text(encoding="utf-8"))
    model = TinyModel(**config["model"])
    print("1. Динамический пакет с вытеснением")
    steps, requests, pool_bytes = serve(model, config["requests"], **config["pool"])
    expect("пакет по шагам", ["A B", "A", "A", "A", "A", "B C", "B C"], [s["batch"] for s in steps])
    expect("вытеснение (шаг, запрос)", [(1, "B")], [(s["step"], s["evicted"]) for s in steps if s["evicted"]])
    expect("приём, первый токен и завершение", [(0, 1, 5), (0, 1, 7), (5, 6, 7)],
           [(r.first_admit_step, r.first_token_step, r.finish_step) for r in requests])
    expect("выходных токенов по запросам", [5, 3, 2], [len(r.generated) for r in requests])
    expect("занятые слоты по шагам", [12, 5, 6, 7, 8, 12, 14], [s["used_slots"] for s in steps])
    expect("отказы при приёме и росте", (3, 1),
           (sum(s["admission_no_space"] for s in steps), sum(s["growth_failures"] for s in steps)))
    expect("размер массивов K/V, байт", 2048, pool_bytes)
    expect("резерв и внутренние потери по шагам", [(0, 0), (3, 0), (2, 0), (1, 0), (0, 0), (2, 2), (0, 2)],
           [(s["reserved_slots"], s["waste_slots"]) for s in steps])
    expect("баланс слотов", [16] * len(steps),
           [s["used_slots"] + s["reserved_slots"] + s["waste_slots"] + s["free_slots"] for s in steps])
    for request in requests:
        expect(f"{request.request_id}: токены плотного эталона без кэша",
               model.dense_output(request.prompt, request.output_length), request.generated)

    print("2. Пакет без нехватки блоков и запрос больше пула")
    inputs = [
        dict(request_id=request_id, arrival_step=arrival, prompt=[1, 2], output_length=length)
        for request_id, arrival, length in [("A", 0, 2), ("B", 0, 2), ("C", 1, 2), ("D", 1, 16)]
    ]
    steps, requests, _ = serve(model, inputs, **config["pool"])
    expect("пакет по шагам", [2, 2, 1, 1], [s["batch_size"] for s in steps])
    expect("завершение по запросам", [2, 2, 4, None], [r.finish_step for r in requests])
    expect("статус D", "too_large", requests[-1].status)
    expect("вытеснений", 0, sum(r.evictions for r in requests))

    if failed:
        raise SystemExit(1)
    print("итог: все проверки пройдены")


if __name__ == "__main__":
    main()
