"""Сборщик сырого снимка PokeAPI: покемоны I–IV поколений (ID 1–493).

Запуск из корня проекта:
    python src/collect.py                  # весь диапазон, около 30 минут
    python src/collect.py --last-id 10     # короткая проверка, меньше минуты

Для каждого ID делается два запроса:
    /pokemon/{id}          - типы и базовые характеристики;
    /pokemon-species/{id}  - поколение и признаки легендарности.

Каждый запуск создаёт новый снимок в data/raw с датой и временем в имени,
старые снимки не перезаписываются.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://pokeapi.co/api/v2"
HEADERS = {"User-Agent": "sod-student-project/0.1 (educational)"}
TIMEOUT_SEC = 30
MAX_IDS = 1000  # верхняя граница объёма одного сбора

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_request(request_log, url, attempt, status, error):
    """Добавляет одну попытку запроса в журнал."""
    request_log.append({
        "requested_at": utc_now(),
        "url": url,
        "attempt": attempt,
        "status": status,
        "error": error,
    })


def get_json(url, request_log, pause):
    """GET-запрос с таймаутом и проверкой статуса.

    Каждая попытка пишется в request_log. Сетевые ошибки и ответы 5xx
    повторяются один раз после паузы, ошибки 4xx не повторяются.
    При неудаче возвращает None.
    """
    for attempt in [1, 2]:
        status = None
        try:
            response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SEC)
            status = response.status_code
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as error:
            log_request(request_log, url, attempt, status, f"{type(error).__name__}: {error}")
            temporary = status is None or status >= 500
            if attempt == 1 and temporary:
                time.sleep(pause * 10)
                continue
            return None
        log_request(request_log, url, attempt, status, "")
        return data


def parse_pokemon(pokemon, species):
    """Две карточки API -> одна строка снимка. Значения не меняются."""
    row = {
        "id": pokemon["id"],
        "name": pokemon["name"],
        "is_default": pokemon["is_default"],
        "height": pokemon["height"],
        "weight": pokemon["weight"],
        "base_experience": pokemon["base_experience"],
    }

    types_by_slot = {t["slot"]: t["type"]["name"] for t in pokemon["types"]}
    row["type_1"] = types_by_slot.get(1)
    row["type_2"] = types_by_slot.get(2)

    for stat in pokemon["stats"]:
        row[stat["stat"]["name"]] = stat["base_stat"]

    row["generation"] = species["generation"]["name"]
    row["is_legendary"] = species["is_legendary"]
    row["is_mythical"] = species["is_mythical"]
    return row


def collect_pokemon(first_id, last_id, pause):
    """Обходит диапазон ID. Возвращает строки снимка и журнал запросов."""
    rows = []
    request_log = []
    failed_ids = []

    for pokemon_id in range(first_id, last_id + 1):
        pokemon = get_json(f"{BASE_URL}/pokemon/{pokemon_id}", request_log, pause)
        time.sleep(pause)

        species = None
        if pokemon is not None:
            species = get_json(pokemon["species"]["url"], request_log, pause)
            time.sleep(pause)

        if pokemon is None or species is None:
            failed_ids.append(pokemon_id)
            print(f"ID {pokemon_id}: не получен, причина в журнале запросов")
            continue

        rows.append(parse_pokemon(pokemon, species))
        if pokemon_id % 50 == 0:
            print(f"Обработано ID: {pokemon_id - first_id + 1}, строк: {len(rows)}")

    return rows, request_log, failed_ids


def save_raw(rows, request_log, meta, output_dir, started):
    """Сохраняет снимок, журнал запросов и метаданные под новым именем."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d_%H%M%S")  # время начала сбора, UTC

    snapshot_path = output_dir / f"pokemon_raw_{stamp}.csv"
    log_path = output_dir / f"pokemon_raw_{stamp}_requests.csv"
    meta_path = output_dir / f"pokemon_raw_{stamp}_meta.json"

    pd.DataFrame(rows).to_csv(snapshot_path, index=False)
    pd.DataFrame(request_log).to_csv(log_path, index=False)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot_path, log_path, meta_path


def main():
    parser = argparse.ArgumentParser(description="Сбор сырого снимка PokeAPI")
    parser.add_argument("--first-id", type=int, default=1)
    parser.add_argument("--last-id", type=int, default=493)
    parser.add_argument("--pause", type=float, default=0.5, help="пауза между запросами, с")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    ids_count = args.last_id - args.first_id + 1
    if args.first_id < 1 or ids_count < 1:
        raise SystemExit("Нужно 1 <= first-id <= last-id")
    if ids_count > MAX_IDS:
        raise SystemExit(f"За один запуск можно собрать не больше {MAX_IDS} ID")

    started = datetime.now(timezone.utc)
    started_at = started.isoformat(timespec="seconds")
    print(f"Сбор ID {args.first_id}–{args.last_id}, пауза {args.pause} с. Начало: {started_at}")
    rows, request_log, failed_ids = collect_pokemon(args.first_id, args.last_id, args.pause)

    if not rows:
        raise SystemExit("Не получено ни одной записи, снимок не сохранён")

    meta = {
        "source": BASE_URL,
        "endpoints": ["/pokemon/{id}", "/pokemon-species/{id}"],
        "first_id": args.first_id,
        "last_id": args.last_id,
        "pause_sec": args.pause,
        "timeout_sec": TIMEOUT_SEC,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "ids_requested": ids_count,
        "rows_saved": len(rows),
        "failed_ids": failed_ids,
        "requests_total": len(request_log),
        "requests_failed": sum(1 for r in request_log if r["error"]),
    }
    paths = save_raw(rows, request_log, meta, args.output_dir, started)

    print(f"Готово: {len(rows)} строк из {ids_count} ID, запросов {meta['requests_total']}, "
          f"неудачных попыток {meta['requests_failed']}")
    for path in paths:
        print("Сохранено:", path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


if __name__ == "__main__":
    main()
