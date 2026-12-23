"""Очистка сырого снимка PokeAPI: data/raw -> data/processed.

Запуск из корня проекта:
    python src/clean.py
    python src/clean.py --input data/raw/pokemon_raw_20261223_083518.csv

Без --input берётся самый свежий снимок data/raw/pokemon_raw_*.csv.
Сырые файлы не меняются. Результаты перезаписываются при каждом запуске:
    data/processed/pokemon_clean.csv      - очищенный набор
    data/processed/cleaning_journal.csv   - журнал правил очистки
    data/processed/quality_report.json    - диагностика и итоги проверок
"""

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

STAT_COLUMNS = ["hp", "attack", "defense", "special_attack", "special_defense", "speed"]
INT_COLUMNS = ["id", "height", "weight", "base_experience"] + STAT_COLUMNS
BOOL_COLUMNS = ["is_default", "is_legendary", "is_mythical"]
TEXT_COLUMNS = ["name", "type_1", "type_2", "generation"]
CRITICAL_COLUMNS = ["id", "name", "type_1", "generation_num"] + STAT_COLUMNS

KNOWN_TYPES = {
    "normal", "fire", "water", "grass", "electric", "ice", "fighting", "poison", "ground",
    "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark", "steel", "fairy",
}
GENERATION_NUMBERS = {
    "generation-i": 1, "generation-ii": 2, "generation-iii": 3,
    "generation-iv": 4, "generation-v": 5, "generation-vi": 6,
    "generation-vii": 7, "generation-viii": 8, "generation-ix": 9,
}
# Номера национального покедекса, с которых начинается и которыми заканчивается поколение
GENERATION_ID_RANGES = {
    1: (1, 151), 2: (152, 251), 3: (252, 386), 4: (387, 493), 5: (494, 649),
    6: (650, 721), 7: (722, 809), 8: (810, 905), 9: (906, 1025),
}
# Базовая характеристика в играх хранится в диапазоне 1–255
STAT_MIN, STAT_MAX = 1, 255
# Если после очистки осталось меньше 95% строк, значит что-то пошло не так со снимком
MIN_KEEP_SHARE = 0.95

OUTPUT_COLUMNS = [
    "id", "name", "generation_num", "type_1", "type_2", "is_dual_type",
    *STAT_COLUMNS, "base_stat_total",
    "is_legendary", "is_mythical", "is_special",
    "height_m", "weight_kg", "base_experience",
]


def log_step(journal, step, field, rule, reason, before, after, possible_loss):
    """Добавляет одно правило в журнал очистки."""
    journal.append({
        "step": step,
        "field": field,
        "rule": rule,
        "reason": reason,
        "rows_before": before,
        "rows_after": after,
        "rows_removed": before - after,
        "possible_loss": possible_loss,
    })


def rename_columns(df, journal):
    """Приводит названия колонок к snake_case."""
    out = df.rename(columns={"special-attack": "special_attack",
                             "special-defense": "special_defense"})
    log_step(journal, "01_rename_columns", "special-attack, special-defense",
             "дефис -> подчёркивание",
             "единый стиль имён; колонку можно вызвать как df.special_attack",
             len(df), len(out), "ничего, меняются только названия")
    return out


def convert_types(df, journal):
    """Числа -> Int64, флаги -> bool, текст -> string. Ошибки разбора не скрываются."""
    out = df.copy()

    for column in INT_COLUMNS:
        parsed = pd.to_numeric(out[column], errors="coerce")
        bad = out[column].notna() & parsed.isna()
        if bad.any():
            raise ValueError(f"{column}: не число: {out.loc[bad, column].head(3).tolist()}")
        out[column] = parsed.astype("Int64")

    for column in BOOL_COLUMNS:
        unknown = ~out[column].isin(["True", "False"])
        if unknown.any():
            raise ValueError(f"{column}: не True/False: {out.loc[unknown, column].head(3).tolist()}")
        out[column] = out[column].eq("True")

    for column in TEXT_COLUMNS:
        out[column] = out[column].astype("string")

    log_step(journal, "02_convert_types", "все колонки",
             "числа -> Int64, флаги -> bool, текст -> string",
             "CSV читается как текст; явное приведение ловит нечисловые значения, а не прячет их в NaN",
             len(df), len(out), "ничего: при ошибке разбора скрипт останавливается")
    return out


def drop_exact_duplicates(df, journal):
    """Удаляет только полные копии строк. Повторы id с разным содержимым ловит validate."""
    out = df.drop_duplicates().copy()
    log_step(journal, "03_drop_exact_duplicates", "все колонки",
             "удалить полные дубликаты строк",
             "полная копия строки не несёт новой информации; разные версии одного id не удаляются молча",
             len(df), len(out), "ничего: остаётся одна из одинаковых строк")
    return out


def keep_default_forms(df, journal):
    """Оставляет только основные формы видов."""
    out = df.loc[df["is_default"]].copy()
    log_step(journal, "04_keep_default_forms", "is_default",
             "оставить строки с is_default = True",
             "вопрос про виды покемонов; альтернативные формы посчитали бы один вид дважды",
             len(df), len(out), "мега-эволюции и региональные формы, если сбор расширят за ID 1–1025")
    return out


def add_features(df, journal):
    """Добавляет производные поля для анализа."""
    out = df.copy()
    out["base_stat_total"] = out[STAT_COLUMNS].sum(axis=1)
    out["generation_num"] = out["generation"].map(GENERATION_NUMBERS).astype("Int64")
    out["is_dual_type"] = out["type_2"].notna()
    out["is_special"] = out["is_legendary"] | out["is_mythical"]
    out["height_m"] = out["height"] / 10   # API отдаёт рост в дециметрах
    out["weight_kg"] = out["weight"] / 10  # и вес в гектограммах
    log_step(journal, "05_add_features",
             "base_stat_total, generation_num, is_dual_type, is_special, height_m, weight_kg",
             "производные поля по формулам из словаря данных",
             "BST отвечает на вопрос проекта; is_special нужен, чтобы сравнить типы без легендарных",
             len(df), len(out), "ничего, строки не удаляются")
    return out


def select_columns(df, journal):
    """Оставляет нужные для анализа колонки в понятном порядке."""
    out = df[OUTPUT_COLUMNS].copy()
    log_step(journal, "06_select_columns", "is_default, generation, height, weight",
             "убрать константу is_default и поля, заменённые производными",
             "после шага 04 is_default всегда True; height/weight переведены в м и кг",
             len(df), len(out), "исходные единицы (дм, гг) восстанавливаются умножением на 10")
    return out


def validate(df, journal, raw_rows):
    """Проверяет инварианты, без которых набор нельзя отдавать дальше."""
    assert len(df) / raw_rows >= MIN_KEEP_SHARE, (
        f"Осталось {len(df)} из {raw_rows} строк - меньше {MIN_KEEP_SHARE:.0%}")

    assert df["id"].notna().all() and df["id"].is_unique, (
        "id пустой или повторяется: нужен разбор конфликтующих версий, а не удаление")
    assert df["name"].is_unique, "Имя покемона повторяется"

    missing = df[CRITICAL_COLUMNS].isna().sum()
    assert missing.sum() == 0, f"Пропуски в критических полях: {missing[missing > 0].to_dict()}"

    for column in STAT_COLUMNS:
        assert df[column].between(STAT_MIN, STAT_MAX).all(), (
            f"{column}: значение вне игрового диапазона {STAT_MIN}–{STAT_MAX}")

    assert df["type_1"].isin(KNOWN_TYPES).all(), "Неизвестный основной тип"
    type_2 = df["type_2"].dropna()
    assert type_2.isin(KNOWN_TYPES).all(), "Неизвестный второй тип"
    assert (df["type_1"] != df["type_2"]).fillna(True).all(), "Второй тип совпадает с первым"

    for generation, (first_id, last_id) in GENERATION_ID_RANGES.items():
        rows = df[df["generation_num"] == generation]
        assert rows["id"].between(first_id, last_id).all(), (
            f"Поколение {generation}: id вне диапазона {first_id}–{last_id}")

    assert (df["height_m"] > 0).all() and (df["weight_kg"] > 0).all(), "Нулевой рост или вес"

    log_step(journal, "07_validate", "id, name, type_1, type_2, характеристики, generation_num",
             "assert: ключ, критические поля, диапазоны, типы, поколение по номеру",
             "если проверка падает, набор не сохраняется и причину нужно разобрать",
             len(df), len(df), "ничего, проверка не удаляет строки")
    return df


def describe_extremes(df):
    """Минимум и максимум каждой характеристики с именами покемонов."""
    extremes = {}
    for column in STAT_COLUMNS + ["base_stat_total"]:
        low = df.loc[df[column].idxmin()]
        high = df.loc[df[column].idxmax()]
        extremes[column] = {
            "min": f"{low['name']} = {low[column]}",
            "max": f"{high['name']} = {high[column]}",
        }
    return extremes


def describe_outliers(df):
    """Выбросы по правилу IQR. Только для отчёта: строки не удаляются."""
    q1, q3 = df["base_stat_total"].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    bst_outliers = df.loc[(df["base_stat_total"] < low) | (df["base_stat_total"] > high), "name"]

    # Для отдельных характеристик берём строгую границу 3 IQR, чтобы увидеть только крайние случаи
    far_outliers = {}
    for column in STAT_COLUMNS:
        q1, q3 = df[column].quantile([0.25, 0.75])
        mask = (df[column] < q1 - 3 * (q3 - q1)) | (df[column] > q3 + 3 * (q3 - q1))
        if mask.any():
            far_outliers[column] = df.loc[mask, "name"].tolist()

    return {
        "bst_iqr_bounds": [float(low), float(high)],
        "bst_iqr_outliers": bst_outliers.tolist(),
        "stats_far_outliers_3iqr": far_outliers,
        "bst_median_special": float(df.loc[df["is_special"], "base_stat_total"].median()),
        "bst_median_regular": float(df.loc[~df["is_special"], "base_stat_total"].median()),
        "type_1_counts": {k: int(v) for k, v in df["type_1"].value_counts().items()},
    }


def diagnose(df):
    """Диагностика снимка после приведения типов, до удаления строк."""
    stats = df[STAT_COLUMNS]
    missing = df.isna().sum()
    return {
        "rows": int(len(df)),
        "missing_by_column": {k: int(v) for k, v in missing[missing > 0].items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicated_ids": int(df["id"].duplicated().sum()),
        "duplicated_names": int(df["name"].duplicated().sum()),
        "non_default_forms": int((~df["is_default"]).sum()),
        "stats_outside_1_255": int(((stats < STAT_MIN) | (stats > STAT_MAX)).sum().sum()),
        "zero_height_or_weight": int(((df["height"] <= 0) | (df["weight"] <= 0)).sum()),
        "unknown_type_1": int((~df["type_1"].isin(KNOWN_TYPES)).sum()),
        "legendary": int(df["is_legendary"].sum()),
        "mythical": int(df["is_mythical"].sum()),
        "generations": {k: int(v) for k, v in df["generation"].value_counts().sort_index().items()},
    }


def clean_dataframe(raw):
    """Запускает весь конвейер. Возвращает очищенный набор, журнал и диагностику."""
    journal = []
    typed = (
        raw.copy()
        .pipe(rename_columns, journal)
        .pipe(convert_types, journal)
    )
    diagnostics = diagnose(typed)
    clean = (
        typed
        .pipe(drop_exact_duplicates, journal)
        .pipe(keep_default_forms, journal)
        .pipe(add_features, journal)
        .pipe(select_columns, journal)
        .pipe(validate, journal, len(raw))
    )
    return clean, pd.DataFrame(journal), diagnostics


def find_latest_snapshot():
    """Самый свежий снимок сборщика: имя содержит дату и время, поэтому сортировка по имени."""
    snapshots = sorted(RAW_DIR.glob("pokemon_raw_????????_??????.csv"))
    if not snapshots:
        raise FileNotFoundError("В data/raw нет снимков pokemon_raw_*.csv, сначала запустите src/collect.py")
    return snapshots[-1]


def main():
    parser = argparse.ArgumentParser(description="Очистка снимка PokeAPI")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    input_path = args.input or find_latest_snapshot()
    if not input_path.exists():
        raise FileNotFoundError(f"Нет входного файла: {input_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Всё читается как текст, пропуск - только пустая ячейка
    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False, na_values=[""])
    clean, journal, diagnostics = clean_dataframe(raw)

    report = {
        "input_file": input_path.name,
        "input_rows": int(len(raw)),
        "output_rows": int(len(clean)),
        "raw_diagnostics": diagnostics,
        "extremes": describe_extremes(clean),
        "outliers": describe_outliers(clean),
        "base_stat_total": {
            "min": int(clean["base_stat_total"].min()),
            "median": float(clean["base_stat_total"].median()),
            "max": int(clean["base_stat_total"].max()),
        },
        "checks_passed": [
            "rows_kept_at_least_95_percent",
            "id_not_null_and_unique",
            "name_unique",
            "critical_fields_not_null",
            "stats_within_1_255",
            "known_types_and_type_2_differs",
            "generation_matches_id_range",
            "height_and_weight_positive",
        ],
    }

    clean_path = args.output_dir / "pokemon_clean.csv"
    journal_path = args.output_dir / "cleaning_journal.csv"
    report_path = args.output_dir / "quality_report.json"
    clean.to_csv(clean_path, index=False)
    journal.to_csv(journal_path, index=False)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(journal[["step", "rows_before", "rows_after", "rows_removed"]].to_string(index=False))
    print("\nПроверки пройдены.")
    print(f"Вход: {input_path.name}, строк: {len(raw)} -> {len(clean)}")
    for path in [clean_path, journal_path, report_path]:
        print("Сохранено:", path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


if __name__ == "__main__":
    main()
