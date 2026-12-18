"""
Задача 5: логистическая регрессия для предсказания исхода партии.

Бинарная классификация: победа белых (1) vs не-победа белых (0).
Ничьи объединены с поражениями чёрных.

Автоматически генерирует отчёт reports/prediction_linear/summary.md с графиками.

    python scripts/predict_logistic_regression.py data/processed/sample/games_sample.csv
    python scripts/predict_logistic_regression.py data/processed/sample/games_sample.csv --min-opening-freq 200
"""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    log_loss, brier_score_loss, accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# =============================================================================
# ВСТРОЕННЫЕ ФУНКЦИИ ИЗ analysis_common.py
# =============================================================================

OUT_DIR = Path("reports/prediction_linear")

def nonnegative_integer(series, positive=False):
    values = pd.to_numeric(series, errors="coerce")
    valid = np.isfinite(values) & values.ge(1 if positive else 0) & values.eq(values.round())
    return values.where(valid)


def classify_speed(base, increment):
    base = nonnegative_integer(base)
    increment = nonnegative_integer(increment)
    estimated = base + 40 * increment
    valid = estimated.notna() & estimated.gt(0)
    result = pd.Series("unknown", index=base.index, dtype="str")
    for lower, upper, name in (
        (0, 30, "ultrabullet"), (30, 180, "bullet"), (180, 480, "blitz"),
        (480, 1500, "rapid"), (1500, np.inf, "classical"),
    ):
        result.loc[valid & estimated.ge(lower) & estimated.lt(upper)] = name
    return result


def opening_family(opening: pd.Series) -> pd.Series:
    family = (opening.fillna("").astype(str).str.split(":", n=1).str[0]
              .str.split(",", n=1).str[0].str.replace(r"\s*#\d+$", "", regex=True).str.strip())
    return family.mask(family.isin(["", "?"]), "Unknown")


def eco_group(eco: pd.Series) -> pd.Series:
    letter = eco.fillna("").astype(str).str.strip().str[:1].str.upper()
    return letter.where(letter.isin(list("ABCDE")), "?")


def configure_plots():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 14, "axes.titleweight": "bold",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def savefig(fig, path):
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def md_table(frame):
    if frame.empty:
        return "Нет подходящих наблюдений."
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            value = f"{value:.3f}".rstrip("0").rstrip(".")
        return str(value).replace("|", "\\|").replace("\n", " ")
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join("---" for _ in frame.columns) + " |"]
    rows += ["| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(rows)


def write_metadata(out, paths, args, extra):
    metadata = {
        "inputs": [{"name": p.name, "bytes": p.stat().st_size} for p in paths],
        "parameters": {k: str(v) if isinstance(v, Path) else v
                       for k, v in vars(args).items() if k != "csv"},
        "extra": extra,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "matplotlib": matplotlib.__version__},
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# =============================================================================
# ОСНОВНАЯ ЛОГИКА
# =============================================================================

def load_and_clean(path: Path) -> tuple[pd.DataFrame, int, int]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    # Считаем и удаляем незавершённые партии
    incomplete = int((df["result"] == "*").sum())
    df = df[df["result"] != "*"].copy()

    # Преобразуем рейтинги в числа
    df["white_elo"] = pd.to_numeric(df["white_elo"], errors="coerce")
    df["black_elo"] = pd.to_numeric(df["black_elo"], errors="coerce")

    # Считаем и удаляем партии без рейтингов
    before_rating = len(df)
    df = df.dropna(subset=["white_elo", "black_elo"]).copy()
    missing_rating = before_rating - len(df)

    df["base_sec"] = pd.to_numeric(df["base_sec"], errors="coerce")
    df["inc_sec"] = pd.to_numeric(df["inc_sec"], errors="coerce")

    return df, incomplete, missing_rating


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["elo_diff"] = out["white_elo"] - out["black_elo"]
    out["elo_mean"] = (out["white_elo"] + out["black_elo"]) / 2
    out["speed_classified"] = classify_speed(out["base_sec"], out["inc_sec"])
    out["opening_fam"] = opening_family(out["opening"])
    out["eco_letter"] = eco_group(out["eco"])
    out["year"] = pd.to_datetime(out["utc_date"], errors="coerce").dt.year
    out["target"] = (out["result"] == "1-0").astype(int)
    return out


def compute_elo_baseline(y_true, elo_diff):
    elo_expected = 1 / (1 + 10 ** (-elo_diff / 400))
    return {
        "log_loss": log_loss(y_true, elo_expected),
        "brier_score": brier_score_loss(y_true, elo_expected),
        "accuracy": accuracy_score(y_true, (elo_expected >= 0.5).astype(int)),
    }


def fit_apply_rare_grouping(train_series, test_series, min_freq, rare_label="Rare"):
    counts = train_series.value_counts()
    rare = counts[counts < min_freq].index
    return train_series.replace(rare, rare_label), test_series.replace(rare, rare_label)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="+", help="CSV-файл(ы) для обучения")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-opening-freq", type=int, default=100,
                    help="минимальная частота семейства дебюта в train (по умолчанию 100)")
    return ap.parse_args()


# =============================================================================
# ГРАФИКИ
# =============================================================================

def plot_feature_importance(out_dir: Path, feature_importance: pd.Series):
    """Горизонтальный барчарт топ-15 признаков по абсолютному весу."""
    top = feature_importance.head(15)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#2e86ab" if x >= 0 else "#a23b72" for x in top.values]
    ax.barh(top.index, top.values, color=colors)
    ax.set_xlabel("Вес признака (коэффициент)")
    ax.set_title("Топ-15 признаков по абсолютному значению веса")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.7)
    savefig(fig, out_dir / "feature_importance.png")


def plot_confusion_matrix(out_dir: Path, y_test, y_pred):
    """Матрица ошибок с аннотациями в виде долей."""
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Абсолютные числа
    disp = ConfusionMatrixDisplay(cm, display_labels=["Не победа белых", "Победа белых"])
    disp.plot(ax=axes[0], cmap="Blues", values_format="d", colorbar=False)
    axes[0].set_title("Матрица ошибок (абсолютные числа)")
    axes[0].set_xlabel("Предсказано")
    axes[0].set_ylabel("Фактически")

    # Доли (нормировка по строкам)
    disp2 = ConfusionMatrixDisplay(cm_norm, display_labels=["Не победа белых", "Победа белых"])
    disp2.plot(ax=axes[1], cmap="Blues", values_format=".2f", colorbar=False)
    axes[1].set_title("Матрица ошибок (доли внутри класса)")
    axes[1].set_xlabel("Предсказано")
    axes[1].set_ylabel("Фактически")
    for im in axes[1].images:
        im.set_clim(0, 1)

    savefig(fig, out_dir / "confusion_matrix.png")


def plot_best_openings(out_dir: Path, feature_importance: pd.Series, top_n: int = 5):
    """Топ-N дебютов с наибольшим положительным весом (выгодны белым)."""
    opening_weights = feature_importance[
        feature_importance.index.str.startswith("opening_fam_")
    ].copy()
    opening_weights = opening_weights[~opening_weights.index.str.endswith("_Rare")]
    opening_weights.index = opening_weights.index.str.replace("opening_fam_", "")

    best = opening_weights.nlargest(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(best.index, best.values, color="#2e86ab")
    ax.set_xlabel("Вес признака (коэффициент)")
    ax.set_title(f"Топ-{top_n} дебютов, увеличивающих шансы белых на победу")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.7)

    # Текст внутри баров, белый — не выходит за пределы оси
    for bar in bars:
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        ax.text(width * 0.98, y, f" {width:+.3f}",
                va="center", ha="right",
                fontsize=10, color="white", fontweight="bold")

    # bbox_inches="tight" автоматически расширяет фигуру под длинные названия
    fig.savefig(out_dir / "best_openings.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_worst_openings(out_dir: Path, feature_importance: pd.Series, top_n: int = 5):
    """Топ-N дебютов с наибольшим отрицательным весом (невыгодны белым)."""
    opening_weights = feature_importance[
        feature_importance.index.str.startswith("opening_fam_")
    ].copy()
    opening_weights = opening_weights[~opening_weights.index.str.endswith("_Rare")]
    opening_weights.index = opening_weights.index.str.replace("opening_fam_", "")

    worst = opening_weights.nsmallest(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(worst.index, worst.values, color="#a23b72")
    ax.set_xlabel("Вес признака (коэффициент)")
    ax.set_title(f"Топ-{top_n} дебютов, уменьшающих шансы белых на победу")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.7)

    # Текст внутри баров, белый
    for bar in bars:
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        # Для отрицательных: размещаем близко к правому краю бара (ближе к 0)
        # Текст идёт влево от этой точки, оставаясь на баре
        x = width * 0.05
        ax.text(x, y, f" {width:+.3f}",
                va="center", ha="right",
                fontsize=10, color="white", fontweight="bold")

    fig.savefig(out_dir / "worst_openings.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# ОТЧЁТ
# =============================================================================

def write_report(out_dir: Path, paths, args, metrics, elo_metrics,
                 feature_importance: pd.Series, n_train: int, n_test: int,
                 n_incomplete: int, n_missing_rating: int, n_total: int):
    """Генерирует summary.md с текстом, таблицами и встроенными картинками."""
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Задача 5 — логистическая регрессия",
        "",
        "## Данные и метод",
        "",
        "Входные файлы: " + ", ".join(f"`{p.name}`" for p in paths) + ".",
        "",
        "Классификация контроля: по современным границам Lichess "
        "(`base_sec + 40 × inc_sec`). Метка `speed` из PGN не используется.",
        "",
        "Целевая переменная: бинарная — победа белых (`1-0`) против "
        "не-победы белых (`0-1` и `1/2-1/2`). Ничьи объединены с поражениями "
        "чёрных, чтобы свести исход партии к бинарному событию: победа белых "
        "или отсутствие победы белых.",
        "",
        "Признаки: разница и средний рейтинг пары, классифицированный контроль "
        "времени, буква ECO (A–E), семейство дебюта (с отсечением редких), год.",
        "",
        f"Отсечение редких дебютов: семейства, встречающиеся в train реже "
        f"{args.min_opening_freq} раз, объединены в категорию `Rare`.",
        "",
        "## Качество данных",
        "",
        f"- Всего строк в файле: {n_total:,}",
        f"- Удалено незавершённых партий (`result == *`): {n_incomplete:,}",
        f"- Удалено партий с пропущенными рейтингами: {n_missing_rating:,}",
        f"- Итого в анализе: "
        f"{n_total - n_incomplete - n_missing_rating:,} партий",
        f"- Обучающая выборка: {n_train:,}",
        f"- Тестовая выборка: {n_test:,}",
        "",
        "## Метрики качества",
        "",
        "| Модель | Log Loss | Brier Score | Accuracy |",
        "| :--- | :--- | :--- | :--- |",
        f"| Базовая (формула Эло) | {elo_metrics['log_loss']:.4f} | {elo_metrics['brier_score']:.4f} | {elo_metrics['accuracy']:.4f} |",
        f"| Логистическая регрессия | {metrics['log_loss']:.4f} | {metrics['brier_score']:.4f} | {metrics['accuracy']:.4f} |",
        "",
        "Log Loss и Brier Score — вероятностные метрики, они являются целевыми "
        "для этой задачи. Accuracy приведена для справки",
        "",
        "## Матрица ошибок",
        "",
        "![Матрица ошибок](confusion_matrix.png)",
        "",
        "Левая панель — абсолютные числа, правая — доли внутри каждого "
        "фактического класса. По диагонали — правильные предсказания.",
        "",
        "## Лучшие и худшие дебюты для белых",
        "",
        "![Лучшие дебюты](best_openings.png)",
        "",
        "Дебюты с наибольшим положительным весом: при прочих равных "
        "(рейтинг, контроль времени) они увеличивают вероятность победы "
        "белых. Категория `Rare` исключена из визуализации.",
        "",
        "## Худшие дебюты для белых",
        "",
        "![Худшие дебюты](worst_openings.png)",
        "",
        "Дебюты с наибольшим отрицательным весом: при прочих равных они "
        "уменьшают вероятность победы белых. Это может отражать как "
        "объективную слабость дебюта, так и то, что его чаще выбирают "
        "игроки, уже находящиеся в проигрышной позиции.",
        "",
        "## Важность признаков",
        "",
        "![Важность признаков](feature_importance.png)",
        "",
        "Синие бары — признаки, увеличивающие вероятность победы белых; "
        "розовые — уменьшающие. Длина бара отражает абсолютное значение "
        "коэффициента.",
        "",
        "## Топ-15 признаков по весу",
        "",
    ]

    # Таблица топ-15 признаков
    top_table = pd.DataFrame({
        "Признак": feature_importance.head(15).index,
        "Вес": feature_importance.head(15).values,
    })
    lines.append(md_table(top_table))
    lines += [
        "",
        "## Параметры запуска",
        "",
        f"- Входные файлы: {', '.join(p.name for p in paths)}",
        f"- Доля тестовой выборки: {args.test_size}",
        f"- Seed: {args.seed}",
        f"- Порог редких дебютов: {args.min_opening_freq}",
        f"- Максимум итераций оптимизатора: 1000",
        "",
        "## Ограничения",
        "",
        ("- Признаки берутся только из информации, известной до или в начале "
        "партии. Запрещённые колонки (`n_plies`, `termination`, `*_acpl`, "
        "`*_blunders`, `white_diff`, `black_diff`, `has_eval`, `has_clock`, "
        "`evals`) не используются."),
        ("- Разбиение случайное, с фиксированным seed."),
        ("- Признак `year` на данных одного месяца не несёт информации. "
        "Он становится полезным после сборки датасета за несколько лет."),
        ("- Логистическая регрессия предполагает линейную зависимость "
        "логарифма шансов от признаков. Нелинейные эффекты (например, "
        "взаимодействие дебюта и разницы рейтингов) модель не улавливает."),
        "",
        "## Файлы отчёта",
        "",
        "- `summary.md`: этот отчёт.",
        "- `feature_importance.png`: важность признаков.",
        "- `confusion_matrix.png`: матрица ошибок.",
        "- `best_openings.png`: лучшие дебюты для белых.",
        "- `worst_openings.png`: худшие дебюты для белых.",
        "- `metrics.csv`: метрики базовой и обученной модели.",
        "- `feature_weights.csv`: веса всех признаков.",
        "- `run_metadata.json`: входные файлы, параметры, версии библиотек.",
        "",
    ]

    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def save_tables(out_dir: Path, metrics, elo_metrics, feature_importance: pd.Series):
    """Сохраняет CSV с метриками и весами признаков."""
    metrics_df = pd.DataFrame([
        {"model": "elo_baseline", **elo_metrics},
        {"model": "logistic_regression", **metrics},
    ])
    metrics_df.to_csv(out_dir / "metrics.csv", index=False, float_format="%.6f")

    weights_df = pd.DataFrame({
        "feature": feature_importance.index,
        "weight": feature_importance.values,
    })
    weights_df.to_csv(out_dir / "feature_weights.csv", index=False, float_format="%.6f")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    args = parse_args()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Загрузка
    paths = [Path(p).resolve() for p in args.csv]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"файл не найден: {p}")

    print(f"Загрузка данных: {', '.join(p.name for p in paths)}...")
    frames = []
    total_incomplete = 0
    total_missing_rating = 0
    total_rows = 0

    for p in paths:
        df_part, incomplete, missing_rating = load_and_clean(p)

        frames.append(df_part)
        total_incomplete += incomplete
        total_missing_rating += missing_rating

        # Восстанавливаем исходное число строк до очистки
        total_rows += len(df_part) + incomplete + missing_rating

    df = pd.concat(frames, ignore_index=True)
    n_total_raw = total_rows

    print(f"Удалено незавершённых партий: {total_incomplete}")
    print(f"Удалено партий без рейтингов: {total_missing_rating}")
    print(f"После очистки: {len(df)} партий")

    # Признаки
    print("Создание признаков...")
    df = create_features(df)
    kings_pawn = df[df["opening_fam"] == "King's Pawn Game"]
    print("King's Pawn по контролю времени:")
    print(kings_pawn["speed_classified"].value_counts())
    print("\nKing's Pawn — средний рейтинг белых:", kings_pawn["white_elo"].mean())
    print("King's Pawn — средний рейтинг чёрных:", kings_pawn["black_elo"].mean())
    print("\nВесь датасет — средний рейтинг белых:", df["white_elo"].mean())

    n_white_wins = int(df["target"].sum())
    print(f"  побед белых: {n_white_wins} ({n_white_wins/len(df)*100:.1f}%)")
    print(f"  не-побед белых: {len(df) - n_white_wins} ({(len(df) - n_white_wins)/len(df)*100:.1f}%)")

    numeric_features = ["elo_diff", "elo_mean"]
    categorical_features = ["speed_classified", "eco_letter", "opening_fam", "year"]

    X = df[numeric_features + categorical_features].copy()
    y = df["target"].values

    for col in categorical_features:
        X[col] = X[col].fillna("unknown").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(f"  train: {len(X_train)}, test: {len(X_test)}")

    # Отсечение редких
    print(f"Отсечение редких категорий opening_fam (порог: {args.min_opening_freq})...")
    before_unique = X_train["opening_fam"].nunique()
    X_train["opening_fam"], X_test["opening_fam"] = fit_apply_rare_grouping(
        X_train["opening_fam"], X_test["opening_fam"],
        min_freq=args.min_opening_freq,
    )
    after_unique = X_train["opening_fam"].nunique()
    n_rare_train = int((X_train["opening_fam"] == "Rare").sum())
    n_rare_test = int((X_test["opening_fam"] == "Rare").sum())
    print(f"  уникальных семейств: {before_unique} -> {after_unique}")
    print(f"  в категории 'Rare': train={n_rare_train}, test={n_rare_test}")

    # Обучение
    configure_plots()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical_features),
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=args.seed)),
    ])

    print("Обучение модели...")
    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    metrics = {
        "log_loss": log_loss(y_test, y_proba),
        "brier_score": brier_score_loss(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
    }
    elo_metrics = compute_elo_baseline(y_test, X_test["elo_diff"].values)

    # Веса признаков
    classifier = model.named_steps["classifier"]
    feature_names = (
        numeric_features +
        list(model.named_steps["preprocessor"]
             .named_transformers_["cat"]
             .get_feature_names_out(categorical_features))
    )
    coef = classifier.coef_[0]
    feature_importance = pd.Series(coef, index=feature_names)
    feature_importance = feature_importance.reindex(
        feature_importance.abs().sort_values(ascending=False).index
    )

    # Вывод в консоль
    print(f"\nLog Loss:  Эло={elo_metrics['log_loss']:.4f}, Модель={metrics['log_loss']:.4f}")
    print(f"Brier:     Эло={elo_metrics['brier_score']:.4f}, Модель={metrics['brier_score']:.4f}")
    print(f"Accuracy:  Эло={elo_metrics['accuracy']:.4f}, Модель={metrics['accuracy']:.4f}")

    # Графики
    print("\nГенерация графиков...")
    plot_feature_importance(out_dir, feature_importance)
    plot_confusion_matrix(out_dir, y_test, y_pred)
    plot_best_openings(out_dir, feature_importance)
    plot_worst_openings(out_dir, feature_importance)
    # Отчёт и таблицы
    print("Запись отчёта...")
    write_report(out_dir, paths, args, metrics, elo_metrics,
                 feature_importance, len(X_train), len(X_test),
                 total_incomplete, total_missing_rating, n_total_raw)
    save_tables(out_dir, metrics, elo_metrics, feature_importance)
    write_metadata(out_dir, paths, args, {
        "n_total_raw": n_total_raw,
        "n_removed_incomplete": total_incomplete,
        "n_removed_missing_rating": total_missing_rating,
        "n_after_clean": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_opening_families_before": int(before_unique),
        "n_opening_families_after": int(after_unique),
        "n_rare_train": n_rare_train,
        "n_rare_test": n_rare_test,
        "metrics": {**metrics, **elo_metrics},
    })

    print(f"\nГотово: {out_dir}/summary.md")
    print(
        "  Графики: feature_importance.png, confusion_matrix.png, "
        "best_openings.png, worst_openings.png"
    )
    print(f"  Таблицы: metrics.csv, feature_weights.csv")


if __name__ == "__main__":
    main()