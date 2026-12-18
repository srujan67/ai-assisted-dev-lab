"""Build an offline-friendly, interactive HTML dashboard from the survey CSV."""

import json
import math
from difflib import get_close_matches
from pathlib import Path

import pandas as pd


# These are the exact column names found in the supplied CSV.
SECTION = "Section"
SLEEP = "Hours of sleep last night"
DRINK = "Tea, coffee or neither"
FOOD = "Biryani, dosa or pizza, if you could only eat one forever?"
LANGUAGE = "Favourite programming language"
PYTHON_COMFORT = "How comfortable are you with python"
AI_TOOLS = "Do you already use AI tools for coding?"
GIT_COMFORT = "How familiar are you with Git"
SCREEN_TIME = "Daily screen time in hours"
COMMUTE = "Commute to college in minutes"
MOVIE = "Favorite movie watched in 2026"
IPL_TEAM = "Favourite IPL team"
MUSIC_PLATFORMS = "How do you listen to music?"
SINGER = "Favourite singer"
WRAPPED = (
    "How many minutes did you listen to music in your most recent Wrapped "
    "(Spotify or YouTube Music) - optional"
)

FREE_TEXT_COLUMNS = {MOVIE, SINGER}
NUMERIC_COLUMNS = [
    SECTION,
    SLEEP,
    PYTHON_COMFORT,
    GIT_COMFORT,
    SCREEN_TIME,
    COMMUTE,
    WRAPPED,
]
METRIC_COLUMNS = [
    SLEEP,
    PYTHON_COMFORT,
    GIT_COMFORT,
    SCREEN_TIME,
    COMMUTE,
    WRAPPED,
]
FIELD_NAMES = {
    SECTION: "section",
    SLEEP: "sleep",
    DRINK: "drink",
    FOOD: "food",
    LANGUAGE: "language",
    PYTHON_COMFORT: "python_comfort",
    AI_TOOLS: "ai_tools",
    GIT_COMFORT: "git_comfort",
    SCREEN_TIME: "screen_time",
    COMMUTE: "commute",
    MOVIE: "movie",
    IPL_TEAM: "ipl_team",
    MUSIC_PLATFORMS: "platforms",
    SINGER: "singer",
    WRAPPED: "wrapped_minutes",
}

# Filler words are removed before looking up an explicit language alias.
LANGUAGE_FILLER_WORDS = {"programming", "language", "lang"}
LANGUAGE_ALIASES = {
    "c": "C",
    "c++": "C++",
    "cpp": "C++",
    "c plus plus": "C++",
    "c#": "C#",
    "c sharp": "C#",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "python": "Python",
    "py": "Python",
    "python3": "Python",
}
MISSING_TEXT = {"", "nan", "none", "n/a"}


# Normalize one response according to the kind of column it belongs to.
def normalize_text(value, column_type):
    if pd.isna(value):
        return None

    text = " ".join(str(value).strip().split())
    comparison = text.casefold()
    if comparison in MISSING_TEXT:
        return None

    if column_type == "programming_language":
        words = [
            word
            for word in comparison.split()
            if word not in LANGUAGE_FILLER_WORDS
        ]
        lookup_key = " ".join(words)
        return LANGUAGE_ALIASES.get(lookup_key, comparison)

    if column_type == "free_text":
        return text

    # Category and platform values use a lowercase comparison form.
    return comparison


# Locate either the requested underscore filename or the supplied spaced filename.
def locate_csv():
    script_folder = Path(__file__).resolve().parent
    for folder in (script_folder, Path.cwd()):
        for filename in ("Class_survey.csv", "Class survey.csv"):
            candidate = folder / filename
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        "Put Class_survey.csv or Class survey.csv next to this script "
        "or run it from the folder containing the CSV."
    )


# Print the actual headers, types, row count, and missing values before analysis.
def inspect_csv(raw, csv_path):
    print("CSV INSPECTION")
    print(f"File: {csv_path.name}")
    print(f"Rows: {len(raw)}")
    print("Real column names:")
    for column in raw.columns:
        print(f"  - {column}")
    print("Data types:")
    for column, dtype in raw.dtypes.items():
        print(f"  - {column}: {dtype}")
    print("Missing values:")
    for column, count in raw.isna().sum().items():
        print(f"  - {column}: {count}")
    print()


# Normalize free-text labels, grouping case variants and close spellings.
def normalize_free_text_column(series, column, report, changed_rows):
    cleaned = series.map(lambda value: normalize_text(value, "free_text"))
    spellings = {}
    for index, value in cleaned.items():
        if value is None or pd.isna(value):
            continue
        key = value.casefold()
        spellings.setdefault(key, {})
        spellings[key][value] = spellings[key].get(value, 0) + 1

    frequency = {
        key: sum(variants.values()) for key, variants in spellings.items()
    }
    display_names = {
        key: max(variants, key=variants.get) for key, variants in spellings.items()
    }
    canonical_keys = []
    canonical_for = {}

    for key in sorted(frequency, key=lambda item: (-frequency[item], item)):
        matches = get_close_matches(
            key, canonical_keys, n=1, cutoff=0.85
        )
        if matches and _same_numbered_title(key, matches[0]):
            canonical_for[key] = matches[0]
        else:
            canonical_keys.append(key)
            canonical_for[key] = key

    canonical_display = {}
    for key in canonical_keys:
        canonical_display[key] = display_names[key]

    output = []
    for index, value in cleaned.items():
        if value is None or pd.isna(value):
            output.append(None)
            continue
        key = value.casefold()
        canonical_key = canonical_for[key]
        display_value = canonical_display[canonical_key]
        output.append(display_value)
        if value != display_value:
            report.add((column, value, display_value))
            changed_rows.add(index)
    return pd.Series(output, index=series.index, dtype="object")


# Avoid merging distinct sequel titles that differ by a number.
def _same_numbered_title(left, right):
    left_numbers = [word for word in left.split() if word.isdigit()]
    right_numbers = [word for word in right.split() if word.isdigit()]
    return left_numbers == right_numbers


# Convert columns to their display values and record every text merge.
def normalize_columns(raw):
    data = pd.DataFrame(index=raw.index)
    data["student_id"] = range(1, len(raw) + 1)
    report = set()
    changed_rows = set()

    for source_column in (DRINK, FOOD, AI_TOOLS, IPL_TEAM):
        field = FIELD_NAMES[source_column]
        values = raw[source_column].map(
            lambda value: normalize_text(value, "category")
        )
        data[field] = values
        for index, (original, normalized) in zip(
            raw[source_column].index, zip(raw[source_column], values)
        ):
            if pd.notna(normalized) and str(original).strip() != normalized:
                report.add((source_column, str(original), normalized))
                changed_rows.add(index)

    language_values = raw[LANGUAGE].map(
        lambda value: normalize_text(value, "programming_language")
    )
    data["language"] = language_values
    for index, original in raw[LANGUAGE].items():
        normalized = language_values.loc[index]
        if pd.notna(normalized) and str(original).strip() != normalized:
            report.add((LANGUAGE, str(original), normalized))
            changed_rows.add(index)

    for source_column in (MOVIE, SINGER):
        data[FIELD_NAMES[source_column]] = normalize_free_text_column(
            raw[source_column], source_column, report, changed_rows
        )

    platform_values = []
    for index, value in raw[MUSIC_PLATFORMS].items():
        if normalize_text(value, "category") is None:
            platform_values.append([])
            continue
        parts = []
        for part in str(value).split(";"):
            normalized = normalize_text(part, "multi_select")
            if normalized is None:
                continue
            parts.append(normalized)
            if part.strip() != normalized:
                report.add((MUSIC_PLATFORMS, part.strip(), normalized))
                changed_rows.add(index)
        platform_values.append(parts)
    data["platforms"] = platform_values

    coercion_failures = {}
    coercion_failure_rows = set()
    for source_column in NUMERIC_COLUMNS:
        original = raw[source_column]
        numeric_input = original.copy()
        if source_column == WRAPPED:
            numeric_input = (
                original.astype("string")
                .str.strip()
                .str.replace(",", "", regex=False)
                .str.replace(" minutes", "", case=False, regex=False)
                .str.replace(" minute", "", case=False, regex=False)
                .str.replace(" mins", "", case=False, regex=False)
                .str.replace(" min", "", case=False, regex=False)
                .str.replace("+", "", regex=False)
            )
        converted = pd.to_numeric(numeric_input, errors="coerce")
        source_present = original.map(
            lambda value: normalize_text(value, "category") is not None
        )
        failed = source_present & converted.isna()
        coercion_failures[source_column] = int(failed.sum())
        changed_rows.update(raw.index[failed])
        coercion_failure_rows.update(raw.index[failed])
        data[FIELD_NAMES[source_column]] = converted

    ranges = {
        SECTION: (1, None),
        SLEEP: (0, 24),
        PYTHON_COMFORT: (1, 5),
        GIT_COMFORT: (1, 5),
        SCREEN_TIME: (0, 24),
        COMMUTE: (0, None),
        WRAPPED: (0, None),
    }
    invalid_values = {}
    for source_column, (minimum, maximum) in ranges.items():
        field = FIELD_NAMES[source_column]
        values = data[field]
        invalid = values.notna()
        if minimum is not None:
            invalid &= values < minimum
        if maximum is not None:
            invalid |= values.notna() & (values > maximum)
        invalid_values[source_column] = data.loc[
            invalid, ["student_id", field]
        ].copy()
        data.loc[invalid, field] = float("nan")
        changed_rows.update(data.index[invalid])

    data["section"] = data["section"].map(
        lambda value: int(value) if pd.notna(value) else None
    )
    return (
        data,
        report,
        changed_rows,
        coercion_failures,
        coercion_failure_rows,
        invalid_values,
    )


# Identify IQR outliers but keep them in the data and label their rows.
def flag_outliers(data):
    outliers = {}
    row_flags = {index: [] for index in data.index}

    for source_column in METRIC_COLUMNS:
        field = FIELD_NAMES[source_column]
        values = data[field].dropna()
        if values.empty:
            outliers[source_column] = {
                "count": 0,
                "lower": None,
                "upper": None,
                "rows": [],
            }
            continue

        lower_quartile = values.quantile(0.25)
        upper_quartile = values.quantile(0.75)
        spread = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * spread
        upper_bound = upper_quartile + 1.5 * spread
        mask = data[field].notna() & (
            (data[field] < lower_bound) | (data[field] > upper_bound)
        )
        flagged = data.loc[mask, ["student_id", field]]
        outliers[source_column] = {
            "count": len(flagged),
            "lower": float(lower_bound),
            "upper": float(upper_bound),
            "rows": [
                {
                    "student_id": int(row["student_id"]),
                    "value": float(row[field]),
                }
                for _, row in flagged.iterrows()
            ],
        }
        for index in data.index[mask]:
            row_flags[index].append(field)

    data["outlier_metrics"] = [
        row_flags[index] for index in data.index
    ]
    return outliers


# Safely convert pandas and Python values before writing JSON.
def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# Return a useful mean, or None when a group has no numeric answers.
def mean_or_none(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


# Make frequency tables easy to save and reuse in Python and JavaScript.
def frequency_table(series):
    return {
        str(key): int(value)
        for key, value in series.dropna().value_counts().items()
    }


# Find the closest student to class averages using z-scores.
def find_average_student(data):
    fields = [
        "sleep",
        "python_comfort",
        "git_comfort",
        "screen_time",
        "commute",
        "wrapped_minutes",
    ]
    values = data[fields].copy()
    wrapped_outliers = set(
        data.index[data["outlier_metrics"].map(lambda flags: "wrapped_minutes" in flags)]
    )
    if wrapped_outliers:
        values.loc[list(wrapped_outliers), "wrapped_minutes"] = float("nan")
    means = values.mean()
    deviations = values.std(ddof=0)
    deviations[deviations == 0] = float("nan")
    z_scores = (values - means) / deviations
    distances = z_scores.pow(2).mean(axis=1, skipna=True).pow(0.5).dropna()
    if distances.empty:
        return None

    index = distances.idxmin()
    student = data.loc[index]
    return {
        "student_id": int(student["student_id"]),
        "distance": float(distances.loc[index]),
        "numeric_answers": {
            field: json_safe(student[field])
            for field in fields
            if pd.notna(student[field])
            and not (
                field == "wrapped_minutes"
                and "wrapped_minutes" in student["outlier_metrics"]
            )
        },
        "means": {
            field: json_safe(value) for field, value in means.items()
        },
    }


# Compute section summaries, awards, and all key statistics in Python.
def build_results(
    data,
    raw,
    outliers,
    report,
    changed_rows,
    coercion_failures,
    coercion_failure_rows,
    invalid_values,
):
    section_data = data.dropna(subset=["section"]).copy()
    sections = sorted(section_data["section"].unique().tolist())
    by_section = {}

    for section, group in section_data.groupby("section"):
        by_section[str(int(section))] = {
            "students": int(len(group)),
            "average_sleep": mean_or_none(group["sleep"]),
            "average_screen_time": mean_or_none(group["screen_time"]),
            "average_python_comfort": mean_or_none(group["python_comfort"]),
            "average_git_comfort": mean_or_none(group["git_comfort"]),
        }

    drink_sleep = (
        data.dropna(subset=["drink", "sleep"])
        .groupby("drink")["sleep"]
        .mean()
        .to_dict()
    )
    ai_users = data["ai_tools"].isin(["yes", "sometimes"])
    ai_comfort = {
        "users": mean_or_none(data.loc[ai_users, "python_comfort"]),
        "non_users": mean_or_none(
            data.loc[data["ai_tools"] == "no", "python_comfort"]
        ),
    }
    food_counts = frequency_table(data["food"])
    food_total = sum(food_counts.values())
    food_percentages = {
        key: (value / food_total * 100) if food_total else None
        for key, value in food_counts.items()
    }
    platform_counts = {}
    for platforms in data["platforms"]:
        for platform in platforms:
            platform_counts[platform] = platform_counts.get(platform, 0) + 1

    pairs = data[["screen_time", "sleep"]].dropna()
    screen_sleep_correlation = (
        float(pairs["screen_time"].corr(pairs["sleep"]))
        if len(pairs) > 1
        else None
    )

    sleepiest_section = None
    section_sleep_means = section_data.groupby("section")["sleep"].mean().dropna()
    if not section_sleep_means.empty:
        sleepiest_section = {
            "section": int(section_sleep_means.idxmax()),
            "average_sleep": float(section_sleep_means.max()),
        }

    screen_heaviest_section = None
    section_screen_means = section_data.groupby("section")["screen_time"].mean().dropna()
    if not section_screen_means.empty:
        screen_heaviest_section = {
            "section": int(section_screen_means.idxmax()),
            "average_screen_time": float(section_screen_means.max()),
        }

    commute_rows = data.dropna(subset=["commute"])
    longest_commute = None
    if not commute_rows.empty:
        row = commute_rows.loc[commute_rows["commute"].idxmax()]
        longest_commute = {
            "student_id": int(row["student_id"]),
            "minutes": float(row["commute"]),
        }

    eligible_wrapped = data.dropna(subset=["wrapped_minutes"])
    wrapped_outlier_indices = set(
        data.index[
            data["outlier_metrics"].map(
                lambda flags: "wrapped_minutes" in flags
            )
        ]
    )
    eligible_wrapped = eligible_wrapped.loc[
        ~eligible_wrapped.index.isin(wrapped_outlier_indices)
    ]
    biggest_listener = None
    if not eligible_wrapped.empty:
        row = eligible_wrapped.loc[eligible_wrapped["wrapped_minutes"].idxmax()]
        biggest_listener = {
            "student_id": int(row["student_id"]),
            "minutes": float(row["wrapped_minutes"]),
        }

    comfort_by_ai_section = {}
    for (section, ai_answer), group in section_data.groupby(
        ["section", "ai_tools"], dropna=True
    ):
        comfort_by_ai_section.setdefault(str(int(section)), {})[
            str(ai_answer)
        ] = mean_or_none(group["python_comfort"])

    rows = []
    for _, row in data.iterrows():
        clean_row = {
            field: json_safe(row[field])
            for field in FIELD_NAMES.values()
            if field in data.columns
        }
        clean_row["student_id"] = int(row["student_id"])
        clean_row["outlier_metrics"] = row["outlier_metrics"]
        rows.append(clean_row)

    invalid_cell_count = sum(len(rows_for_field) for rows_for_field in invalid_values.values())
    invalid_row_indices = set()
    for rows_for_field in invalid_values.values():
        invalid_row_indices.update(rows_for_field.index)
    invalid_row_indices.update(coercion_failure_rows)
    outlier_row_indices = {
        index
        for index, flags in data["outlier_metrics"].items()
        if flags
    }
    normalization_report = [
        {"column": column, "from": old, "to": new}
        for column, old, new in sorted(report)
    ]
    total_outlier_cells = sum(info["count"] for info in outliers.values())
    summary = {
        "student_count": int(len(data)),
        "section_count": int(len(sections)),
        "sections": [int(section) for section in sections],
        "average_sleep": mean_or_none(data["sleep"]),
        "minimum_sleep": (
            float(data["sleep"].min()) if data["sleep"].notna().any() else None
        ),
        "maximum_sleep": (
            float(data["sleep"].max()) if data["sleep"].notna().any() else None
        ),
        "average_screen_time": mean_or_none(data["screen_time"]),
        "average_python_comfort": mean_or_none(data["python_comfort"]),
        "mode_food": (
            data["food"].mode().iloc[0] if not data["food"].mode().empty else None
        ),
        "mode_drink": (
            data["drink"].mode().iloc[0] if not data["drink"].mode().empty else None
        ),
        "language_counts": frequency_table(data["language"]),
        "food_counts": food_counts,
        "food_percentages": food_percentages,
        "drink_counts": frequency_table(data["drink"]),
        "drink_sleep_means": drink_sleep,
        "ai_python_comfort": ai_comfort,
        "python_comfort_by_section": {
            str(int(section)): mean_or_none(group["python_comfort"])
            for section, group in section_data.groupby("section")
        },
        "comfort_by_ai_section": comfort_by_ai_section,
        "screen_sleep_correlation": screen_sleep_correlation,
        "music_platform_counts": platform_counts,
        "top_singers": [
            {"name": str(name), "count": int(count)}
            for name, count in data["singer"].dropna().value_counts().head(5).items()
        ],
        "ipl_team_counts": frequency_table(data["ipl_team"]),
        "movie_counts": frequency_table(data["movie"]),
        "by_section": by_section,
        "awards": {
            "sleepiest_section": sleepiest_section,
            "most_screen_time_section": screen_heaviest_section,
            "longest_commute": longest_commute,
            "biggest_music_listener": biggest_listener,
        },
        "average_student": find_average_student(data),
        "data_quality": {
            "original_rows": int(len(raw)),
            "rows_cleaned": int(len(set(changed_rows))),
            "rows_with_invalid_numeric_values": int(len(invalid_row_indices)),
            "invalid_numeric_cells": int(invalid_cell_count + sum(coercion_failures.values())),
            "coercion_failures": {
                source: int(count) for source, count in coercion_failures.items()
            },
            "impossible_values": {
                source: [
                    {
                        "student_id": int(row["student_id"]),
                        "value": json_safe(row[FIELD_NAMES[source]]),
                    }
                    for _, row in values.iterrows()
                ]
                for source, values in invalid_values.items()
            },
            "outlier_cells": int(total_outlier_cells),
            "rows_with_outliers": int(len(outlier_row_indices)),
            "outliers_by_column": outliers,
            "missing_after_cleaning": {
                field: int(data[field].isna().sum())
                for field in FIELD_NAMES.values()
                if field in data.columns and field != "platforms"
            },
            "normalization_merges": normalization_report,
        },
    }
    return json_safe({"summary": summary, "students": rows})


# Print each text merge so it can be checked by the person running the script.
def print_normalization_report(report):
    print("NORMALISATION REPORT")
    if not report:
        print("- No text merges were needed.")
    else:
        for column, old, new in sorted(report):
            print(f"- {column}: {old!r} -> {new!r}")


# Print a concise set of computed answers after analysis.
def print_console_reports(results):
    summary = results["summary"]
    print()
    print("KEY ANSWERS")
    print(f"- Students: {summary['student_count']}")
    print(f"- Sections: {summary['section_count']}")
    print(f"- Average sleep: {format_number(summary['average_sleep'])} hours")
    print(
        "- Average screen time: "
        f"{format_number(summary['average_screen_time'])} hours/day"
    )
    print(f"- Most common food: {summary['mode_food']}")
    print(
        "- Screen time/sleep correlation: "
        f"{format_number(summary['screen_sleep_correlation'])}"
    )
    for award, value in summary["awards"].items():
        print(f"- {award.replace('_', ' ').title()}: {value}")


# Format a number without failing on missing values.
def format_number(value):
    return f"{value:.2f}" if value is not None else "not available"


# The HTML, CSS, and JavaScript are embedded so the dashboard works offline.
HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>Class Survey // Mission Control</title>
<style>
:root {
  color-scheme: dark;
  --bg: #090c14; --panel: rgba(18, 24, 39, .82); --panel-strong: #121827;
  --text: #eef4ff; --muted: #9aa8bd; --line: rgba(160, 183, 219, .18);
  --accent: #61f5d2; --accent2: #ff6b9a; --gold: #ffd166;
  --shadow: 0 18px 50px rgba(0, 0, 0, .28);
}
[data-theme="light"] {
  color-scheme: light;
  --bg: #eaf0f6; --panel: rgba(255,255,255,.86); --panel-strong: #fff;
  --text: #142033; --muted: #53647b; --line: rgba(40, 63, 91, .16);
  --accent: #007f72; --accent2: #b51e58; --gold: #8a5c00;
  --shadow: 0 16px 40px rgba(40, 63, 91, .12);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; min-height: 100vh; color: var(--text); background-color: var(--bg);
  background-image: linear-gradient(rgba(96, 129, 175, .055) 1px, transparent 1px),
    linear-gradient(90deg, rgba(96, 129, 175, .055) 1px, transparent 1px),
    radial-gradient(ellipse at 18% 0%, rgba(35, 205, 176, .13), transparent 36%),
    radial-gradient(ellipse at 90% 12%, rgba(255, 86, 139, .11), transparent 30%);
  background-size: 32px 32px, 32px 32px, auto, auto;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
button { font: inherit; }
.shell { max-width: 1440px; margin: auto; padding: 22px clamp(14px, 3vw, 42px) 50px; }
.topline, .brand, .header-actions, .filters, .card-head, .hero-title, .inline-stat {
  display: flex; align-items: center;
}
.topline { justify-content: space-between; gap: 16px; margin-bottom: 24px; }
.brand { gap: 12px; font-size: .78rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.brand-mark { width: 34px; height: 34px; display: grid; place-items: center; border: 1px solid var(--accent);
  color: var(--accent); border-radius: 9px; box-shadow: 0 0 22px rgba(97,245,210,.17); font-family: ui-monospace, monospace; }
.header-actions { gap: 10px; }
.theme-button, .filter-pill, .fact-button {
  color: var(--text); background: var(--panel); border: 1px solid var(--line); cursor: pointer;
  transition: transform .18s ease, border-color .18s ease, background .18s ease;
}
.theme-button { border-radius: 999px; padding: 9px 13px; font-size: .8rem; }
.theme-button:hover, .filter-pill:hover, .fact-button:hover { transform: translateY(-2px); border-color: var(--accent); }
.hero { position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 24px;
  background: linear-gradient(115deg, rgba(22,33,52,.96), rgba(15,21,36,.83)); box-shadow: var(--shadow);
  padding: clamp(22px, 4vw, 46px); animation: rise .65s ease both; }
[data-theme="light"] .hero { background: linear-gradient(115deg, rgba(255,255,255,.98), rgba(243,248,255,.9)); }
.hero:after { content: ""; position: absolute; width: 280px; height: 280px; right: -40px; top: -90px;
  border: 1px solid rgba(97,245,210,.18); border-radius: 50%; box-shadow: 0 0 0 24px rgba(97,245,210,.025), 0 0 0 50px rgba(97,245,210,.02); }
.eyebrow { color: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .72rem;
  letter-spacing: .16em; text-transform: uppercase; }
.hero-title { align-items: flex-start; justify-content: space-between; gap: 30px; }
h1 { margin: 9px 0 8px; max-width: 780px; font-size: clamp(2.1rem, 5vw, 4.25rem); line-height: .98; letter-spacing: -.055em; }
.hero-copy { max-width: 650px; color: var(--muted); line-height: 1.6; margin: 0; }
.signal { z-index: 1; flex: 0 0 105px; height: 105px; border: 1px solid var(--line); border-radius: 50%;
  display: grid; place-items: center; color: var(--accent); font-family: ui-monospace, monospace; position: relative; }
.signal:before { content: ""; position: absolute; inset: 9px; border: 1px dashed var(--accent); border-radius: 50%; opacity: .65; animation: spin 18s linear infinite; }
.signal span { font-size: .7rem; letter-spacing: .1em; }
.hero-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 30px; position: relative; z-index: 1; }
.metric { border: 1px solid var(--line); border-radius: 15px; background: rgba(3,8,18,.22); padding: 15px 17px; }
[data-theme="light"] .metric { background: rgba(255,255,255,.55); }
.metric-label { display: block; color: var(--muted); font-size: .69rem; text-transform: uppercase; letter-spacing: .12em; }
.metric-value { display: block; color: var(--text); font: 800 clamp(1.35rem, 3vw, 2rem)/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; margin-top: 8px; }
.filter-strip { margin: 24px 0 18px; display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
.filter-label { color: var(--muted); font-size: .7rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; margin-right: 5px; }
.filters { flex-wrap: wrap; gap: 8px; }
.filter-pill { border-radius: 999px; padding: 8px 14px; font-size: .8rem; }
.filter-pill[aria-pressed="true"] { color: #07110f; background: var(--accent); border-color: var(--accent); font-weight: 800; }
.grid { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 16px; }
.card { min-width: 0; border: 1px solid var(--line); border-radius: 18px; padding: 19px;
  background: var(--panel); box-shadow: var(--shadow); backdrop-filter: blur(14px); animation: rise .55s ease both; }
.span-4 { grid-column: span 4; } .span-5 { grid-column: span 5; } .span-6 { grid-column: span 6; }
.span-7 { grid-column: span 7; } .span-8 { grid-column: span 8; } .span-12 { grid-column: span 12; }
.card-head { justify-content: space-between; gap: 10px; margin-bottom: 15px; }
.card h2 { font-size: .94rem; margin: 0; letter-spacing: -.01em; }
.card-kicker { color: var(--muted); font: .64rem ui-monospace, monospace; letter-spacing: .12em; text-transform: uppercase; }
.tag { border: 1px solid var(--line); border-radius: 999px; color: var(--muted); padding: 5px 8px; font: .64rem ui-monospace, monospace; white-space: nowrap; }
.muted { color: var(--muted); }
.racing-list, .bar-list, .award-grid { display: grid; gap: 12px; }
.race-row { display: grid; grid-template-columns: minmax(90px, 135px) 1fr 40px; gap: 11px; align-items: center; }
.race-name { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; font-size: .82rem; }
.race-track { height: 11px; background: rgba(130,155,190,.14); border-radius: 20px; overflow: hidden; }
.race-fill { height: 100%; width: 0; border-radius: inherit; background: linear-gradient(90deg, var(--accent), #8aa8ff);
  transition: width .8s cubic-bezier(.2,.8,.2,1); box-shadow: 0 0 14px rgba(97,245,210,.36); }
.race-row.winner .race-name { color: var(--gold); font-weight: 800; }
.race-count { text-align: right; font: .8rem ui-monospace, monospace; color: var(--muted); }
.winner-ribbon { font-size: .68rem; color: var(--gold); margin-top: 12px; }
.versus-list { display: grid; gap: 13px; }
.versus-row { display: grid; grid-template-columns: 76px 1fr 65px; gap: 10px; align-items: center; }
.versus-name { font-size: .78rem; text-transform: capitalize; }
.versus-track { height: 16px; border-radius: 99px; overflow: hidden; background: rgba(130,155,190,.15); }
.versus-fill { height: 100%; min-width: 2px; border-radius: inherit; background: linear-gradient(90deg, var(--accent2), #ffbd69); transition: width .7s ease; }
.versus-pct { text-align: right; font: .78rem ui-monospace, monospace; }
.donut-layout { display: flex; align-items: center; gap: clamp(16px, 4vw, 36px); flex-wrap: wrap; }
.donut { width: 170px; height: 170px; overflow: visible; flex: 0 0 auto; }
.donut circle { fill: none; stroke-width: 19; transform: rotate(-90deg); transform-origin: 60px 60px; transition: stroke-dasharray .5s ease, stroke-dashoffset .5s ease; }
.donut-center { font: 800 17px ui-monospace, monospace; fill: var(--text); text-anchor: middle; }
.donut-sub { font: 8px ui-monospace, monospace; fill: var(--muted); text-anchor: middle; letter-spacing: 1px; }
.legend { display: grid; gap: 10px; }
.legend-item { display: flex; align-items: center; gap: 8px; font-size: .78rem; }
.swatch { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--swatch); }
.legend-item strong { font-family: ui-monospace, monospace; margin-left: auto; padding-left: 12px; }
.team-list { display: grid; gap: 9px; }
.team-row { display: grid; grid-template-columns: 120px 1fr 34px; align-items: center; gap: 10px; }
.team-name { font-size: .76rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.team-track { height: 17px; border-radius: 5px; background: rgba(130,155,190,.13); overflow: hidden; }
.team-fill { height: 100%; border-radius: 5px; transition: width .65s ease; box-shadow: 0 0 12px color-mix(in srgb, var(--team-color) 45%, transparent); }
.team-count { text-align: right; font: .76rem ui-monospace, monospace; }
.scatter-wrap { width: 100%; overflow: hidden; }
.scatter-svg { display: block; width: 100%; min-height: 230px; }
.axis-label { fill: var(--muted); font: 10px ui-monospace, monospace; }
.grid-line { stroke: var(--line); stroke-dasharray: 3 6; }
.trend-line { stroke: var(--accent2); stroke-width: 2; stroke-dasharray: 7 5; opacity: .85; }
.dot { fill: var(--accent); stroke: var(--panel-strong); stroke-width: 1.5; opacity: .82; transition: r .15s ease, opacity .15s ease; }
.dot:hover, .dot:focus { r: 7; opacity: 1; outline: none; }
.chart-note { color: var(--muted); font-size: .72rem; line-height: 1.45; margin: 8px 0 0; }
.ai-compare { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 18px; }
.ai-box { padding: 13px; border: 1px solid var(--line); border-radius: 12px; background: rgba(3,8,18,.16); }
.ai-box span { display: block; color: var(--muted); font-size: .68rem; }
.ai-box strong { display: block; margin-top: 7px; color: var(--accent); font: 800 1.35rem ui-monospace, monospace; }
.gauge-grid { display: flex; gap: 12px; flex-wrap: wrap; }
.gauge { text-align: center; min-width: 84px; font-size: .72rem; }
.gauge svg { width: 72px; height: 72px; display: block; margin: 0 auto 6px; }
.gauge-bg, .gauge-fill { fill: none; stroke-width: 7; }
.gauge-bg { stroke: var(--line); }
.gauge-fill { stroke: var(--accent); stroke-linecap: round; transform: rotate(-90deg); transform-origin: 36px 36px; }
.gauge-value { fill: var(--text); font: 800 11px ui-monospace, monospace; text-anchor: middle; }
.bubble-field { display: flex; gap: 10px; align-items: center; justify-content: center; flex-wrap: wrap; min-height: 165px; }
.bubble { width: var(--size); height: var(--size); min-width: 64px; min-height: 64px; border-radius: 50%;
  border: 1px solid rgba(255,255,255,.32); color: #07110f; font-size: .68rem; font-weight: 900; text-align: center;
  display: flex; flex-direction: column; justify-content: center; align-items: center; padding: 7px; line-height: 1.1;
  background: var(--bubble); box-shadow: 0 0 25px color-mix(in srgb, var(--bubble) 36%, transparent); animation: pop .45s ease both; }
.bubble small { font: .68rem ui-monospace, monospace; margin-top: 4px; }
.podium { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; align-items: end; min-height: 160px; }
.podium-place { text-align: center; min-width: 0; }
.podium-step { height: var(--height); min-height: 42px; border-radius: 9px 9px 3px 3px; margin-bottom: 8px;
  display: grid; place-items: center; background: linear-gradient(180deg, rgba(97,245,210,.7), rgba(97,245,210,.16)); color: var(--text); font: 800 1rem ui-monospace, monospace; }
.podium-place:first-child .podium-step { background: linear-gradient(180deg, var(--gold), rgba(255,209,102,.2)); }
.podium-name { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .7rem; }
.podium-count { display: block; color: var(--muted); font: .65rem ui-monospace, monospace; margin-top: 4px; }
.award-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.award { border: 1px solid var(--line); border-radius: 13px; padding: 14px; background: rgba(3,8,18,.18); min-height: 120px; }
.award-icon { color: var(--gold); font-size: 1.15rem; }
.award-label { color: var(--muted); display: block; font-size: .65rem; letter-spacing: .1em; text-transform: uppercase; margin: 9px 0 6px; }
.award-value { display: block; font-weight: 800; line-height: 1.35; font-size: .88rem; overflow-wrap: anywhere; }
.profile-main { display: grid; grid-template-columns: 100px 1fr; gap: 15px; align-items: center; }
.profile-id { border-radius: 14px; height: 92px; display: grid; place-items: center; color: var(--accent); background: rgba(97,245,210,.08); border: 1px solid rgba(97,245,210,.3); font: 800 1.45rem ui-monospace, monospace; }
.profile-stats { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px; }
.profile-chip { border: 1px solid var(--line); border-radius: 999px; padding: 6px 9px; font-size: .68rem; color: var(--muted); }
.fact-button { border-radius: 10px; padding: 10px 13px; background: var(--accent); color: #06120f; font-weight: 900; border: 0; margin-top: 10px; }
.fact-output { min-height: 42px; margin: 12px 0 0; line-height: 1.5; font-size: .86rem; }
.honesty { border-left: 3px solid var(--gold); }
.honesty p { margin: 0; color: var(--muted); font-size: .78rem; line-height: 1.6; }
.honesty-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 14px 0; }
.honesty-stat { border: 1px solid var(--line); border-radius: 10px; padding: 10px; }
.honesty-stat b { display: block; font: 800 1.1rem ui-monospace, monospace; color: var(--gold); }
.honesty-stat span { display: block; color: var(--muted); font-size: .64rem; margin-top: 4px; }
.outlier-details { margin-top: 14px; border-top: 1px solid var(--line); padding-top: 12px; }
.outlier-details summary { color: var(--accent); cursor: pointer; font-size: .75rem; font-weight: 800; }
.outlier-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px; margin-top: 12px; }
.outlier-item { border: 1px solid var(--line); border-radius: 9px; padding: 9px; color: var(--muted); font-size: .68rem; line-height: 1.5; }
.outlier-item strong { display: block; color: var(--text); margin-bottom: 4px; }
.empty { color: var(--muted); padding: 20px 4px; font-size: .8rem; text-align: center; }
.footer { text-align: center; color: var(--muted); font: .68rem ui-monospace, monospace; padding: 25px 0 0; }
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes pop { from { opacity: 0; transform: scale(.8); } to { opacity: 1; transform: scale(1); } }
@media (max-width: 950px) {
  .span-4, .span-5, .span-6, .span-7, .span-8 { grid-column: span 6; }
  .span-12 { grid-column: span 12; } .award-grid { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 650px) {
  .shell { padding: 14px 12px 32px; } .topline { align-items: flex-start; }
  .hero-title { display: block; } .signal { display: none; } .hero-metrics { grid-template-columns: repeat(2, 1fr); }
  .span-4, .span-5, .span-6, .span-7, .span-8, .span-12 { grid-column: span 12; }
  .race-row { grid-template-columns: 95px 1fr 30px; gap: 7px; }
  .team-row { grid-template-columns: 85px 1fr 25px; gap: 7px; }
  .award-grid { grid-template-columns: repeat(2, 1fr); } .podium { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  .podium-name { font-size: .62rem; } .donut { width: 145px; height: 145px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after { scroll-behavior: auto !important; animation-duration: .01ms !important; transition-duration: .01ms !important; }
}
</style>
</head>
<body>
<main class="shell">
  <header class="topline">
    <div class="brand"><span class="brand-mark" aria-hidden="true">S/</span><span>Class telemetry // 2026</span></div>
    <div class="header-actions">
      <span class="tag">LOCAL REPORT · OFFLINE READY</span>
      <button class="theme-button" id="theme-toggle" type="button" aria-pressed="false">◐ Light mode</button>
    </div>
  </header>

  <section class="hero" aria-labelledby="dashboard-title">
    <div class="hero-title">
      <div>
        <div class="eyebrow">Mission control / student signals</div>
        <h1 id="dashboard-title">The class, <span style="color:var(--accent)">decoded.</span></h1>
        <p class="hero-copy">A live readout of habits, tastes and coding confidence. Choose a section to retune every chart, stat and award in real time.</p>
      </div>
      <div class="signal" aria-label="Dashboard status: live"><span>LIVE<br>DATA</span></div>
    </div>
    <div class="hero-metrics" aria-live="polite">
      <div class="metric"><span class="metric-label">Students in view</span><strong class="metric-value" id="metric-students">—</strong></div>
      <div class="metric"><span class="metric-label">Sections in view</span><strong class="metric-value" id="metric-sections">—</strong></div>
      <div class="metric"><span class="metric-label">Average sleep</span><strong class="metric-value" id="metric-sleep">—</strong></div>
      <div class="metric"><span class="metric-label">Average screen time</span><strong class="metric-value" id="metric-screen">—</strong></div>
    </div>
  </section>

  <nav class="filter-strip" aria-label="Filter dashboard by section">
    <span class="filter-label">Global section filter</span>
    <div class="filters" id="section-filters"></div>
  </nav>

  <section class="grid" aria-label="Survey dashboard panels">
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">01 / Code culture</div><h2>Language racing bars</h2></div><span class="tag">TOP ANSWER WINS</span></div>
      <div id="language-chart" class="racing-list"></div><div class="winner-ribbon" id="language-winner"></div>
    </article>
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">02 / Daily ritual</div><h2>Chai vs coffee vs neither</h2></div><span class="tag">SHARE OF ANSWERS</span></div>
      <div id="drink-chart" class="versus-list"></div>
    </article>
    <article class="card span-5">
      <div class="card-head"><div><div class="card-kicker">03 / Food court</div><h2>Biryani · dosa · pizza</h2></div><span class="tag">3-WAY FACE-OFF</span></div>
      <div class="donut-layout"><svg class="donut" id="food-donut" viewBox="0 0 120 120" role="img" aria-label="Food preference donut chart"></svg><div class="legend" id="food-legend"></div></div>
    </article>
    <article class="card span-7">
      <div class="card-head"><div><div class="card-kicker">04 / IPL signal</div><h2>Team support, by headcount</h2></div><span class="tag">TEAM COLOURS</span></div>
      <div id="ipl-chart" class="team-list"></div>
    </article>
    <article class="card span-7">
      <div class="card-head"><div><div class="card-kicker">05 / Screen &amp; sleep</div><h2>One more scroll?</h2></div><span class="tag" id="correlation-tag">r = —</span></div>
      <div class="scatter-wrap" id="scatter-chart"></div><p class="chart-note">Each dot is one response. Focus or hover a dot for its student ID and values; the dashed line is a descriptive linear trend, not proof of cause.</p>
    </article>
    <article class="card span-5">
      <div class="card-head"><div><div class="card-kicker">06 / Confidence check</div><h2>Python comfort</h2></div><span class="tag">SELF-RATING / 5</span></div>
      <div class="ai-compare" id="ai-comparison"></div>
      <div class="card-kicker" style="margin-bottom:10px">Section-wise gauge</div>
      <div class="gauge-grid" id="section-gauges"></div>
    </article>
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">07 / Soundtrack</div><h2>Music platform orbit</h2></div><span class="tag">BIGGER BUBBLE = MORE STUDENTS</span></div>
      <div class="bubble-field" id="music-bubbles"></div>
    </article>
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">08 / Most named</div><h2>Singer podium</h2></div><span class="tag">TOP 5</span></div>
      <div class="podium" id="singer-podium"></div>
    </article>
    <article class="card span-12">
      <div class="card-head"><div><div class="card-kicker">09 / Class records</div><h2>Awards on the board</h2></div><span class="tag">FILTER-AWARE</span></div>
      <div class="award-grid" id="awards"></div>
    </article>
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">10 / Representative profile</div><h2>The Average Student</h2></div><span class="tag">CLOSEST Z-SCORE</span></div>
      <div id="average-student"></div>
    </article>
    <article class="card span-6">
      <div class="card-head"><div><div class="card-kicker">11 / Surprise me</div><h2>Fun fact generator</h2></div><span class="tag">COMPUTED FROM THIS VIEW</span></div>
      <button class="fact-button" id="fact-button" type="button">Generate a class signal ↗</button>
      <p class="fact-output" id="fun-fact" aria-live="polite">A fresh fact is one click away.</p>
    </article>
    <article class="card span-12 honesty">
      <div class="card-head"><div><div class="card-kicker">12 / Data limits</div><h2>Honesty panel</h2></div><span class="tag">NO SILENT DELETIONS</span></div>
      <div class="honesty-grid" id="honesty-stats"></div>
      <p id="honesty-note"></p>
      <details class="outlier-details"><summary>Inspect the IQR-flagged values (none were deleted)</summary><div class="outlier-list" id="outlier-list"></div></details>
    </article>
  </section>
  <footer class="footer">CLASS SURVEY / CLIENT-SIDE DASHBOARD / NO SERVER REQUIRED</footer>
</main>

<script type="application/json" id="survey-data">__SURVEY_JSON__</script>
<script>
"use strict";
// Read the JSON payload embedded by the Python generator.
const survey = JSON.parse(document.getElementById("survey-data").textContent);
const originalData = survey.students;
let selectedSection = "all";

// Keep user-submitted labels safe when inserting them into HTML.
function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, character => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[character]));
}

// Make lowercase category keys friendly for display.
function prettyLabel(value) {
  const known = {
    "youtube music": "YouTube Music", "apple music": "Apple Music",
    "amazon music": "Amazon Music", "spotify": "Spotify", "other": "Other",
    "c++": "C++", "c#": "C#", "c": "C", "javascript": "JavaScript",
    "java": "Java", "python": "Python", "yes": "Yes", "no": "No",
    "sometimes": "Sometimes", "mi": "MI", "rcb": "RCB", "csk": "CSK",
    "kkr": "KKR", "pbks": "PBKS"
  };
  const key = String(value ?? "").toLowerCase();
  return known[key] || key.replace(/\b\w/g, letter => letter.toUpperCase());
}

// Return the rows currently visible under the global section filter.
function visibleRows() {
  return selectedSection === "all"
    ? originalData
    : originalData.filter(row => String(row.section) === selectedSection);
}

// Small numeric helpers used by each interactive panel.
function validNumbers(rows, field) {
  return rows.map(row => row[field]).filter(value => Number.isFinite(value));
}
function average(values) {
  return values.length ? values.reduce((total, value) => total + value, 0) / values.length : null;
}
function countsFor(rows, field) {
  const counts = {};
  rows.forEach(row => {
    const value = row[field];
    if (value !== null && value !== undefined && value !== "") {
      counts[value] = (counts[value] || 0) + 1;
    }
  });
  return counts;
}
function sortedCounts(counts) {
  return Object.entries(counts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}
function meanFor(rows, field) {
  return average(validNumbers(rows, field));
}
function numberText(value, digits = 1) {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}
function showEmpty(element, message) {
  element.innerHTML = `<div class="empty">${escapeHtml(message)}</div>`;
}

// Build the filter pills from sections that actually appear in the CSV.
function buildFilters() {
  const sections = [...new Set(originalData.map(row => row.section).filter(Number.isFinite))].sort((a, b) => a - b);
  const items = [["all", "All"], ...sections.map(section => [String(section), `Section ${section}`])];
  document.getElementById("section-filters").innerHTML = items.map(([value, label]) =>
    `<button class="filter-pill" type="button" data-section="${escapeHtml(value)}" aria-pressed="${value === selectedSection}">${escapeHtml(label)}</button>`
  ).join("");
  document.querySelectorAll(".filter-pill").forEach(button => {
    button.addEventListener("click", () => {
      selectedSection = button.dataset.section;
      buildFilters();
      renderDashboard();
    });
  });
}

// Animate each hero counter to its latest filtered value.
function animateCounter(element, target, suffix = "", digits = 0) {
  if (!Number.isFinite(target)) {
    element.textContent = "—";
    return;
  }
  const start = performance.now();
  const duration = 650;
  function frame(now) {
    const progress = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - progress, 3);
    element.textContent = `${(target * eased).toFixed(digits)}${suffix}`;
    if (progress < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
function renderHero(rows) {
  const sections = new Set(rows.map(row => row.section).filter(Number.isFinite));
  animateCounter(document.getElementById("metric-students"), rows.length);
  animateCounter(document.getElementById("metric-sections"), sections.size);
  animateCounter(document.getElementById("metric-sleep"), meanFor(rows, "sleep"), " h", 1);
  animateCounter(document.getElementById("metric-screen"), meanFor(rows, "screen_time"), " h", 1);
}

// Show programming-language counts as animated racing bars.
function renderLanguages(rows) {
  const element = document.getElementById("language-chart");
  const entries = sortedCounts(countsFor(rows, "language"));
  if (!entries.length) return showEmpty(element, "No language answers in this view.");
  const maximum = entries[0][1];
  element.innerHTML = entries.map(([name, count], index) => `
    <div class="race-row ${index === 0 ? "winner" : ""}">
      <span class="race-name">${index === 0 ? "♛ " : ""}${escapeHtml(prettyLabel(name))}</span>
      <span class="race-track"><span class="race-fill" style="width:${(count / maximum) * 100}%"></span></span>
      <span class="race-count">${count}</span>
    </div>`).join("");
  document.getElementById("language-winner").textContent =
    `♛ Current leader: ${prettyLabel(entries[0][0])} · ${entries[0][1]} response${entries[0][1] === 1 ? "" : "s"}`;
}

// Compare the three drink choices using shares among answered responses.
function renderDrinks(rows) {
  const element = document.getElementById("drink-chart");
  const counts = countsFor(rows, "drink");
  const choices = ["chai", "coffee", "neither"];
  const total = choices.reduce((sum, choice) => sum + (counts[choice] || 0), 0);
  if (!total) return showEmpty(element, "No drink answers in this view.");
  element.innerHTML = choices.map(choice => {
    const count = counts[choice] || 0;
    const share = count / total * 100;
    return `<div class="versus-row"><span class="versus-name">${escapeHtml(prettyLabel(choice))}</span>
      <span class="versus-track"><span class="versus-fill" style="display:block;width:${share}%"></span></span>
      <span class="versus-pct">${share.toFixed(1)}% · ${count}</span></div>`;
  }).join("");
}

// Draw a food-preference donut using native SVG circles.
function renderFood(rows) {
  const counts = countsFor(rows, "food");
  const choices = ["biryani", "dosa", "pizza"];
  const total = choices.reduce((sum, choice) => sum + (counts[choice] || 0), 0);
  const colors = ["#61f5d2", "#ff6b9a", "#ffd166"];
  const svg = document.getElementById("food-donut");
  const legend = document.getElementById("food-legend");
  if (!total) {
    svg.innerHTML = `<circle cx="60" cy="60" r="44" stroke="var(--line)" stroke-width="19" fill="none"></circle>`;
    legend.innerHTML = `<div class="empty">No food answers in this view.</div>`;
    return;
  }
  const circumference = 2 * Math.PI * 44;
  let offset = 0;
  const winner = choices.reduce((best, choice) => (counts[choice] || 0) > (counts[best] || 0) ? choice : best, choices[0]);
  const arcs = choices.map((choice, index) => {
    const portion = (counts[choice] || 0) / total * circumference;
    const circle = `<circle cx="60" cy="60" r="44" stroke="${colors[index]}" stroke-dasharray="${portion} ${circumference - portion}" stroke-dashoffset="${-offset}" ${choice === winner ? 'style="filter:drop-shadow(0 0 4px ' + colors[index] + ')"' : ""}></circle>`;
    offset += portion;
    return circle;
  }).join("");
  svg.innerHTML = `${arcs}<text x="60" y="58" class="donut-center">${total}</text><text x="60" y="72" class="donut-sub">ANSWERS</text>`;
  legend.innerHTML = choices.map((choice, index) => {
    const count = counts[choice] || 0;
    return `<div class="legend-item"><i class="swatch" style="--swatch:${colors[index]}"></i>
      <span>${escapeHtml(prettyLabel(choice))}${choice === winner ? " ♛" : ""}</span>
      <strong>${(count / total * 100).toFixed(1)}%</strong></div>`;
  }).join("");
}

// Colour team bars with their recognizable league colours.
function teamColor(team) {
  const key = String(team).toLowerCase();
  if (key.includes("rcb")) return "#ec1c24";
  if (key.includes("csk")) return "#fdb913";
  if (key.includes("mumbai") || key === "mi") return "#1769aa";
  if (key.includes("kolkata") || key === "kkr") return "#7041a6";
  if (key.includes("delhi") || key === "dc") return "#1686c7";
  if (key.includes("punjab") || key === "pbks") return "#dd1f2d";
  if (key.includes("hyderabad") || key === "srh") return "#f26522";
  if (key.includes("rajasthan") || key === "rr") return "#ea1a85";
  if (key.includes("lucknow") || key === "lsg") return "#00a8a8";
  if (key.includes("gujarat") || key === "gt") return "#284b80";
  return "#6883a5";
}
function renderTeams(rows) {
  const element = document.getElementById("ipl-chart");
  const entries = sortedCounts(countsFor(rows, "ipl_team"));
  if (!entries.length) return showEmpty(element, "No IPL team answers in this view.");
  const maximum = entries[0][1];
  element.innerHTML = entries.map(([team, count]) => `
    <div class="team-row"><span class="team-name">${escapeHtml(prettyLabel(team))}</span>
      <span class="team-track"><span class="team-fill" style="display:block;width:${count / maximum * 100}%;--team-color:${teamColor(team)};background:${teamColor(team)}"></span></span>
      <span class="team-count">${count}</span></div>`).join("");
}

// Draw an accessible interactive scatter plot and a least-squares trend line.
function renderScatter(rows) {
  const element = document.getElementById("scatter-chart");
  const points = rows.filter(row => Number.isFinite(row.screen_time) && Number.isFinite(row.sleep));
  const correlation = pearson(points, "screen_time", "sleep");
  document.getElementById("correlation-tag").textContent = `r = ${numberText(correlation, 3)}`;
  if (points.length < 2) return showEmpty(element, "Need at least two paired answers for this plot.");

  const width = 620, height = 265, left = 54, right = 18, top = 14, bottom = 38;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const maxX = Math.max(1, ...points.map(point => point.screen_time)) * 1.08;
  const maxY = Math.max(8, ...points.map(point => point.sleep)) * 1.08;
  const x = value => left + value / maxX * plotWidth;
  const y = value => top + plotHeight - value / maxY * plotHeight;
  const grid = [0, .25, .5, .75, 1].map(fraction => {
    const yy = top + plotHeight * fraction;
    const xx = left + plotWidth * fraction;
    return `<line x1="${left}" y1="${yy}" x2="${left + plotWidth}" y2="${yy}" class="grid-line"></line>
      <line x1="${xx}" y1="${top}" x2="${xx}" y2="${top + plotHeight}" class="grid-line"></line>`;
  }).join("");
  const xMean = average(points.map(point => point.screen_time));
  const yMean = average(points.map(point => point.sleep));
  const denominator = points.reduce((sum, point) => sum + Math.pow(point.screen_time - xMean, 2), 0);
  const slope = denominator ? points.reduce((sum, point) => sum + (point.screen_time - xMean) * (point.sleep - yMean), 0) / denominator : 0;
  const intercept = yMean - slope * xMean;
  const trend = `<line x1="${x(0)}" y1="${y(intercept)}" x2="${x(maxX)}" y2="${y(intercept + slope * maxX)}" class="trend-line"></line>`;
  const dots = points.map(point => {
    const outlierNote = point.outlier_metrics.length ? ` · IQR flags: ${point.outlier_metrics.join(", ")}` : "";
    const title = `Student ${point.student_id} · ${point.screen_time} screen hours · ${point.sleep} sleep hours${outlierNote}`;
    return `<circle class="dot" tabindex="0" role="img" aria-label="${escapeHtml(title)}" cx="${x(point.screen_time)}" cy="${y(point.sleep)}" r="4"><title>${escapeHtml(title)}</title></circle>`;
  }).join("");
  element.innerHTML = `<svg class="scatter-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Scatter plot of screen time and sleep">
    ${grid}${trend}${dots}
    <text class="axis-label" x="${left + plotWidth / 2}" y="${height - 5}" text-anchor="middle">DAILY SCREEN TIME (HOURS)</text>
    <text class="axis-label" x="14" y="${top + plotHeight / 2}" transform="rotate(-90 14 ${top + plotHeight / 2})" text-anchor="middle">SLEEP (HOURS)</text>
    <text class="axis-label" x="${left}" y="${height - 22}">0</text><text class="axis-label" x="${left + plotWidth}" y="${height - 22}" text-anchor="end">${maxX.toFixed(0)}</text>
    <text class="axis-label" x="${left - 8}" y="${top + 4}" text-anchor="end">${maxY.toFixed(0)}</text>
  </svg>`;
}
function pearson(rows, xField, yField) {
  if (rows.length < 2) return null;
  const xMean = average(rows.map(row => row[xField]));
  const yMean = average(rows.map(row => row[yField]));
  const numerator = rows.reduce((sum, row) => sum + (row[xField] - xMean) * (row[yField] - yMean), 0);
  const xSpread = Math.sqrt(rows.reduce((sum, row) => sum + Math.pow(row[xField] - xMean, 2), 0));
  const ySpread = Math.sqrt(rows.reduce((sum, row) => sum + Math.pow(row[yField] - yMean, 2), 0));
  return xSpread && ySpread ? numerator / (xSpread * ySpread) : null;
}

// Compare AI-tool users and draw one circular gauge per visible section.
function renderComfort(rows) {
  const yesRows = rows.filter(row => ["yes", "sometimes"].includes(row.ai_tools));
  const noRows = rows.filter(row => row.ai_tools === "no");
  document.getElementById("ai-comparison").innerHTML = [
    ["AI-tool users", meanFor(yesRows, "python_comfort")],
    ["Non-users", meanFor(noRows, "python_comfort")]
  ].map(([label, value]) => `<div class="ai-box"><span>${label}</span><strong>${numberText(value, 2)}<small style="font-size:.65rem;color:var(--muted)"> / 5</small></strong></div>`).join("");

  const element = document.getElementById("section-gauges");
  const sections = [...new Set(rows.map(row => row.section).filter(Number.isFinite))].sort((a, b) => a - b);
  if (!sections.length) return showEmpty(element, "No section ratings in this view.");
  const circumference = 2 * Math.PI * 27;
  element.innerHTML = sections.map(section => {
    const value = meanFor(rows.filter(row => row.section === section), "python_comfort");
    const portion = value === null ? 0 : value / 5 * circumference;
    return `<div class="gauge"><svg viewBox="0 0 72 72" role="img" aria-label="Section ${section}: ${numberText(value, 2)} out of 5">
      <circle class="gauge-bg" cx="36" cy="36" r="27"></circle>
      <circle class="gauge-fill" cx="36" cy="36" r="27" stroke-dasharray="${portion} ${circumference - portion}"></circle>
      <text class="gauge-value" x="36" y="40">${numberText(value, 1)}</text></svg>Section ${section}</div>`;
  }).join("");
}

// Show platform popularity as sized bubbles and singer counts as podium steps.
function renderMusic(rows) {
  const counts = {};
  rows.forEach(row => row.platforms.forEach(platform => counts[platform] = (counts[platform] || 0) + 1));
  const entries = sortedCounts(counts);
  const bubbleBox = document.getElementById("music-bubbles");
  if (!entries.length) showEmpty(bubbleBox, "No music platform answers in this view.");
  else {
    const maximum = entries[0][1];
    const palette = ["#61f5d2", "#ff6b9a", "#ffd166", "#91a8ff", "#ff9f68"];
    bubbleBox.innerHTML = entries.map(([name, count], index) => {
      const size = 68 + (count / maximum) * 38;
      return `<div class="bubble" style="--size:${size}px;--bubble:${palette[index % palette.length]}" title="${escapeHtml(prettyLabel(name))}: ${count} selections">
        <span>${escapeHtml(prettyLabel(name))}</span><small>${count}</small></div>`;
    }).join("");
  }

  const singers = sortedCounts(countsFor(rows, "singer")).slice(0, 5);
  const podium = document.getElementById("singer-podium");
  if (!singers.length) return showEmpty(podium, "No singer answers in this view.");
  const heights = [92, 72, 62, 52, 44];
  podium.innerHTML = singers.map(([name, count], index) => `
    <div class="podium-place"><div class="podium-step" style="--height:${heights[index]}px">${index + 1}</div>
      <span class="podium-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
      <span class="podium-count">${count} mention${count === 1 ? "" : "s"}</span></div>`).join("");
}

// Compute awards from the filtered rows; Wrapped outliers are not eligible.
function renderAwards(rows) {
  const sleepBySection = [...new Set(rows.map(row => row.section).filter(Number.isFinite))]
    .map(section => ({section, value: meanFor(rows.filter(row => row.section === section), "sleep")}))
    .filter(item => item.value !== null)
    .sort((a, b) => b.value - a.value);
  const screenBySection = [...new Set(rows.map(row => row.section).filter(Number.isFinite))]
    .map(section => ({section, value: meanFor(rows.filter(row => row.section === section), "screen_time")}))
    .filter(item => item.value !== null)
    .sort((a, b) => b.value - a.value);
  const longest = [...rows].filter(row => Number.isFinite(row.commute)).sort((a, b) => b.commute - a.commute)[0];
  const listeners = rows.filter(row => Number.isFinite(row.wrapped_minutes) && !row.outlier_metrics.includes("wrapped_minutes"));
  listeners.sort((a, b) => b.wrapped_minutes - a.wrapped_minutes);
  const awards = [
    ["✦", "Sleepiest section", sleepBySection.length ? `Section ${sleepBySection[0].section} · ${sleepBySection[0].value.toFixed(1)} h avg` : "Not enough data"],
    ["◉", "Most screen time", screenBySection.length ? `Section ${screenBySection[0].section} · ${screenBySection[0].value.toFixed(1)} h/day avg` : "Not enough data"],
    ["⌁", "Longest commute", longest ? `Student ${longest.student_id} · ${longest.commute} min` : "Not enough data"],
    ["♫", "Biggest music listener", listeners.length ? `Student ${listeners[0].student_id} · ${listeners[0].wrapped_minutes.toLocaleString()} min` : "No non-outlier Wrapped answers"]
  ];
  document.getElementById("awards").innerHTML = awards.map(([icon, label, value]) => `
    <div class="award"><span class="award-icon" aria-hidden="true">${icon}</span><span class="award-label">${label}</span><strong class="award-value">${escapeHtml(value)}</strong></div>`).join("");
}

// Find a representative by the smallest average squared z-score distance.
function averageStudent(rows) {
  const fields = ["sleep", "python_comfort", "git_comfort", "screen_time", "commute", "wrapped_minutes"];
  const usable = rows.map(row => {
    const answers = fields.map(field => field === "wrapped_minutes" && row.outlier_metrics.includes(field) ? null : row[field]);
    return {row, answers};
  });
  const means = fields.map((_, index) => average(usable.map(item => item.answers[index]).filter(Number.isFinite)));
  const deviations = fields.map((_, index) => {
    const values = usable.map(item => item.answers[index]).filter(Number.isFinite);
    const mean = means[index];
    return values.length ? Math.sqrt(average(values.map(value => Math.pow(value - mean, 2)))) : null;
  });
  const scores = usable.map(item => {
    const squares = item.answers.map((value, index) =>
      Number.isFinite(value) && deviations[index] ? Math.pow((value - means[index]) / deviations[index], 2) : null
    ).filter(Number.isFinite);
    return {row: item.row, score: squares.length ? Math.sqrt(average(squares)) : Infinity};
  }).sort((a, b) => a.score - b.score);
  return scores.length && Number.isFinite(scores[0].score) ? scores[0] : null;
}
function modeOf(rows, field) {
  const entries = sortedCounts(countsFor(rows, field));
  return entries.length ? entries[0][0] : null;
}
function renderAverageStudent(rows) {
  const element = document.getElementById("average-student");
  const result = averageStudent(rows);
  if (!result) return showEmpty(element, "Not enough numeric answers to build a profile.");
  const row = result.row;
  const chips = [
    `Sleep avg ${numberText(meanFor(rows, "sleep"), 1)} h`,
    `Screen avg ${numberText(meanFor(rows, "screen_time"), 1)} h`,
    `Python avg ${numberText(meanFor(rows, "python_comfort"), 2)} / 5`,
    `Food mode ${prettyLabel(modeOf(rows, "food") || "—")}`,
    `Drink mode ${prettyLabel(modeOf(rows, "drink") || "—")}`
  ];
  element.innerHTML = `<div class="profile-main"><div class="profile-id">#${row.student_id}</div><div>
    <strong>Student ${row.student_id} sits closest to the numeric class averages.</strong>
    <div class="muted" style="font-size:.72rem;margin-top:6px">RMS z-score distance: ${result.score.toFixed(2)} · Section ${row.section ?? "unknown"}</div>
    </div></div><div class="profile-stats">${chips.map(chip => `<span class="profile-chip">${escapeHtml(chip)}</span>`).join("")}</div>`;
}

// Generate random facts from the currently visible rows.
function renderFunFact(rows) {
  const facts = [];
  const foods = sortedCounts(countsFor(rows, "food"));
  const languages = sortedCounts(countsFor(rows, "language"));
  const correlation = pearson(rows.filter(row => Number.isFinite(row.screen_time) && Number.isFinite(row.sleep)), "screen_time", "sleep");
  const bestPython = [...new Set(rows.map(row => row.section).filter(Number.isFinite))]
    .map(section => ({section, value: meanFor(rows.filter(row => row.section === section), "python_comfort")}))
    .filter(item => item.value !== null).sort((a, b) => b.value - a.value)[0];
  if (foods.length) facts.push(`${prettyLabel(foods[0][0])} leads the food poll with ${foods[0][1]} vote${foods[0][1] === 1 ? "" : "s"}.`);
  if (languages.length) facts.push(`${prettyLabel(languages[0][0])} is the most common programming-language answer (${languages[0][1]}).`);
  if (correlation !== null) facts.push(`Screen time and sleep have an r-value of ${correlation.toFixed(2)} in this view.`);
  if (bestPython) facts.push(`Section ${bestPython.section} has the highest average Python comfort at ${bestPython.value.toFixed(2)} out of 5.`);
  const drinkSleep = ["chai", "coffee", "neither"].map(drink => ({
    drink, value: meanFor(rows.filter(row => row.drink === drink), "sleep")
  })).filter(item => item.value !== null).sort((a, b) => b.value - a.value)[0];
  if (drinkSleep) facts.push(`${prettyLabel(drinkSleep.drink)} respondents report the most sleep on average (${drinkSleep.value.toFixed(1)} hours).`);
  return facts;
}
document.getElementById("fact-button").addEventListener("click", () => {
  const facts = renderFunFact(visibleRows());
  document.getElementById("fun-fact").textContent = facts.length ? facts[Math.floor(Math.random() * facts.length)] : "No facts available for this view yet.";
});

// Keep the data-quality limits visible and explain that outliers remain flagged.
function renderHonesty() {
  const quality = survey.summary.data_quality;
  const stats = [
    [quality.original_rows, "responses loaded"],
    [quality.rows_cleaned, "rows normalized or numerically cleaned"],
    [quality.rows_with_outliers, "rows with IQR flags"]
  ];
  document.getElementById("honesty-stats").innerHTML = stats.map(([value, label]) =>
    `<div class="honesty-stat"><b>${value}</b><span>${label}</span></div>`
  ).join("");
  const invalidList = Object.entries(quality.coercion_failures)
    .filter(([, count]) => count)
    .map(([column, count]) => `${count} non-numeric ${column} value${count === 1 ? "" : "s"}`);
  const invalidCells = Object.values(quality.impossible_values).reduce((sum, entries) => sum + entries.length, 0);
  const flaggedFields = Object.entries(quality.outliers_by_column)
    .filter(([, info]) => info.count)
    .map(([column, info]) => `${info.count} ${column} outlier${info.count === 1 ? "" : "s"}`);
  document.getElementById("honesty-note").textContent =
    `No respondent rows were deleted. ${quality.invalid_numeric_cells} numeric cell${quality.invalid_numeric_cells === 1 ? "" : "s"} were coerced or marked invalid` +
    `${invalidCells ? ` (${invalidCells} impossible values)` : ""}. ` +
    `${flaggedFields.length ? `IQR flags: ${flaggedFields.join(", ")}.` : "No IQR outliers were detected."} ` +
    `Outliers remain visible in the scatter plot; only Wrapped outliers are excluded from the Biggest Music Listener award. ` +
    `${invalidList.length ? `Coercion notes: ${invalidList.join(", ")}.` : ""}`;
  const outlierItems = Object.entries(quality.outliers_by_column)
    .filter(([, info]) => info.count)
    .map(([column, info]) => {
      const entries = info.rows.map(item => `#${item.student_id}: ${item.value}`).join(" · ");
      return `<div class="outlier-item"><strong>${escapeHtml(column)}</strong>${escapeHtml(entries)}</div>`;
    });
  document.getElementById("outlier-list").innerHTML =
    outlierItems.length ? outlierItems.join("") : `<div class="empty">No IQR outliers were detected.</div>`;
}

// Update every interactive panel when a section is selected.
function renderDashboard() {
  const rows = visibleRows();
  renderHero(rows);
  renderLanguages(rows);
  renderDrinks(rows);
  renderFood(rows);
  renderTeams(rows);
  renderScatter(rows);
  renderComfort(rows);
  renderMusic(rows);
  renderAwards(rows);
  renderAverageStudent(rows);
}

// Switch between dark and light palettes without changing the report data.
document.getElementById("theme-toggle").addEventListener("click", event => {
  const light = document.documentElement.dataset.theme !== "light";
  document.documentElement.dataset.theme = light ? "light" : "dark";
  event.currentTarget.textContent = light ? "◐ Dark mode" : "◐ Light mode";
  event.currentTarget.setAttribute("aria-pressed", String(light));
});

// Initialize the dashboard once the embedded data is available.
buildFilters();
renderHonesty();
renderDashboard();
</script>
</body>
</html>
"""


# Replace the placeholder with JSON and write one self-contained HTML file.
def write_dashboard(results, output_path):
    payload = json.dumps(results, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    page = HTML_TEMPLATE.replace("__SURVEY_JSON__", payload)
    output_path.write_text(page, encoding="utf-8")


# Load, inspect, normalize, analyze, report, and write the dashboard.
def main():
    csv_path = locate_csv()
    raw = pd.read_csv(csv_path)
    inspect_csv(raw, csv_path)

    (
        data,
        report,
        changed_rows,
        coercion_failures,
        coercion_failure_rows,
        invalid_values,
    ) = normalize_columns(raw)
    print_normalization_report(report)

    outliers = flag_outliers(data)
    results = build_results(
        data,
        raw,
        outliers,
        report,
        changed_rows,
        coercion_failures,
        coercion_failure_rows,
        invalid_values,
    )
    print_console_reports(results)

    output_path = Path(__file__).resolve().parent / "survey_dashboard.html"
    write_dashboard(results, output_path)
    print(f"\nDashboard written to: {output_path}")


if __name__ == "__main__":
    main()
