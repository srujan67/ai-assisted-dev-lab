"""Beginner-friendly analysis of the class survey CSV."""

from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Questions answered in the report:
# 1. What was the average number of hours students slept?
# 2. What are the shortest and longest reported commutes?
# 3. Which food choice was selected most often?
# 4. Which programming languages did students name?
# 5. How many students selected each music platform?
# 6. What is the average Python comfort rating in each section?
# 7. Which section has the highest Python comfort, and is the gap meaningful?
# 8. Do AI-tool users rate their Python comfort higher than non-users?
# 9. Do coffee, chai, and neither respondents differ in average sleep?
# 10. Is daily screen time correlated with sleep?
# 11. What percentage prefers each food, and does it vary by section?
# 12. Which singer was named most often after near-duplicate cleanup?
# 13. Which movie was named most often after near-duplicate cleanup?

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

NUMERIC_COLUMNS = [
    SLEEP,
    PYTHON_COMFORT,
    GIT_COMFORT,
    SCREEN_TIME,
    COMMUTE,
    WRAPPED,
]
TEXT_COLUMNS = [
    DRINK,
    FOOD,
    LANGUAGE,
    AI_TOOLS,
    MOVIE,
    IPL_TEAM,
    MUSIC_PLATFORMS,
    SINGER,
]

report_lines = []


def emit(text=""):
    """Print a report line and save it for the text report."""
    print(text)
    report_lines.append(str(text))


def locate_csv():
    """Find either spelling of the supplied survey filename."""
    folder = Path(__file__).resolve().parent
    names = ["Class_survey.csv", "Class survey.csv"]
    for base in [folder, Path.cwd()]:
        for name in names:
            path = base / name
            if path.exists():
                return path
    raise FileNotFoundError(
        "Could not find Class_survey.csv or Class survey.csv next to this "
        "script or in the current folder."
    )


def standardize_text(value):
    """Trim text and apply consistent title case, preserving missing values."""
    if pd.isna(value):
        return value
    return str(value).strip().title()


def merge_near_duplicates(data, column):
    """Use difflib to map likely spelling variants to a common answer."""
    values = data[column].dropna().astype(str)
    counts = values.value_counts()
    canonical_values = []
    replacements = {}

    for value in counts.index:
        normalized = value.casefold()
        candidates = [
            item.casefold()
            for item in canonical_values
        ]
        matches = get_close_matches(normalized, candidates, n=1, cutoff=0.60)
        if not matches:
            canonical_values.append(value)
            continue

        candidate = next(
            item for item in canonical_values if item.casefold() == matches[0]
        )
        candidate_normalized = candidate.casefold()
        close_spelling = SequenceMatcher(
            None, normalized, candidate_normalized
        ).ratio() >= 0.84
        one_is_short_name = (
            normalized.startswith(candidate_normalized + " ")
            or candidate_normalized.startswith(normalized + " ")
        )
        if column == SINGER:
            value_parts = normalized.split()
            candidate_parts = candidate_normalized.split()
            same_singer_name = (
                bool(value_parts)
                and bool(candidate_parts)
                and value_parts[0] == candidate_parts[0]
                and len(value_parts[0]) >= 3
            )
            close_spelling = close_spelling and same_singer_name
            one_is_short_name = one_is_short_name and same_singer_name
        looks_like_numbered_title = any(
            token.isdigit() for token in (normalized + " " + candidate_normalized).split()
        )

        if (close_spelling or one_is_short_name) and not looks_like_numbered_title:
            replacements[value] = candidate
        else:
            canonical_values.append(value)

    if replacements:
        data[column] = data[column].replace(replacements)
    return replacements


def clean_data(raw):
    """Normalize responses, convert numbers, and invalidate impossible values."""
    data = raw.copy()
    data.insert(0, "Student ID", range(1, len(data) + 1))

    text_changes = 0
    timestamp_before = data["Timestamp"].copy()
    data["Timestamp"] = data["Timestamp"].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    text_changes += int(
        (timestamp_before.fillna("") != data["Timestamp"].fillna("")).sum()
    )
    for column in TEXT_COLUMNS:
        before = data[column].copy()
        if column == MUSIC_PLATFORMS:
            data[column] = data[column].map(
                lambda value: (
                    ";".join(
                        part.strip().title()
                        for part in str(value).split(";")
                        if part.strip()
                    )
                    if pd.notna(value)
                    else value
                )
            )
        else:
            data[column] = data[column].map(standardize_text)
        text_changes += int((before.fillna("") != data[column].fillna("")).sum())

    numeric_source = {}
    for column in [SECTION] + NUMERIC_COLUMNS:
        numeric_source[column] = data[column].copy()

    wrapped_text = (
        data[WRAPPED]
        .astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(" minutes", "", case=False, regex=False)
        .str.replace(" minute", "", case=False, regex=False)
        .str.replace(" mins", "", case=False, regex=False)
        .str.replace(" min", "", case=False, regex=False)
        .str.replace("+", "", regex=False)
    )
    data[WRAPPED] = wrapped_text

    conversion_failures = {}
    for column in [SECTION] + NUMERIC_COLUMNS:
        original = numeric_source[column]
        data[column] = pd.to_numeric(data[column], errors="coerce")
        failed = original.notna() & data[column].isna()
        conversion_failures[column] = int(failed.sum())

    data["Section Label"] = data[SECTION].map(
        lambda value: f"Section {int(value)}" if pd.notna(value) else "Unknown section"
    )

    valid_ranges = {
        SLEEP: (0, 24),
        PYTHON_COMFORT: (1, 5),
        GIT_COMFORT: (1, 5),
        SCREEN_TIME: (0, 24),
        COMMUTE: (0, None),
        WRAPPED: (0, None),
        SECTION: (1, None),
    }
    invalid_values = {}
    for column, (minimum, maximum) in valid_ranges.items():
        invalid = data[column].notna()
        if minimum is not None:
            invalid &= data[column] < minimum
        if maximum is not None:
            invalid |= data[column].notna() & (data[column] > maximum)
        invalid_values[column] = data.loc[invalid, ["Student ID", column]].copy()
        data.loc[invalid, column] = pd.NA

    data["Section Label"] = data[SECTION].map(
        lambda value: f"Section {int(value)}" if pd.notna(value) else "Unknown section"
    )

    text_merges = {}
    for column in [MOVIE, SINGER]:
        text_merges[column] = merge_near_duplicates(data, column)

    outliers = {}
    for column in NUMERIC_COLUMNS:
        values = data[column].dropna()
        if values.empty:
            outliers[column] = data.iloc[0:0][["Student ID", column]].copy()
            continue
        lower_quartile = values.quantile(0.25)
        upper_quartile = values.quantile(0.75)
        spread = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * spread
        upper_bound = upper_quartile + 1.5 * spread
        outliers[column] = data.loc[
            data[column].notna()
            & ((data[column] < lower_bound) | (data[column] > upper_bound)),
            ["Student ID", column],
        ].copy()
        outliers[column].attrs["bounds"] = (lower_bound, upper_bound)

    analysis_data = data.copy()
    if not outliers[WRAPPED].empty:
        analysis_data.loc[outliers[WRAPPED].index, WRAPPED] = pd.NA

    details = {
        "text_changes": text_changes,
        "conversion_failures": conversion_failures,
        "invalid_values": invalid_values,
        "text_merges": text_merges,
        "outliers": outliers,
        "analysis_data": analysis_data,
    }
    return data, details


def print_inspection(raw, csv_path):
    """Show the actual input columns, inferred types, row count, and missing cells."""
    emit("CLASS SURVEY: DATA INSPECTION")
    emit(f"Input file: {csv_path.name}")
    emit(f"Rows: {len(raw)}")
    emit(f"Columns: {len(raw.columns)}")
    emit("Column names:")
    for column in raw.columns:
        emit(f"  - {column}")
    emit("Data types:")
    for column, dtype in raw.dtypes.items():
        emit(f"  - {column}: {dtype}")
    emit("Missing values per column:")
    for column, missing in raw.isna().sum().items():
        emit(f"  - {column}: {missing}")
    emit()


def print_quality_report(raw, data, details):
    """Summarize cleaning decisions before presenting analysis answers."""
    emit("DATA QUALITY REPORT")
    emit(f"- Survey responses loaded: {len(raw)}")
    emit(f"- Text cells trimmed/case-standardized: {details['text_changes']}")
    emit("- Numeric fields converted with pandas.to_numeric(errors='coerce').")
    conversion_total = sum(details["conversion_failures"].values())
    emit(f"- Non-numeric entries converted to missing values: {conversion_total}")
    for column, count in details["conversion_failures"].items():
        if count:
            emit(f"    {column}: {count}")

    invalid_total = sum(len(rows) for rows in details["invalid_values"].values())
    emit(f"- Impossible numeric values marked invalid: {invalid_total}")
    for column, rows in details["invalid_values"].items():
        if not rows.empty:
            entries = ", ".join(
                f"student {int(row['Student ID'])}={row[column]}"
                for _, row in rows.iterrows()
            )
            emit(f"    {column}: {entries}")

    merge_total = 0
    for column, replacements in details["text_merges"].items():
        for old, new in replacements.items():
            merge_total += 1
            emit(f"- Merged {column}: {old!r} -> {new!r}")
    if merge_total == 0:
        emit("- Near-duplicate movie/singer answers: no safe matches found.")

    emit("- IQR outliers (listed separately; only Wrapped outliers are excluded")
    emit("  from Wrapped summaries, the average-student score, and the heatmap):")
    for column, rows in details["outliers"].items():
        bounds = rows.attrs.get("bounds")
        if bounds is None:
            emit(f"    {column}: no numeric values available")
        elif rows.empty:
            emit(
                f"    {column}: none "
                f"(IQR bounds {bounds[0]:.2f} to {bounds[1]:.2f})"
            )
        else:
            entries = ", ".join(
                f"student {int(row['Student ID'])}={row[column]}"
                for _, row in rows.iterrows()
            )
            emit(
                f"    {column}: {entries} "
                f"(IQR bounds {bounds[0]:.2f} to {bounds[1]:.2f})"
            )

    emit(
        "- Invalid values are set to missing for that field, not used in that "
        "field's summaries; the rest of the student's answers are retained."
    )
    emit(
        f"- Responses with at least one remaining missing answer: "
        f"{int(data.drop(columns=['Student ID', 'Section Label']).isna().any(axis=1).sum())}"
    )
    emit()


def display_top_values(series, limit=10):
    """Format a pandas frequency table for the report."""
    counts = series.dropna().value_counts().head(limit)
    if counts.empty:
        return "No responses available."
    return "\n" + counts.rename_axis("Choice").to_string()


# Question 1: Find the class average for sleep.
def question_1(data):
    values = data[SLEEP].dropna()
    answer = (
        f"{values.mean():.2f} hours from {len(values)} valid answers."
        if not values.empty
        else "No valid sleep answers."
    )
    return (
        "What was the average number of hours students slept?",
        answer,
        "The average gives a quick picture of the class's rest on the previous night.",
    )


# Question 2: Compare the shortest and longest commutes.
def question_2(data):
    values = data.dropna(subset=[COMMUTE])
    if values.empty:
        answer = "No valid commute answers."
    else:
        shortest = values[COMMUTE].min()
        longest = values[COMMUTE].max()
        shortest_ids = values.loc[values[COMMUTE] == shortest, "Student ID"].tolist()
        longest_ids = values.loc[values[COMMUTE] == longest, "Student ID"].tolist()
        answer = (
            f"Shortest: {shortest:g} minutes (student(s) {shortest_ids}); "
            f"longest: {longest:g} minutes (student(s) {longest_ids})."
        )
    return (
        "What are the shortest and longest reported commutes?",
        answer,
        "Commute extremes show how different students' travel times can be.",
    )


# Question 3: Find the most common food choice.
def question_3(data):
    modes = data[FOOD].mode()
    answer = (
        f"{modes.iloc[0]}."
        if not modes.empty
        else "No food preference answers."
    )
    return (
        "Which food choice was selected most often?",
        answer,
        "The mode identifies the single most popular choice.",
    )


# Question 4: List the distinct programming-language answers.
def question_4(data):
    values = sorted(data[LANGUAGE].dropna().unique().tolist())
    answer = ", ".join(values) if values else "No answers."
    return (
        "Which programming languages did students name?",
        answer,
        "The unique list shows the range of programming interests in the class.",
    )


# Question 5: Count each selected music platform, splitting multi-select answers.
def question_5(data):
    platforms = data[MUSIC_PLATFORMS].dropna().str.split(";").explode().str.strip()
    platforms = platforms[platforms.ne("")]
    answer = display_top_values(platforms)
    return (
        "How many students selected each music platform?",
        answer,
        "Splitting at semicolons counts every platform in multi-select responses.",
    )


# Question 6: Compare average Python comfort by section.
def question_6(data):
    averages = data.groupby("Section Label")[PYTHON_COMFORT].mean().dropna()
    answer = (
        "\n" + averages.round(2).to_string()
        if not averages.empty
        else "No valid Python-comfort answers."
    )
    return (
        "What is the average Python comfort rating in each section?",
        answer,
        "Group averages help compare learning confidence across sections.",
    )


# Question 7: Name the highest-scoring section and assess the practical gap.
def question_7(data):
    averages = data.groupby("Section Label")[PYTHON_COMFORT].mean().dropna()
    if averages.empty:
        answer = "Not enough valid Python-comfort answers."
    else:
        high_section = averages.idxmax()
        low_section = averages.idxmin()
        gap = averages.max() - averages.min()
        description = "meaningful by the chosen practical rule" if gap >= 0.5 else "small by the chosen practical rule"
        answer = (
            f"{high_section} is highest ({averages.max():.2f}/5); "
            f"the gap to {low_section} ({averages.min():.2f}/5) is "
            f"{gap:.2f} points, {description}. "
            "Rule: a difference of at least 0.5 points is practically notable; "
            "this is not a statistical significance test."
        )
    return (
        "Which section has the highest Python comfort, and is the gap meaningful?",
        answer,
        "A stated practical threshold makes the comparison interpretable without claiming a formal test.",
    )


# Question 8: Compare Python comfort between AI-tool users and non-users.
def question_8(data):
    users = data[AI_TOOLS].isin(["Yes", "Sometimes"])
    user_average = data.loc[users, PYTHON_COMFORT].mean()
    non_user_average = data.loc[data[AI_TOOLS] == "No", PYTHON_COMFORT].mean()
    if pd.isna(user_average) or pd.isna(non_user_average):
        answer = "Not enough answers in both comparison groups."
    else:
        difference = user_average - non_user_average
        direction = "higher" if difference > 0 else "lower" if difference < 0 else "the same"
        answer = (
            f"AI-tool users (Yes/Sometimes): {user_average:.2f}/5; "
            f"non-users (No): {non_user_average:.2f}/5. "
            f"Users rate themselves {direction} by {abs(difference):.2f} points."
        )
    return (
        "Do AI-tool users rate their Python comfort higher than non-users?",
        answer,
        "This describes an association in the responses, not whether AI tools caused the difference.",
    )


# Question 9: Compare sleep for coffee, chai, and neither respondents.
def question_9(data):
    averages = data.groupby(DRINK)[SLEEP].mean().dropna()
    answer = (
        "\n" + averages.round(2).to_string() + " hours"
        if not averages.empty
        else "No valid sleep and drink answers."
    )
    return (
        "Do coffee, chai, and neither respondents differ in average sleep?",
        answer,
        "This checks whether the drink groups report different sleep amounts.",
    )


# Question 10: Measure screen-time and sleep correlation.
def question_10(data):
    paired = data[[SCREEN_TIME, SLEEP]].dropna()
    if len(paired) < 2:
        answer = "Not enough paired screen-time and sleep answers."
    else:
        correlation = paired[SCREEN_TIME].corr(paired[SLEEP])
        strength = (
            "negligible"
            if abs(correlation) < 0.1
            else "weak"
            if abs(correlation) < 0.3
            else "moderate"
            if abs(correlation) < 0.5
            else "strong"
        )
        direction = "positive" if correlation > 0 else "negative" if correlation < 0 else "zero"
        answer = (
            f"Pearson correlation r = {correlation:.3f} ({strength} {direction} "
            f"relationship, based on {len(paired)} paired answers). "
            "A correlation does not show that screen time causes sleep changes."
        )
    return (
        "Is daily screen time correlated with sleep?",
        answer,
        "Correlation summarizes how two numeric responses move together without implying cause and effect.",
    )


# Question 11: Show food percentages overall and within each section.
def question_11(data):
    valid = data.dropna(subset=[FOOD])
    if valid.empty:
        answer = "No food preference answers."
    else:
        overall = (
            (valid[FOOD].value_counts(normalize=True) * 100)
            .round(1)
            .rename_axis("Food choice")
        )
        by_section = pd.crosstab(
            valid["Section Label"], valid[FOOD], normalize="index"
        ).mul(100).round(1)
        by_section.columns.name = "Food choice"
        answer = (
            "Overall (%):\n"
            + overall.to_string()
            + "\nWithin each section (%):\n"
            + by_section.to_string()
        )
    return (
        "What percentage prefers each food, and does it vary by section?",
        answer,
        "Percentages make groups of different sizes easier to compare fairly.",
    )


# Question 12: Find the most frequently named singer after safe text merging.
def question_12(data):
    modes = data[SINGER].mode()
    answer = (
        f"{modes.iloc[0]} (frequency: {int(data[SINGER].value_counts().iloc[0])})."
        if not modes.empty
        else "No singer answers."
    )
    return (
        "Which singer was named most often after near-duplicate cleanup?",
        answer,
        "Combining safe spelling variants prevents one singer from being split across labels.",
    )


# Question 13: Find the most common movie after safe text merging.
def question_13(data):
    modes = data[MOVIE].mode()
    answer = (
        f"{modes.iloc[0]} (frequency: {int(data[MOVIE].value_counts().iloc[0])})."
        if not modes.empty
        else "No movie answers."
    )
    return (
        "Which movie was named most often after near-duplicate cleanup?",
        answer,
        "A cleaned frequency count highlights shared movie choices despite minor spelling differences.",
    )


def print_questions(data):
    """Run each question function and format all answers consistently."""
    questions = [
        question_1,
        question_2,
        question_3,
        question_4,
        question_5,
        question_6,
        question_7,
        question_8,
        question_9,
        question_10,
        question_11,
        question_12,
        question_13,
    ]
    emit("SURVEY QUESTIONS AND ANSWERS")
    for number, question_function in enumerate(questions, start=1):
        question, answer, why = question_function(data)
        emit(f"Question {number}: {question}")
        emit(f"Answer: {answer}")
        emit(f"Why it's interesting: {why}")
        emit()


def print_class_awards(data, details):
    """Award section and individual records using the cleaned responses."""
    emit("CLASS AWARDS")
    sleep_by_section = data.groupby("Section Label")[SLEEP].mean().dropna()
    screen_by_section = data.groupby("Section Label")[SCREEN_TIME].mean().dropna()
    if not sleep_by_section.empty:
        emit(
            f"- Sleepiest Section: {sleep_by_section.idxmax()} "
            f"({sleep_by_section.max():.2f} average hours)."
        )
    if not screen_by_section.empty:
        emit(
            f"- Most Screen-Addicted Section: {screen_by_section.idxmax()} "
            f"({screen_by_section.max():.2f} average hours/day)."
        )

    commute_rows = data.dropna(subset=[COMMUTE])
    if commute_rows.empty:
        emit("- Longest Commute: no valid commute answers.")
    else:
        longest = commute_rows[COMMUTE].max()
        winners = commute_rows.loc[commute_rows[COMMUTE] == longest]
        outlier_ids = set(details["outliers"][COMMUTE]["Student ID"].tolist())
        winner_text = ", ".join(
            f"student {int(row['Student ID'])}"
            for _, row in winners.iterrows()
        )
        note = " (IQR outlier)" if any(
            int(student_id) in outlier_ids for student_id in winners["Student ID"]
        ) else ""
        emit(f"- Longest Commute: {winner_text}, {longest:g} minutes{note}.")

    wrapped = details["analysis_data"].dropna(subset=[WRAPPED])
    if wrapped.empty:
        emit("- Biggest Music Listener: no valid non-outlier Wrapped answers.")
    else:
        largest = wrapped[WRAPPED].max()
        winners = wrapped.loc[wrapped[WRAPPED] == largest]
        winner_text = ", ".join(
            f"student {int(row['Student ID'])}"
            for _, row in winners.iterrows()
        )
        emit(
            f"- Biggest Music Listener: {winner_text}, "
            f"{largest:g} minutes (Wrapped IQR outliers excluded)."
        )
    emit()


def print_average_student(data):
    """Find the respondent closest to numeric class averages using z-scores."""
    emit("THE AVERAGE STUDENT")
    columns = [SLEEP, PYTHON_COMFORT, GIT_COMFORT, SCREEN_TIME, COMMUTE, WRAPPED]
    values = data[columns].copy()
    means = values.mean()
    deviations = values.std(ddof=0).replace(0, pd.NA)
    z_scores = (values - means) / deviations
    distances = z_scores.pow(2).mean(axis=1, skipna=True).pow(0.5)
    distances = distances.dropna()
    if distances.empty:
        emit("- Not enough numeric responses to identify an average student.")
        emit()
        return

    best_index = distances.idxmin()
    student = data.loc[best_index]
    details = []
    labels = [
        (SLEEP, "sleep", "hours"),
        (PYTHON_COMFORT, "Python comfort", "/5"),
        (GIT_COMFORT, "Git familiarity", "/5"),
        (SCREEN_TIME, "screen time", "hours/day"),
        (COMMUTE, "commute", "minutes"),
        (WRAPPED, "Wrapped listening", "minutes"),
    ]
    for column, label, unit in labels:
        value = student[column]
        if pd.notna(value):
            details.append(f"{label} {value:g} {unit}")
    emit(
        f"- Student {int(student['Student ID'])} is closest to the numeric class "
        f"averages (root-mean-square z-score distance {distances.loc[best_index]:.2f})."
    )
    emit(f"- Their available numeric answers: {', '.join(details)}.")
    emit(
        "- Method: each numeric answer is standardized as a z-score; the smallest "
        "average squared distance is the closest. Missing answers are skipped, "
        "and Wrapped outliers were excluded."
    )
    emit()


def print_most_similar_pair(data):
    """Find the two students with the most exact shared non-empty answers."""
    emit("MOST SIMILAR PAIR")
    response_columns = [
        column
        for column in data.columns
        if column not in ["Student ID", "Timestamp", SECTION, "Section Label"]
    ]
    best_pair = None
    best_matches = -1
    best_ratio = -1.0
    best_shared = 0

    for left_index in range(len(data)):
        left = data.iloc[left_index]
        for right_index in range(left_index + 1, len(data)):
            right = data.iloc[right_index]
            shared = 0
            matches = 0
            for column in response_columns:
                left_value = left[column]
                right_value = right[column]
                if pd.isna(left_value) or pd.isna(right_value):
                    continue
                shared += 1
                if left_value == right_value:
                    matches += 1
            ratio = matches / shared if shared else 0
            if (matches, ratio) > (best_matches, best_ratio):
                best_pair = (left, right)
                best_matches = matches
                best_ratio = ratio
                best_shared = shared

    if best_pair is None or best_shared == 0:
        emit("- Not enough shared answers to compare students.")
    else:
        left, right = best_pair
        emit(
            f"- Students {int(left['Student ID'])} and {int(right['Student ID'])} "
            f"match on {best_matches} of {best_shared} answers they both provided "
            f"({best_ratio:.1%})."
        )
        emit(
            "- Matching is exact after cleaning; blank answers and the unique "
            "timestamp are not compared."
        )
    emit()


def print_section_leaderboard(data):
    """Rank sections using Python comfort and lower daily screen time."""
    emit("SECTION LEADERBOARD")
    section_means = data.groupby("Section Label")[
        [PYTHON_COMFORT, SCREEN_TIME]
    ].mean().dropna()
    if section_means.empty:
        emit("- Not enough section data to calculate scores.")
        emit()
        return

    section_means["Combined score"] = (
        (section_means[PYTHON_COMFORT] / 5 * 70)
        + ((1 - section_means[SCREEN_TIME] / 24) * 30)
    )
    leaderboard = section_means.sort_values("Combined score", ascending=False)
    emit(
        "- Formula: Python comfort / 5 × 70 points, plus "
        "(1 − average screen-time hours / 24) × 30 points. Higher comfort "
        "and lower screen time raise the score."
    )
    emit(
        leaderboard[["Combined score", PYTHON_COMFORT, SCREEN_TIME]]
        .rename(
            columns={
                PYTHON_COMFORT: "Mean Python comfort",
                SCREEN_TIME: "Mean screen time",
            }
        )
        .round(2)
        .to_string()
    )
    emit()


def save_charts(data, output_folder):
    """Save three readable charts, including the numeric correlation heatmap."""
    numeric = data[NUMERIC_COLUMNS].copy()
    correlation = numeric.corr()
    fig, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=45, ha="right")
    axis.set_yticklabels(correlation.index)
    for row in range(len(correlation.index)):
        for column in range(len(correlation.columns)):
            value = correlation.iloc[row, column]
            if pd.notna(value):
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("Survey Numeric Variables: Correlation Heatmap")
    fig.colorbar(image, ax=axis, label="Pearson correlation")
    fig.tight_layout()
    heatmap_path = output_folder / "survey_correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    comfort = data.groupby("Section Label")[PYTHON_COMFORT].mean().dropna()
    fig, axis = plt.subplots(figsize=(7, 5))
    if comfort.empty:
        axis.text(0.5, 0.5, "No Python comfort data", ha="center", va="center")
    else:
        comfort.plot(kind="bar", ax=axis, color="steelblue")
    axis.set_title("Average Python Comfort by Section")
    axis.set_ylabel("Average rating (1 to 5)")
    axis.set_xlabel("")
    fig.tight_layout()
    comfort_path = output_folder / "python_comfort_by_section.png"
    fig.savefig(comfort_path, dpi=150)
    plt.close(fig)

    food_data = data.dropna(subset=[FOOD])
    food_percentages = pd.crosstab(
        food_data["Section Label"], food_data[FOOD], normalize="index"
    ).mul(100)
    fig, axis = plt.subplots(figsize=(8, 5))
    if food_percentages.empty:
        axis.text(0.5, 0.5, "No food preference data", ha="center", va="center")
    else:
        food_percentages.plot(kind="bar", stacked=True, ax=axis)
        axis.legend(title="Food choice", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.set_title("Food Preference by Section")
    axis.set_ylabel("Responses within section (%)")
    axis.set_xlabel("")
    fig.tight_layout()
    food_path = output_folder / "food_preference_by_section.png"
    fig.savefig(food_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [heatmap_path, comfort_path, food_path]


def main():
    csv_path = locate_csv()
    raw = pd.read_csv(csv_path)
    print_inspection(raw, csv_path)

    data, details = clean_data(raw)
    print_quality_report(raw, data, details)

    analysis_data = details["analysis_data"]
    print_questions(analysis_data)
    print_class_awards(data, details)
    print_average_student(analysis_data)
    print_most_similar_pair(data)
    print_section_leaderboard(data)

    output_folder = Path(__file__).resolve().parent
    chart_paths = save_charts(analysis_data, output_folder)
    emit("CHART FILES")
    for chart_path in chart_paths:
        emit(f"- {chart_path.name}")

    emit()
    report_path = output_folder / "survey_report.txt"
    emit(f"Full report written to: {report_path.name}")
    emit()
    emit("PANDAS FUNCTIONS USED (VIVA NOTES)")
    emit("- read_csv: loads the CSV into a DataFrame.")
    emit("- isna / notna: find missing values and valid entries.")
    emit("- to_numeric: converts numeric-looking text; errors='coerce' marks invalid text missing.")
    emit("- value_counts / mode / unique: summarize frequencies, most common, and distinct values.")
    emit("- groupby / mean / max / min: calculate summaries for groups and numeric columns.")
    emit("- quantile: calculate quartiles used by the IQR outlier rule.")
    emit("- explode / str.split: separate a multi-select music response into platform choices.")
    emit("- crosstab: compare food percentages between sections.")
    emit("- corr: calculate correlations between numeric columns.")
    emit("- dropna: omit missing values from a specific calculation.")
    emit()

    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
