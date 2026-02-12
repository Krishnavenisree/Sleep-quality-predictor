import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "sleep.csv")


def _create_synthetic(n=500, seed=42):
    np.random.seed(seed)
    return pd.DataFrame({
        "sleep_duration": np.round(np.random.uniform(4, 9, n), 1),
        "exercise_minutes": np.random.randint(0, 90, n),
        "screen_time": np.random.randint(0, 180, n),
        "caffeine_intake": np.random.choice(["None", "Low", "Moderate", "High"], n),
        "stress_level": np.random.randint(0, 11, n),
        "interruptions": np.random.choice(["Yes", "No"], n, p=[0.25, 0.75]),
        "sleep_quality": np.random.choice(["Good", "Average", "Poor"], n, p=[0.45, 0.35, 0.2])
    })


# Load data (prefer user-provided CSV)
if os.path.exists(DATA_PATH):
    data = pd.read_csv(DATA_PATH)
else:
    data = _create_synthetic()

# Ensure expected columns exist
expected_cols = {"sleep_duration", "exercise_minutes", "screen_time", "caffeine_intake", "stress_level", "interruptions", "sleep_quality"}
if not expected_cols.issubset(set(data.columns)):
    raise ValueError(f"Dataset must contain columns: {sorted(list(expected_cols))}")

# Prepare label encoders for categorical columns
label_encoders = {}
for col in ["caffeine_intake", "interruptions", "sleep_quality"]:
    le = LabelEncoder()
    data[col] = data[col].astype(str)
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Features/target
X = data.drop("sleep_quality", axis=1)
y = data["sleep_quality"]

# Train a model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)


def predict_sleep_quality(user_data: dict) -> str:
    """Predict sleep quality from a user data dict.

    Expected keys: sleep_duration, exercise_minutes, screen_time,
                   caffeine_intake, stress_level, interruptions
    Returns: one of the original labels (e.g. 'Good', 'Average', 'Poor')
    """
    df = pd.DataFrame([user_data])

    # Ensure all expected columns present and in correct order
    df = df.reindex(columns=X.columns)

    # Convert types
    df["sleep_duration"] = df["sleep_duration"].astype(float)
    df["exercise_minutes"] = df["exercise_minutes"].astype(int)
    df["screen_time"] = df["screen_time"].astype(int)
    df["stress_level"] = df["stress_level"].astype(int)

    # Encode categorical inputs (accept either category name or numeric index)
    for col in ["caffeine_intake", "interruptions"]:
        val = df.at[0, col]
        le = label_encoders[col]
        encoded = None
        # If already an integer index
        if isinstance(val, (int, np.integer)):
            idx = int(val)
            if 0 <= idx < len(le.classes_):
                encoded = idx
            else:
                raise ValueError(f"Invalid numeric value for {col}: {val}")
        else:
            sval = str(val)
            # If the provided string matches a known class
            if sval in le.classes_:
                encoded = le.transform([sval])[0]
            # If the string is numeric, treat as index
            elif sval.isdigit():
                idx = int(sval)
                if 0 <= idx < len(le.classes_):
                    encoded = idx
                else:
                    raise ValueError(f"Invalid numeric value for {col}: {val}")
            else:
                raise ValueError(f"Unknown value for {col}: {val}. Expected one of: {list(le.classes_)} or index.")

        df[col] = encoded

    pred = model.predict(df)[0]
    return label_encoders["sleep_quality"].inverse_transform([pred])[0]


def generate_tips(data: dict) -> list:
    tips = []
    # Expect similar keys to predict_sleep_quality
    if data.get("screen_time", 0) > 60:
        tips.append("Reduce screen time before bed.")
    if int(data.get("exercise_minutes", 0)) < 20:
        tips.append("Increase daily physical activity.")
    if int(data.get("stress_level", 0)) > 6:
        tips.append("Practice relaxation or meditation.")
    if str(data.get("interruptions", "No")).lower() in ["yes", "true", "1"]:
        tips.append("Address causes of nightly interruptions.")
    if not tips:
        tips.append("Great habits! Keep it up.")
    return tips


if __name__ == "__main__":
    # Simple CLI fallback for quick testing
    print("=== Sleep Quality Predictor (CLI) ===")
    try:
        sd = float(input("Sleep duration (hours): "))
        ex = int(input("Exercise duration (minutes): "))
        stime = int(input("Screen time before bed (minutes): "))
        stress = int(input("Stress level (0-10): "))
        print("Caffeine options: None, Low, Moderate, High")
        caf = input("Caffeine intake: ")
        intr = input("Sleep interruptions? (Yes/No): ")

        user = {
            "sleep_duration": sd,
            "exercise_minutes": ex,
            "screen_time": stime,
            "caffeine_intake": caf,
            "stress_level": stress,
            "interruptions": intr
        }

        res = predict_sleep_quality(user)
        tips = generate_tips(user)
        print(f"\nPredicted Sleep Quality: {res}\n")
        print("Suggestions:")
        for t in tips:
            print("-", t)
    except Exception as e:
        print("Error:", e)
