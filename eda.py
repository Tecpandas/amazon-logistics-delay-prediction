from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_FILE = DATA_DIR / "amazon_delivery.csv"
OUTPUT_FILE = DATA_DIR / "cleaned_amazon_delivery.csv"

CATEGORY_COLUMNS = ["Weather", "Traffic", "Vehicle", "Area"]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["Agent_Rating", "Weather", "Delivery_Time"] + CATEGORY_COLUMNS
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    df = df.copy()

    for col in CATEGORY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    df["Delivery_Time"] = pd.to_numeric(df["Delivery_Time"], errors="coerce")
    df["Agent_Rating"] = pd.to_numeric(df["Agent_Rating"], errors="coerce")

    df["Agent_Rating"].fillna(df["Agent_Rating"].mean(), inplace=True)

    weather_mode = df["Weather"].mode()
    if not weather_mode.empty:
        df["Weather"].fillna(weather_mode[0], inplace=True)

    df.drop_duplicates(inplace=True)
    df["Delayed"] = df["Delivery_Time"].apply(lambda x: 1 if pd.notna(x) and x > 45 else 0)

    return df


def save_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def print_overview(df: pd.DataFrame) -> None:
    print("First 5 Rows:")
    print(df.head())
    print("\nDataset Shape:")
    print(df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nDataset Info:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDuplicate Rows:", df.duplicated().sum())
    print("\nDelay Counts:")
    print(df["Delayed"].value_counts())
    print("\nData Cleaning Completed Successfully!")


def plot_countplot(df: pd.DataFrame, x: str, title: str, xlabel: str = None, ylabel: str = None) -> None:
    plt.figure(figsize=(10, 6))
    sns.countplot(x=x, data=df)
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_boxplot(df: pd.DataFrame, x: str, y: str, title: str) -> None:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=x, y=y, data=df)
    plt.xticks(rotation=45)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def run_plots(df: pd.DataFrame) -> None:
    sns.set_style("whitegrid")
    plot_countplot(df, x="Delayed", title="Delayed vs On-Time Deliveries", xlabel="Delayed", ylabel="Count")
    plot_boxplot(df, x="Weather", y="Delivery_Time", title="Weather vs Delivery Time")
    plot_boxplot(df, x="Traffic", y="Delivery_Time", title="Traffic vs Delivery Time")
    plot_boxplot(df, x="Vehicle", y="Delivery_Time", title="Vehicle Type vs Delivery Time")
    plot_boxplot(df, x="Area", y="Delivery_Time", title="Area Type vs Delivery Time")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x="Agent_Rating", y="Delivery_Time", data=df)
    plt.title("Agent Rating vs Delivery Time")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def print_business_insights(df: pd.DataFrame) -> None:
    print("\n----- BUSINESS INSIGHTS -----")
    avg_delivery = df["Delivery_Time"].mean()
    print(f"\nAverage Delivery Time: {avg_delivery:.2f} minutes")

    if not df["Weather"].mode().empty:
        print(f"Most Common Weather Condition: {df['Weather'].mode()[0]}")
    if not df["Traffic"].mode().empty:
        print(f"Most Common Traffic Condition: {df['Traffic'].mode()[0]}")

    if not df.groupby("Vehicle")["Delivery_Time"].mean().empty:
        best_vehicle = df.groupby("Vehicle")["Delivery_Time"].mean().idxmin()
        print(f"Best Performing Vehicle Type: {best_vehicle}")

    if not df.groupby("Area")["Delivery_Time"].mean().empty:
        worst_area = df.groupby("Area")["Delivery_Time"].mean().idxmax()
        print(f"Area with Highest Delivery Time: {worst_area}")


def main() -> None:
    df = load_data(INPUT_FILE)
    df = clean_data(df)
    save_data(df, OUTPUT_FILE)
    print_overview(df)
    run_plots(df)
    print_business_insights(df)


if __name__ == "__main__":
    main()

print("\nEDA Completed Successfully!")

