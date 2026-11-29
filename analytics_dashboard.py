import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(BASE_DIR, "student_dataset.csv")
CLEAN_CSV = os.path.join(BASE_DIR, "cleaned_dataset.csv")
SUMMARY_TXT = os.path.join(BASE_DIR, "dashboard_summary.txt")
def create_sample_dataset():
    data = {
        "roll_no": ["1101", "1102", "1103", "1104", "1105", "1106", "1107", "1285"],
        "name": ["Aarav", "Diya", "Rohan", "Ananya", "Kabir", "Meera", "Vivaan", "Jackk"],
        "department": ["AIML", "AIML", "CSE", "CSE", "AIML", "ENTC", "CSE", "AIML"],
        "semester": ["Sem1", "Sem1", "Sem1", "Sem1", "Sem2", "Sem2", "Sem2", "Sem2"],
        "subject": ["Python", "IDS", "Python", "IDS", "EngineeringMathematics", "Python", "EngineeringMathematics", "IDS"],
        "marks": [92.0, 88.0, 64.0, 79.0, np.nan, 55.0, 84.0, 95.0],
        "attendance": [94.0, 90.0, 72.0, 85.0, 88.0, 68.0, np.nan, 96.0]
    }
    df = pd.DataFrame(data)
    df.to_csv(RAW_CSV, index=False)
    print(f"Created {RAW_CSV}")
def load_and_clean_data():
    if not os.path.exists(RAW_CSV):
        create_sample_dataset()
    df = pd.read_csv(RAW_CSV)
    df["marks"] = pd.to_numeric(df["marks"], errors="coerce")
    df["attendance"] = pd.to_numeric(df["attendance"], errors="coerce")
    df["marks"] = df["marks"].fillna(df.groupby("subject")["marks"].transform("mean"))
    df["marks"] = df["marks"].fillna(df["marks"].mean()).round(2)
    df["attendance"] = df["attendance"].fillna(df["attendance"].mean()).round(2)
    df["marks"] = df["marks"].clip(0, 100)
    df["attendance"] = df["attendance"].clip(0, 100)
    df["grade"] = np.where(df["marks"] >= 90, "A+",
                  np.where(df["marks"] >= 80, "A",
                  np.where(df["marks"] >= 70, "B",
                  np.where(df["marks"] >= 60, "C",
                  np.where(df["marks"] >= 50, "D", "F")))))
    df["support_needed"] = np.where((df["marks"] < 60) | (df["attendance"] < 75), "Yes", "No")
    df.to_csv(CLEAN_CSV, index=False)
    return df
def get_stats(df):
    m = df["marks"].to_numpy(dtype=float)
    a = df["attendance"].to_numpy(dtype=float)
    return {
        "mean": round(float(np.mean(m)), 2),
        "median": round(float(np.median(m)), 2),
        "max": round(float(np.max(m)), 2),
        "min": round(float(np.min(m)), 2),
        "std": round(float(np.std(m)), 2),
        "att_avg": round(float(np.mean(a)), 2)
    }
def show_dashboard(df):
    st = get_stats(df)
    top = df.loc[df["marks"].idxmax()]
    subj_avg = df.groupby("subject")["marks"].mean().round(2)
    sem_avg = df.groupby("semester")["marks"].mean().round(2)
    support = df[df["support_needed"] == "Yes"]
    print("\n--- Academic Performance Analytics Dashboard ---")
    print(f"Rows: {len(df)} | Unique Students: {df['roll_no'].nunique()}")
    print(f"Mean: {st['mean']} | Median: {st['median']} | Std Dev: {st['std']}")
    print(f"Highest: {st['max']} ({top['name']} - {top['subject']}) | Lowest: {st['min']}")
    print(f"Average Attendance: {st['att_avg']}%")
    print("\nGrade Counts:")
    print(df["grade"].value_counts().to_string())
    print("\nSubject Average:")
    print(subj_avg.to_string())
    print("\nSemester Average:")
    print(sem_avg.to_string())
    print("\nNeeds Support:")
    print("None" if support.empty else support[["roll_no", "name", "subject", "marks", "attendance"]].to_string(index=False))
    lines = [
        "SANJIVANI UNIVERSITY - ACADEMIC ANALYTICS SUMMARY",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Records: {len(df)} | Unique Students: {df['roll_no'].nunique()}",
        f"Mean Marks: {st['mean']} | Median: {st['median']} | Std Dev: {st['std']}",
        f"Top Score: {st['max']} ({top['name']})",
        f"Average Attendance: {st['att_avg']}%",
        "Grades: " + str(df["grade"].value_counts().to_dict())
    ]
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved summary to {SUMMARY_TXT}")
def make_charts(df):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    subj = df.groupby("subject")["marks"].mean().sort_values(ascending=False)
    axes[0, 0].bar(subj.index, subj.values)
    axes[0, 0].set_title("Subject Average Marks")
    grades = df["grade"].value_counts()
    axes[0, 1].pie(grades.values, labels=grades.index, autopct="%1.1f%%")
    axes[0, 1].set_title("Grade Distribution")
    axes[1, 0].hist(df["marks"], bins=6, edgecolor="black")
    axes[1, 0].set_title("Marks Histogram")
    sns.boxplot(data=df, x="semester", y="marks", ax=axes[1, 1])
    axes[1, 1].set_title("Semester Marks Boxplot")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "dashboard_overview.png"))
    plt.close(fig)
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
    sns.countplot(data=df, x="grade", ax=axes2[0])
    axes2[0].set_title("Grade Count")
    pivot = df.pivot_table(index="name", columns="subject", values="marks", aggfunc="mean")
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues", ax=axes2[1])
    axes2[1].set_title("Marks Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "performance_charts.png"))
    plt.close(fig2)
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    trend = df.groupby("semester")[["marks", "attendance"]].mean()
    ax3.plot(trend.index, trend["marks"], marker="o", label="Marks")
    ax3.plot(trend.index, trend["attendance"], marker="s", label="Attendance %")
    ax3.set_title("Semester Trend")
    ax3.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "semester_trend.png"))
    plt.close(fig3)
    print("Generated dashboard_overview.png, performance_charts.png, and semester_trend.png")
def main():
    df = load_and_clean_data()
    while True:
        print("\nAcademic Performance Analytics Dashboard")
        print("1. Show Dashboard & Save Summary")
        print("2. Generate Charts")
        print("3. View Cleaned Dataset")
        print("4. Reload Dataset")
        print("5. Exit")
        choice = input("Choice (1-5): ").strip()
        if choice == "1":
            show_dashboard(df)
        elif choice == "2":
            make_charts(df)
        elif choice == "3":
            print(df.to_string(index=False))
        elif choice == "4":
            df = load_and_clean_data()
            print("Reloaded and cleaned dataset.")
        elif choice == "5":
            break
        else:
            print("Enter 1 to 5.")

if __name__ == "__main__":
    main()