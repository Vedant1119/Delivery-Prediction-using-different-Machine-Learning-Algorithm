import pandas as pd

# 1. Detect separator automatically
with open("dataset.csv", "r", encoding="utf-8") as f:
    first_line = f.readline()
    if "," in first_line:
        sep = ","
    elif ";" in first_line:
        sep = ";"
    elif "\t" in first_line:
        sep = "\t"
    else:
        sep = r"\s+"   # spaces (whitespace)

# 2. Read the dataset using detected separator
df = pd.read_csv("dataset.csv", sep=sep, engine="python")

# 3. Clean column names (lowercase, replace spaces with '_')
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# 4. Trim spaces inside text cells
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# 5. Handle missing values
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])  # fill with mode
    else:
        df[col] = df[col].fillna(df[col].median())   # fill with median

# 6. Remove duplicates
df = df.drop_duplicates()

# 7. Save cleaned CSV (comma-separated)
df.to_csv("dataset_cleaned.csv", index=False)

print("✅ Cleaned data saved as dataset_cleaned.csv with comma-separated columns!")
