import pandas as pd

def analyze_text_dataset(file_path="Dataset/moviereviews.csv"):
    try:
        df = pd.read_csv(file_path)

        # Replace missing reviews with empty string
        if "review" in df.columns:
            df["review"] = df["review"].fillna("")

        # ----- Summary Section -----
        summary = {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "missing_reviews": df["review"].isnull().sum() if "review" in df.columns else 0,
            "duplicate_rows": df.duplicated().sum(),
            "unique_labels": df["label"].nunique() if "label" in df.columns else 0,
            "label_counts": df["label"].value_counts().to_dict() if "label" in df.columns else {},
        }

        # ----- Column Information -----
        column_info = []
        for col in df.columns:
            column_info.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "unique": df[col].nunique(),
                "missing": df[col].isnull().sum(),
                "sample": ", ".join(df[col].astype(str).unique()[:3])  # 3 sample items
            })

        # ----- Additional Insights -----
        # Review length distribution
        if "review" in df.columns:
            df["text_length"] = df["review"].apply(lambda x: len(str(x).split()))
            text_length_stats = df["text_length"].describe().to_dict()
        else:
            text_length_stats = {}

        # Return data for charts
        numeric_data = {
            "label_distribution": summary["label_counts"],
            "text_length_distribution": text_length_stats
        }

        # ----- Dataset Preview -----
        table_html = df.head(10).to_html(
            classes="table table-bordered table-striped",
            index=False
        )

        return table_html, summary, column_info, numeric_data

    except Exception as e:
        return f"<p class='text-danger'>Error: {str(e)}</p>", None, None, None
