from pathlib import Path
import pandas as pd


def load_arff_dataframe(arff_path: str | Path, drop_duplicates: bool = True) -> tuple[pd.DataFrame, dict]:
    """
    ARFF ፋይልን አንብቦ ወደ DataFrame ይቀይራል፤ የተበላሹ መስመሮችን ያጣራል፣
    የተደጋገሙትንም ሪፖርት ያደርጋል ወይም ያስወግዳል።
    """
    path = Path(arff_path)
    arff_text = path.read_text(encoding="utf-8", errors="replace")

    attributes: list[str] = []
    rows: list[list[int]] = []
    skipped_rows = 0
    in_data = False

    for raw_line in arff_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue

        lower = line.lower()
        if lower.startswith("@attribute"):
            parts = line.split()
            if len(parts) >= 2:
                attributes.append(parts[1].strip().strip("'\""))
        elif lower.startswith("@data"):
            in_data = True
        elif in_data:
            cells = [c.strip() for c in line.split(",")]
            if len(cells) != len(attributes):
                skipped_rows += 1
                continue
            try:
                rows.append([int(float(c)) for c in cells])
            except ValueError:
                skipped_rows += 1

    df = pd.DataFrame(rows, columns=attributes)
    duplicate_count = int(df.duplicated().sum()) if not df.empty else 0

    if drop_duplicates and duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    audit = {
        "file": str(path),
        "clean_rows": len(df),
        "columns": len(attributes),
        "skipped_malformed_rows": skipped_rows,
        "duplicates_found": duplicate_count,
    }
    return df, audit


if __name__ == "__main__":
    default_arff = Path("data/Training Dataset.arff")
    if default_arff.exists():
        clean_df, summary = load_arff_dataframe(default_arff, drop_duplicates=True)
        print("Audit Summary:", summary)
        print("Shape:", clean_df.shape)