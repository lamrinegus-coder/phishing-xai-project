from pathlib import Path
import sys
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))

from evaluate import evaluate_trained_models, print_evaluation_summary
from models import save_two_stage_models, train_two_stage_models


def main() -> None:
    # የምትጠቀመውን የስልጠና ዳታ ፋይል እዚህ አስተካክል
    csv_path = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
    df = pd.read_csv(csv_path)

    trained = train_two_stage_models(df)
    save_two_stage_models(trained)

    eval_results = evaluate_trained_models(df, trained, threshold=0.5, save_report=True)
    print_evaluation_summary(eval_results)


if __name__ == "__main__":
    main()