import argparse
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="/Documents/deza/submission.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.path)
    assert set(df.columns) == {"index", "predictions"}
    print(df.head())


if __name__ == "__main__":
    main()
