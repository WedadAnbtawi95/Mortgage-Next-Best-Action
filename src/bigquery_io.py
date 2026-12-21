"""BigQuery read/write helper. Falls back to local CSVs when GCP_PROJECT isn't set.

Settings come from environment variables (.env): GCP_PROJECT, BQ_DATASET and BQ_LOCATION.
When GCP_PROJECT is not set, reads and writes use the project's local data and outputs folders.
Upload the CSV files to BigQuery once: python -m src.bigquery_io
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from mortgage_nba.data_preprocessing import DataPreprocessor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SQL_DIR = ROOT / "sql"
OUTPUT_DIR = ROOT / "outputs"


class BigQueryIO:
    """Provide a common interface for BigQuery and local CSV storage."""

    def __init__(self, project: str | None = None, dataset: str | None = None,
                 location: str | None = None, client=None, output_dir: Path = OUTPUT_DIR):
        self.project = project or os.getenv("GCP_PROJECT")
        self.dataset = dataset or os.getenv("BQ_DATASET", "src")
        self.location = location or os.getenv("BQ_LOCATION", "EU")
        self.output_dir = Path(output_dir)
        self._client = client

    @staticmethod
    def _fix_types(df: pd.DataFrame) -> pd.DataFrame:
        for col in ["employment_type", "action"]:
            if col in df.columns:
                df[col] = df[col].astype(str)
        return df

    @property
    def use_bigquery(self) -> bool:
        return bool(self.project) or self._client is not None

    @property
    def client(self):
        """Create and cache the BigQuery client when cloud access is configured."""
        if self._client is None:
            from google.cloud import bigquery   # Import the cloud client only when BigQuery is enabled
            self._client = bigquery.Client(project=self.project, location=self.location)
        return self._client

    def table_id(self, table: str) -> str:
        return f"{self.project}.{self.dataset}.{table}"

    def read_sql(self, name: str, **params) -> str:
        """Load a SQL template and substitute its configured table references."""
        sql = (SQL_DIR / f"{name}.sql").read_text()
        return sql.format(project=self.project, dataset=self.dataset, **params)

    def run_query(self, name: str, **params) -> pd.DataFrame:
        """Execute a SQL template in BigQuery and return the result as a DataFrame."""
        return self._fix_types(self.client.query(self.read_sql(name, **params)).to_dataframe())

    def read_table(self, table: str) -> pd.DataFrame:
        """Read a table from BigQuery or its corresponding local CSV file."""
        if not self.use_bigquery:
            return DataPreprocessor.load_data(DATA_DIR / f"{table}.csv")
        query = f"SELECT * FROM `{self.table_id(table)}`"
        return self._fix_types(self.client.query(query).to_dataframe())

    def write_table(self, df: pd.DataFrame, table: str, mode: str = "append") -> str:
        """
        Write a DataFrame to BigQuery, or to outputs/<table>.csv when running locally.
        mode: "append" -> adds rows, "replace" -> overwrites.
        Returns where the data went.
        """
        if mode not in ("append", "replace"):
            raise ValueError("mode must be 'append' or 'replace'")

        if not self.use_bigquery:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"{table}.csv"
            append = mode == "append" and path.exists()
            df.to_csv(path, mode="a" if append else "w", header=not append, index=False)
            return str(path)

        from google.cloud import bigquery
        disposition = (bigquery.WriteDisposition.WRITE_APPEND if mode == "append"
                       else bigquery.WriteDisposition.WRITE_TRUNCATE)
        job = self.client.load_table_from_dataframe(
            df, self.table_id(table),
            job_config=bigquery.LoadJobConfig(write_disposition=disposition))
        job.result()                       # Wait for the load job to complete
        return self.table_id(table)

    def upload_csv_files(self) -> None:
        """Create the dataset if necessary and upload the local CSV files."""
        self.client.create_dataset(f"{self.project}.{self.dataset}", exists_ok=True)
        for path in sorted(DATA_DIR.glob("*.csv")):
            where = self.write_table(DataPreprocessor.load_data(path), path.stem, mode="replace")
            print(f"Loaded {path.name} -> {where}")


def main() -> None:
    bq = BigQueryIO()
    if not bq.use_bigquery:
        raise SystemExit("Set GCP_PROJECT first (see .env.example).")
    bq.upload_csv_files()


if __name__ == "__main__":
    main()
