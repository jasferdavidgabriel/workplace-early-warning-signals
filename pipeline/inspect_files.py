"""
Print the structure of downloaded data files so it can be shared without sharing the data.

Usage:  python3 pipeline/inspect_files.py raw/new_downloads
Shows, for each CSV / TXT / XLSX / ZIP in the folder: size, column names, the first 3 rows,
and for codebooks the first lines. Paste the output into the chat.
"""

import os
import sys
import zipfile

import pandas as pd


def show_table(path):
    try:
        if path.lower().endswith((".xlsx", ".xls")):
            sheets = pd.read_excel(path, sheet_name=None, nrows=3)
            for name, df in sheets.items():
                print(f"  sheet '{name}': {len(df.columns)} columns")
                print("   ", list(df.columns)[:60])
                print(df.head(3).to_string(max_colwidth=30)[:1500])
        else:
            df = pd.read_csv(path, nrows=3, encoding_errors="replace", sep=None, engine="python")
            print(f"  {len(df.columns)} columns")
            print("   ", list(df.columns)[:80])
            print(df.head(3).to_string(max_colwidth=30)[:1500])
    except Exception as ex:
        print(f"  could not read as a table ({ex}); first lines:")
        with open(path, errors="replace") as f:
            for _ in range(15):
                print("   ", f.readline().rstrip()[:200])


def main(folder):
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isdir(path):
            continue
        size = os.path.getsize(path) / 1e6
        print(f"\n=== {name} ({size:.1f} MB)")
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                for info in z.infolist()[:40]:
                    print(f"  {info.filename} ({info.file_size / 1e6:.1f} MB)")
        elif name.lower().endswith((".csv", ".txt", ".tsv", ".xlsx", ".xls", ".dat")):
            show_table(path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raw")
