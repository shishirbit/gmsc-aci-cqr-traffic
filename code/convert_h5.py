"""Convert the DCRNN files metr-la.h5 / pems-bay.h5 to the CSV files read by data.py.

  python convert_h5.py metr-la.h5 METR-LA.csv
  python convert_h5.py pems-bay.h5 PEMS-BAY.csv

Rows are 5-minute time stamps, columns are sensor IDs, values are speeds in mph.
A value of exactly 0 is treated as missing by data.py.
"""
import sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
pd.read_hdf(src).to_csv(dst)
print(f'wrote {dst}')
