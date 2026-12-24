import numpy as np
import pandas as pd

from bench import SCHEMA, run
from fetch import prepare

prepare()
t = next(iter(SCHEMA))
k = "quorum"
d = pd.read_csv("predictions.csv")
frame = d[(d.table == t) & (d.fold == 0)].iloc[:, 2:].reset_index(drop=True)
repeat = run(t, 0, ["drop", k])
np.testing.assert_allclose(repeat.values, frame.values, atol=1e-6, rtol=0)
print("Passed", k, np.abs(repeat.values - frame.values).max())
