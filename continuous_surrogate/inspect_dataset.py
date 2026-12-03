import numpy as np

p = "data/continuous_mom_dataset_xy_v3.npz"

with np.load(p, allow_pickle=False) as d:
    for k in d.files:
        a = d[k]
        print(f"{k}: shape={a.shape}, dtype={a.dtype}")

    params = d["parameters"]
    freq = d["frequencies_hz"]
    zin = d["impedances_ohm"]

    print("\nUnique V:", len(np.unique(params[:, 0])))
    print("Unique H:", len(np.unique(params[:, 1])))
    print("V range:", params[:, 0].min(), params[:, 0].max())
    print("H range:", params[:, 1].min(), params[:, 1].max())
    print("Frequency range:", freq.min(), freq.max())
    print("Impedance real range:", zin[:, 0].min(), zin[:, 0].max())
    print("Impedance imaginary range:", zin[:, 1].min(), zin[:, 1].max())
