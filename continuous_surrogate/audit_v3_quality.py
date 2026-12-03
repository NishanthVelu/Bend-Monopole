import numpy as np

path = "data/continuous_mom_dataset_xy_v3.npz"

with np.load(path, allow_pickle=False) as d:
    p = d["parameters"]
    f = d["frequencies_hz"]
    z = d["impedances_ohm"]
    y = d["targets"]
    mask = d["masks"]

R, X = z[:, 0], z[:, 1]
Zmag = np.abs(R + 1j * X)

print("\n========== IMPEDANCE QUALITY AUDIT ==========")
print("Negative resistance:", np.sum(R < 0))
print("Resistance below 0.1 ohm:", np.sum(R < 0.1))
print("Resistance above 200 ohm:", np.sum(R > 200))
print("Impedance magnitude above 200 ohm:", np.sum(Zmag > 200))
print("Impedance magnitude above 500 ohm:", np.sum(Zmag > 500))

for name, a in [
    ("Resistance", R),
    ("Reactance", X),
    ("Impedance magnitude", Zmag),
]:
    print("\n", name)
    print("Min:", np.min(a))
    print("1%:", np.percentile(a, 1))
    print("5%:", np.percentile(a, 5))
    print("Median:", np.median(a))
    print("95%:", np.percentile(a, 95))
    print("99%:", np.percentile(a, 99))
    print("Max:", np.max(a))

print("\n========== EXTREME IMPEDANCE SAMPLES ==========")

for i in np.argsort(Zmag)[-20:][::-1]:
    print(
        f"ID={i:3d} V={p[i,0]:.3f} "
        f"H={p[i,1]:.3f} "
        f"F={f[i]/1e9:.6f} GHz "
        f"R={R[i]:.3f} "
        f"X={X[i]:.3f} "
        f"|Z|={Zmag[i]:.3f}"
    )

print("\n========== CURRENT TARGET AUDIT ==========")
print("Non-finite current values:", np.sum(~np.isfinite(y)))
print("Non-finite impedance values:", np.sum(~np.isfinite(z)))
print("Global maximum current component:", np.max(np.abs(y)))
print("Mean conductor pixels:", np.mean(mask.sum(axis=(1,2))))
print("Minimum conductor pixels:", np.min(mask.sum(axis=(1,2))))
print("Maximum conductor pixels:", np.max(mask.sum(axis=(1,2))))

print("\n========== FREQUENCY / GEOMETRY ==========")
print("Unique frequency values:", len(np.unique(f)))
print("Unique V values:", len(np.unique(p[:,0])))
print("Unique H values:", len(np.unique(p[:,1])))

