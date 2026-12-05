import numpy as np

path = r"C:\Users\RIKI HOSEN\Downloads\StressNet-Detecting-stress-from-thermal-videos\data\isti_labels\sample_isti.npy"

values = np.load(path)

q1, q2 = np.quantile(values, [1/3, 2/3])

classes = np.digitize(values, [q1, q2])

names = {
    0: "No Stress",
    1: "Low Stress",
    2: "High Stress"
}

print("\n===== THREE-CLASS GROUPING =====")
print(f"No Stress: ISTI <= {q1:.6f}")
print(f"Low Stress: {q1:.6f} < ISTI <= {q2:.6f}")
print(f"High Stress: ISTI > {q2:.6f}")

for i in range(3):
    group = values[classes == i]
    print(f"\n{names[i]}")
    print("Observations:", len(group))
    print("Mean ISTI:", round(float(group.mean()), 6))
    print("Minimum:", round(float(group.min()), 6))
    print("Maximum:", round(float(group.max()), 6))
