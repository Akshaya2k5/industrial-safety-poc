import pandas as pd
import random
import os

NUM_ROWS = 10000  # you can change later

rows = []

for _ in range(NUM_ROWS):
    pressure = random.uniform(50, 120)
    temperature = random.uniform(300, 600)
    maintenance_delay_days = random.randint(0, 60)
    previous_failures = random.randint(0, 5)

    accident = 1 if (
        pressure > 90 or
        temperature > 480 or
        maintenance_delay_days > 20 or
        previous_failures >= 2
    ) else 0

    rows.append({
        "pressure": round(pressure, 2),
        "temperature": round(temperature, 2),
        "maintenance_delay_days": maintenance_delay_days,
        "previous_failures": previous_failures,
        "accident_occurred": accident
    })

df = pd.DataFrame(rows)

output_path = os.path.join(os.path.dirname(__file__), "large_industrial_data.csv")
df.to_csv(output_path, index=False)

print(f"Generated {NUM_ROWS} rows at {output_path}")
