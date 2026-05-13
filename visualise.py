import pandas as pd
import folium

# Load points
df = pd.read_csv("india_no2_monthwise/sample_points.csv")

# Center map roughly over India
m = folium.Map(location=[22.5, 79.0], zoom_start=5, tiles="CartoDB positron")

# Add points
for _, row in df.iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=3,
        popup=row["grid_id"],
        color="blue",
        fill=True,
        fill_opacity=0.7,
    ).add_to(m)

# Save map
m.save("sample_points_map.html")
print("Saved: sample_points_map.html")