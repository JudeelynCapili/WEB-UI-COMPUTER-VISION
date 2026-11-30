from pathlib import Path
from urllib.request import urlopen

destination = Path(__file__).resolve().parents[2] / "assets" / "bus.jpg"
destination.parent.mkdir(parents=True, exist_ok=True)
url = "https://ultralytics.com/images/bus.jpg"
with urlopen(url, timeout=30) as response:
    data = response.read()
if not data.startswith(b"\xff\xd8"):
    raise RuntimeError("The sample-image URL did not return a JPEG")
destination.write_bytes(data)
print(f"Saved the Ultralytics sample image to {destination}")
