"""Downloads the USGS terrain tiles that `load_raw_data.py` reads (1 arc-second, about 170 MB) into `raw_data/`."""
from pathlib import Path
from urllib.request import urlretrieve

terrain_folder = Path(__file__).parent / "raw_data"
tiles = ["n47w123", "n47w122", "n47w121"]  # Each 1 x 1 degree, named by its northwest corner: 46-47 N, 123-120 W


def download_raw_data():
    terrain_folder.mkdir(exist_ok=True)
    for tile in tiles:
        file = terrain_folder / f"USGS_1_{tile}.tif"
        if not file.exists():
            print(f"Downloading {file.name}...")
            urlretrieve(
                f"https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/{tile}/{file.name}",
                file,
            )


if __name__ == '__main__':
    download_raw_data()
