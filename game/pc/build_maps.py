"""Regenerate the fictional relief and Natural Earth locator map."""
from pathlib import Path
import gzip
import json
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

ASSETS = Path(__file__).parent / "Assets"
TILES = 5
TILE_SIZE = 2000
TILE_KM = 200 / TILES
ASSETS.mkdir(exist_ok=True)


def relief():
    rng = np.random.default_rng(4186)
    grids = {n: Image.fromarray(rng.normal(size=(n + 6, n + 6)).astype(np.float32))
             for n in (8, 17, 43, 111, 250, 690, 2100)}
    km_per_sample = TILE_KM / TILE_SIZE
    overview = Image.new("RGB", (TILES * 500, TILES * 500))
    for row in range(TILES):
        for column in range(TILES):
            x0 = column * TILE_KM
            y0 = row * TILE_KM
            x = (x0 + (np.arange(-1, TILE_SIZE + 1, dtype=np.float32) + .5) * km_per_sample)[None, :]
            y = (y0 + (np.arange(-1, TILE_SIZE + 1, dtype=np.float32) + .5) * km_per_sample)[:, None]

            def noise(cells):
                start_x = (x0 - km_per_sample) * cells / 200 + 3
                start_y = (y0 - km_per_sample) * cells / 200 + 3
                span = (TILE_KM + 2 * km_per_sample) * cells / 200
                return np.array(grids[cells].transform((TILE_SIZE + 2, TILE_SIZE + 2), Image.Transform.EXTENT,
                                (start_x, start_y, start_x + span, start_y + span), Image.Resampling.BICUBIC))

            river = 104 + 11 * np.sin(y / 25) + 4.5 * np.sin(y / 9.5)
            distance = np.abs(x - river)
            broad = noise(8)
            major = noise(17)
            medium = noise(43)
            sub = noise(111)
            fine = noise(250)
            detail = noise(690)
            texture = noise(2100)
            elevation = 185 + 115 * (1 - np.exp(-distance / 15))
            elevation += np.exp(-((x - 52 - 14 * np.sin(y / 32)) / 28) ** 2) * (340 + 116 * broad)
            elevation += np.exp(-((x - 157 - 12 * np.sin(y / 36)) / 25) ** 2) * (475 + 145 * broad)
            elevation += (29 * major + 14 * medium + 5.5 * sub + 2 * fine + .8 * detail) * np.clip(distance / 6, .18, 1)
            feeder = 147 + .29 * (x - 105) + 1.5 * np.sin(x / 6)
            # All horizontal dimensions are in kilometers.
            stream = (np.abs(y - feeder) < .029 + .010 * np.sin(x / 3)) & (x > 108) & (x < 168)
            water = (distance < .074 + .030 * np.sin(y / 6)) | stream
            water |= ((x - 122) / 2.85) ** 2 + ((y - 150) / 1.53) ** 2 + .20 * major < 1
            elevation = np.maximum(elevation, 90)
            elevation[water & ~stream] = np.minimum(elevation[water & ~stream], 177)
            height = np.ascontiguousarray(elevation[1:-1, 1:-1], dtype="<u2")
            with gzip.GzipFile(ASSETS / f"height-{column}-{row}.bin.gz", "wb", mtime=0) as file:
                file.write(height.tobytes())

            dy, dx = np.gradient(elevation)
            shade = np.clip(1 + (-dx - dy) * .92, .61, 1.39)
            forest = (major + .54 * medium + .28 * sub + .09 * detail + (elevation - 430) / 550) > .36
            farmland = (elevation < 370) & (fine + .8 * sub > -.26) & ~forest & ~water
            field_bands = np.sin(x * 19 + y * 13 + detail * .38) * 2
            field_tint = np.where(farmland, sub * 6 + field_bands, 0)
            rock = np.clip((elevation - 370) / 550, 0, 1)
            contours = (elevation % 50 < .75) & ~water
            color = np.empty((TILE_SIZE + 2, TILE_SIZE + 2, 3), dtype=np.uint8)
            for channel, (field, trees, peak, wet) in enumerate(zip(
                    (112, 119, 100), (59, 89, 77), (157, 148, 120), (39, 75, 88))):
                base = np.where(forest, trees + texture * 5, field + field_tint + texture * 2)
                value = (base * (1 - rock) + peak * rock) * shade
                value = np.where(contours, value * .88, value)
                color[:, :, channel] = np.where(water, wet, np.clip(value, 0, 255))
            tile = Image.fromarray(color[1:-1, 1:-1])
            tile.save(ASSETS / f"terrain-{column}-{row}.jpg", quality=89, subsampling=0)
            overview.paste(tile.resize((500, 500), Image.Resampling.LANCZOS), (column * 500, row * 500))
    overview.save(ASSETS / "terrain-overview.jpg", quality=92, subsampling=0)


def world():
    source = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
    with urllib.request.urlopen(source, timeout=30) as response:
        features = json.load(response)["features"]
    width, height = 7200, 3600
    image = Image.new("P", (width, height), 0)
    image.putpalette([20, 34, 39, 60, 83, 81, 116, 140, 129])
    draw = ImageDraw.Draw(image)

    def project(point):
        longitude, latitude = point
        return (longitude + 180) * width / 360, (90 - latitude) * height / 180

    for feature in features:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polygons = [polygons]
        for polygon in polygons:
            draw.polygon(list(map(project, polygon[0])), fill=1, outline=2)
            for hole in polygon[1:]:
                draw.polygon(list(map(project, hole)), fill=0)
    image.save(ASSETS / "world.png", bits=2, optimize=True)

def surrounding_land():
    # This middle scale extends the fictional relief toward the global land mask.
    size = 1200
    km_per_lon = 111.195 * np.cos(np.deg2rad(50.5))
    km_per_lat = 111.195
    world_map = Image.open(ASSETS / "world.png").convert("RGB")
    center_x = (180 + 9.7) * world_map.width / 360
    center_y = (90 - 50.5) * world_map.height / 180
    dx = 800 / km_per_lon * world_map.width / 360
    dy = 800 / km_per_lat * world_map.height / 180
    extent = (center_x - dx, center_y - dy, center_x + dx, center_y + dy)
    land = np.array(world_map.transform((size, size), Image.Transform.EXTENT, extent,
                                       resample=Image.Resampling.BICUBIC))[:, :, 1]
    along = np.linspace(-700, 900, size, dtype=np.float32)
    x, y = along[None, :], along[:, None]
    rng = np.random.default_rng(1896)
    broad = np.zeros((size, size), dtype=np.float32)
    for cells, weight in [(11, 11), (31, 8), (101, 5), (230, 3)]:
        noise = Image.fromarray(rng.normal(size=(cells, cells)).astype(np.float32))
        broad += weight * np.array(noise.resize((size, size), Image.Resampling.BICUBIC))

    relief = np.empty((size, size, 4), dtype=np.uint8)
    for channel, base in enumerate((69, 89, 87)):
        hills = 9 * np.sin(x / 63 + y / 90) + 7 * np.sin(y / 38 - x / 129)
        value = base + broad + hills
        relief[:, :, channel] = np.clip(value, 0, 255)
    relief[:, :, 3] = np.clip((land.astype(np.float32) - 34) / 46, 0, 1) * 255
    Image.fromarray(relief).save(ASSETS / "region.png")


if __name__ == "__main__":
    world()
    relief()
    surrounding_land()
