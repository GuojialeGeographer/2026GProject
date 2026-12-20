# Cartographic boundary layers

Reference layers for cartography only, not inputs to indicator extraction or validation.

| File | Layers | Source and licence | Native CRS |
|---|---|---|---|
| `shenzhen_districts.gpkg` | 9 district-level polygons (Luohu, Futian, Nanshan, Baoan, Longgang, Yantian, Longhua, Pingshan, Guangming) | Alibaba Cloud DataV.GeoAtlas administrative boundaries (GB/T 2260 adcode 4403xx), as redistributed in `shenzhen.json` of the Ma and Kwan repository | WGS 84 (EPSG:4326) |

Prepared on 2026-09-08 from `shenzhen.json`. Coordinates were checked against the 465-location
Shenzhen manifest used by the restorative-quality and six-dimension tasks: 463/465 points (99.6%)
fall inside the district union, with the two remaining points within 180 m of a district edge, so
no coordinate-system correction (e.g. GCJ-02 offset) is applied. The previous OSM municipality
outline (`shenzhen_boundaries.gpkg`, relation 3464353) is no longer used because its coastline
generalisation excluded a visible fraction of the same manifest points.

## Source and terms

- Original service: DataV.GeoAtlas, https://datav.aliyun.com/portal/school/atlas/area_selector
  (Shenzhen, adcode 440300, district level). The file used here is the copy shipped as
  `shenzhen.json` in https://github.com/MMHHRR/VLM_restorative-quality.
- DataV.GeoAtlas publishes these outlines for map visualisation and does not attach a separate
  open-data licence. PyRestore therefore uses the layer only as a cartographic backdrop for
  Figure 7: no indicator, validation value or spatial statistic is computed from it.
- Administrative boundaries of China are subject to national surveying and mapping rules; the
  layer is not an authoritative boundary and should not be reused as one.
