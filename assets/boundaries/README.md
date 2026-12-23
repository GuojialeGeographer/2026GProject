# assets/boundaries: district outlines of Shenzhen

Used only as a backdrop in the map figure (`scripts/make_shenzhen_map.py`) and, optionally, in the
interactive map. No indicator or statistic is computed from it.

| File | Content | Coordinate system |
|---|---|---|
| `shenzhen_districts.gpkg` | 9 district polygons: Luohu, Futian, Nanshan, Baoan, Longgang, Yantian, Longhua, Pingshan, Guangming | stored as EPSG:4326 |

**Source.** DataV.GeoAtlas (https://datav.aliyun.com/portal/school/atlas/area_selector), Shenzhen,
adcode 440300, district level. The file was converted from `shenzhen.json` in
the data package of Ma and Kwan (https://github.com/MMHHRR/VLM_restorative-quality).

**Terms.** DataV.GeoAtlas offers these outlines for map display and attaches no open-data licence
to them. They are not an authoritative boundary and should not be reused as one. The MIT licence
of this repository does not cover this file.

**Check.** Both layers were treated as EPSG:4326 for display. 463 of the 465 image locations fall
inside the polygons and the other two lie within 180 m of an edge, so the two layers fit each other
at the scale of the map. Containment alone does not establish their original datum.
