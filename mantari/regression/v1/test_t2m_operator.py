import xarray as xr

ds = xr.open_dataset(
    "experiments/20260811/00/hrrrcast_m00_f01.nc"
)

assert "T2M" in ds

field = ds["T2M"].values

assert field.shape == (
    1,
    1,
    267,
    247,
) or field.shape[-2:] == (267, 247)

print("PASS T2M operator")

