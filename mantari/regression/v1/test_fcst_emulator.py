import xarray as xr

ds = xr.open_dataset(
    "experiments/standalone_f01.nc"
)

for field in [
    "T2M",
    "D2M",
    "R2M",
    "PWAT",
]:
    assert field in ds

print("PASS fcst emulator")
