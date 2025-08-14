# Created by: Jinjie Liu
# Date Created: 07/10/2025
# Version Number: v1
# Date Modified: 08/11/2025

# Overview:
#     This code uses downloaded data from script 01B ERA5-Land data, and 
#     National Land Cover Database to get time-invariant (static) inputs for the 
#     wet bulb globe temperature estimation in script 04A. As these are time
#     invariant, they are processed separately since the next script is set up
#     to run separately for each year.
#
#     The measures include ERA5 pixel level average land cover, which is then
#     dichotomoized to urban/nonurban (urban = >33% of pixel is urban land use),
#     and rasterized latitude and longitude for the spatial extent of the process
#
# Install or update packages as needed
#
import geopandas as gpd
import os 
import glob
import xarray
import rioxarray
import shapely
from shapely.geometry import Polygon
import numpy
from osgeo import gdal, ogr
import pygris
import requests
import zipfile
import io
from natsort import natsorted
import rasterio
from rasterio.enums import Resampling


# Function to download and extract shapefile
def download_and_extract_census_data(url, destination_dir):
    """Downloads a zip file from a URL and extracts its contents.

    Args:
        url: The URL of the zip file.
        destination_dir: The directory to extract the files into.
    """
    try:
        response = requests.get(url, stream=True)  # Use stream=True for large files
        response.raise_for_status()  # Raise an exception for bad status codes

        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(destination_dir)

    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")
    except zipfile.BadZipFile:
        print("Error: Downloaded file is not a valid zip file")


# Check package version numbers

if gpd.__version__ < "1.0.1" or xarray.__version__ < "2024.9.0" \
    or rioxarray.__version__ < "0.17.0" or shapely.__version__ < "2.0.6" \
    or numpy.__version__ >= "2.0.0" or gdal.__version__ < "3.9.2":

    print("WARNING: packages are outdated and may result in errors.")

################################# User-Defined Parameters ###############################
# Set up directories to read in and output data
#
era_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\ERA5_Hourly\\ERA5_Out_Parallel_2\\"     # ERA5-Land Rasters
era_interdir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\InterDir\\"           # Intermediate where static rasters output
nlcd_dir = "E:\\NLCD\\"           # Where NLCD data is stored
water_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\JRC_PermWater\\" # Where JRC Permanent water is stored

destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\census_data\\"  # Specify where you want to save the extracted files
#destination_dir = "YOUR LOCAL PATH"

# Download and extract shapefile
download_url = "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip"  # Replace with the actual URL
download_and_extract_census_data(download_url, destination_dir)

############################# Identify Extent for Download #################################
# LOAD Shapefile. This involves a US application for the Northeast US. One way to 
# download it is to use PYGRIS. But it will not give you the "REGION" column. The 
# other way is to download from the web and extract zip file and then read in the 
# existing shapefile. This way will give you the "REGION" column. 

shapefile = gpd.read_file(os.path.join(destination_dir, "tl_2020_us_state.shp"))
#shapefile_cut = pygris.states(cache = True, year = 2020)

# We read in the boundaries here to establish the geographic
# extent that should be queried from ERA5. We subset to Northeast region
#
shapefile = shapefile.loc[shapefile['REGION'] == '1']

#################################### Read in Inputs ####################################
# Set up path for ERA5 files. The time invariant is only based on the resolution
# and lat/lon which are consistent across all times/variables. So we list
# all files but only read in 1
#
era_files = natsorted(glob.glob(os.path.join(era_dir, '*.nc')))

# Read in for subset year month specified from batch input
#
era_files = era_files[0]

# Read in file
#
era5_rast = xarray.open_mfdataset(era_files, decode_coords="all")

# We only need one raster
#
era5_rast = era5_rast.sel(valid_time="2000-01-01 00:00:00")

####################################### Urbanicity #######################################
# For WBGT, we need urbanicity. This comes from NLCD. The NLCD
# can be downloaded from https://www.sciencebase.gov/catalog/item/5dfc2280e4b0b207a9fe8235
# 
# Following the approach of Spangler et al., the 2011 NLCD was used for this
# processing
#
nlcd_files = glob.glob(os.path.join(nlcd_dir, '*.img'))
nlcd = xarray.open_mfdataset(nlcd_files, decode_coords="all")

# Crop NLCD to extent of ERA5 data
#
shape_proj = shapefile.to_crs(nlcd.rio.crs)

# Crop to larger extent so it will overlap with ERA
# The pivot requirements will vary based on the area of your extent. The pivot
# of the NLCD through projection does required a fairly substanital buffer
# to ensure that the overlap is reasonable. We crop NLCD before projecting
# to the CRS of the ERA data because the NLCD data is massive (30m res)
#

extent_plus = shape_proj.total_bounds

extent_plus[0] = extent_plus[0] - 100000 #xmin
extent_plus[2] = extent_plus[2] + 100000 #xmax
extent_plus[1] = extent_plus[1] - 100000 #ymin
extent_plus[3] = extent_plus[3] + 100000 #ymax

nlcd_crop = nlcd.rio.clip_box(minx=extent_plus[0],
                              miny=extent_plus[1],
                              maxx=extent_plus[2],
                              maxy=extent_plus[3])

# Apply restriction based on Keith paper
mask = (nlcd_crop == "Developed, Low Intensity") | (nlcd_crop == "Developed, Medium Intensity") | (nlcd_crop == "Developed, High Intensity")

nlcd_crop_urb = xarray.where(mask, 1, 0, keep_attrs=True)
nlcd_crop_urb.rio.write_crs(nlcd_crop.rio.crs, inplace=True)

# Summarize across ERA grid points
#
era5_rast.rio.write_crs("WGS 84", inplace=True)
nlcd_era = nlcd_crop_urb.rio.reproject(era5_rast.rio.crs)

# Recrop to smaller area
#
era_extent = era5_rast.rio.bounds()

nlcd_crop = nlcd_era.rio.clip_box(minx=era_extent[0],
                              miny=era_extent[1],
                              maxx=era_extent[2],
                              maxy=era_extent[3])


# Aggregate to align
#
nlcd_agg = nlcd_crop.coarsen(x=int(322.8439), y=int(322.8439), boundary='trim').mean()

# Resample to align
#
nlcd_res = nlcd_agg.rio.reproject_match(era5_rast, resampling=Resampling.average)

# Compare geoms
#
def compare_geom(da1, da2, type):
    # Compare CRS
    same_crs = da1.rio.crs == da2.rio.crs

    # Compare transform (affine)
    same_transform = numpy.allclose(da1.rio.transform().to_gdal(), da2.rio.transform().to_gdal())

    # Compare resolution
    same_res = numpy.allclose(da1.rio.resolution(), da2.rio.resolution())
    
    # Compare shape
    if type == 1:
        same_shape = da1.squeeze().to_dataarray().shape == da2.to_dataarray().shape
    else:
        same_shape = da1.shape == da2.to_dataarray().shape

    # Compare bounds
    same_bounds = numpy.allclose(da1.rio.bounds(), da2.rio.bounds())

    print("CRS match:       ", same_crs)
    print("Transform match: ", same_transform)
    print("Resolution match:", same_res)
    print("Shape match:     ", same_shape)
    print("Bounds match:    ", same_bounds)

    return all([same_crs, same_transform, same_res, same_shape, same_bounds])

print("Geometries equivalent?", compare_geom(nlcd_res, era5_rast, 1))

# Make it yes no urban
#
nlcd_urban = xarray.where(nlcd_res > 0.333, 1, 0, keep_attrs=True)
nlcd_urban.rio.write_crs(nlcd_res.rio.crs, inplace=True)

# Save study area urbanicity (this can be applied for all layers)
#
nlcd_urban.squeeze().rio.to_raster(os.path.join(era_interdir, "nlcd_urbanicity.tif"), overwrite = True)

######################################### Permanent Water #######################################
# For county aggregation, we want to exclude grids that are >50% comprised of 
# water (ie: lakes). This comes the Joint Research Centre Data Catalogue and
# can be downloaded from https://data.jrc.ec.europa.eu/dataset/jrc-floods-floodmapgl_permwb-tif#dataaccess
# 
# Following the approach of Spangler et al., the 2011 NLCD was used for this
# processing
#
jrc_perm = rioxarray.open_rasterio(os.path.join(water_dir, "floodMapGL_permWB.tif"))

# Crop NLCD to extent of ERA5 data
#
shape_proj = shapefile.to_crs(jrc_perm.rio.crs)

# Crop to larger extent so it will overlap with ERA
# The pivot requirements will vary based on the area of your extent. The pivot
# of the NLCD through projection does required a fairly substanital buffer
# to ensure that the overlap is reasonable. We crop NLCD before projecting
# to the CRS of the ERA data because the NLCD data is massive (30m res)
#
extent_plus = shape_proj.total_bounds

extent_plus[0] = extent_plus[0] - 1 #xmin
extent_plus[2] = extent_plus[2] + 1 #xmax
extent_plus[1] = extent_plus[1] - 1 #ymin
extent_plus[3] = extent_plus[3] + 1 #ymax

water_crop = jrc_perm.rio.clip_box(minx=extent_plus[0],
                                   miny=extent_plus[1],
                                   maxx=extent_plus[2],
                                   maxy=extent_plus[3])

# Project
#
water_era = water_crop.rio.reproject(era5_rast.rio.crs)

# Recrop to smaller area
#
era_extent = era5_rast.rio.bounds()

water_era = water_era.rio.clip_box(minx=era_extent[0],
                                   miny=era_extent[1],
                                   maxx=era_extent[2],
                                   maxy=era_extent[3])

# Aggregate to align
#
water_era_agg = water_era.rio.reproject(
    dst_crs=water_era.rio.crs, 
    resolution=(abs(water_era.rio.resolution()[0]) / 12, abs(water_era.rio.resolution()[1]) / 12), 
    resampling=Resampling.nearest
)

# Resample to align
#
water_res = water_era_agg.rio.reproject_match(era5_rast, resampling=Resampling.bilinear)
print("Geometries equivalent?", compare_geom(water_res, era5_rast, 2))

# Make it yes no urban
#
water_sum = xarray.where(water_res > 0.5, 1, 0, keep_attrs=True)
water_sum.rio.write_crs(water_res.rio.crs, inplace=True)

# Save study area urbanicity (this can be applied for all layers)
#
water_sum.rio.to_raster(os.path.join(era_interdir, "jrc_perm_era5.tif"), overwrite = True)

############################################# Lat/Lon #############################################
# Create raster with latitude and longitude that can be repeated for all layers
# and used in WBGT function
#
# Get raster template (grid cells where lon and lat will be estimated)

# Load raster (assuming it's a single-band GeoTIFF)
r_i = rioxarray.open_rasterio(era_files, masked=True) 
r_i = r_i.sel(valid_time="2000-01-01 00:00:00")

# Isolate rasters where there is some data
#
# Get mask of valid (non-NaN) values
valid_mask = ~numpy.isnan(r_i)

# Get coordinate grids
lon2d, lat2d = numpy.meshgrid(r_i.x, r_i.y)

# Extract coordinates and add whether ID is valid (not NA) to coordinate data
#
# Mask lat/lon with the valid_mask
result_lat = numpy.where(valid_mask, lat2d, numpy.nan)
result_lon = numpy.where(valid_mask, lon2d, numpy.nan)

# Make lat and lon x and y from coords for valid IDs
#
# Create DataArrays
output_lat = xarray.DataArray(result_lat, coords=r_i.coords, dims=r_i.dims, name="latitude")
output_lon = xarray.DataArray(result_lon, coords=r_i.coords, dims=r_i.dims, name="longitude")

# Assign CRS and export
r_i.rio.write_crs("WGS 84", inplace=True)
output_lat.rio.write_crs(r_i.rio.crs, inplace=True)
output_lon.rio.write_crs(r_i.rio.crs, inplace=True)

# Save study area lat/lon rasters (these can be used across time points)
#
# Save as GeoTIFFs
output_lat.rio.to_raster(os.path.join(era_interdir, "era5_lat_rast.tif"), overwrite = True, compress="LZW")
output_lon.rio.to_raster(os.path.join(era_interdir, "era5_lon_rast.tif"), overwrite = True, compress="LZW")