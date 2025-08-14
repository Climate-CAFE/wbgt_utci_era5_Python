# Created by: Jinjie Liu
# Date Created: 07/11/2025
# Version Number: v1
# Date Modified: 08/12/2025

# Overview:
#     This code uses downloaded data from script 01B ERA5-Land data, 
#     downloaded FDIR from ERA5 (25km) from script 02A and 
#     static inputs (urbanicity, lat/lon rasters) to estimate two metrics of
#     heat exposure - wet bulb globe temperature (WBGT) and universal
#     thermal climate index (UTCI). 
#
#     These estimations involve a series of intermediary steps to prepare ERA5
#     raw data to be in the correct units, time scale, and to prepare additional
#     measures based on ERA5 inputs. The different steps are described in brief
#     below:
#
#         Resample ERA5 FDIR
#         Solar ERA5 Disaggregation and Unit Conversion
#         Estimation of cosine of zenith of solar angle
#         Calculation of mean radiant temperature (and differential from air temp)
#         Estimation of vapor pressure and relative humidity
#         Estimation of wind speed
#         Application of intermediates to UTCI and WBGT calculation
#
#   These steps are all conducted using the heatmetrics package available on 
#   TestPyPI (https://test.pypi.org/project/heatmetrics-python/0.0.31/)
#
#   The reference notes are below:
#
#   When using this package, please cite the accompanying paper:
#       - Spangler, K.R., S. Liang, G.A. Wellenius. "Wet-Bulb Globe Temperature, 
#         Universal Thermal Climate Index, and Other Heat Metrics for US 
#         Counties, 2000-2020." Scientific Data (2022).
#   Additionally, when using data derived with the wbgt() function or any 
#   functions on which wbgt() relies, please also cite the paper published by 
#   the original algorithm writer:
#       - Liljegren, J. C., Carhart, R. A., Lawday, P., Tschopp, S. & Sharp, R. 
#         Modeling the Wet Bulb Globe Temperature Using Standard Meteorological 
#         Measurements. J. Occup. Environ. Hyg. 5, 645-655 (2008). 
#         https://doi.org/10.1080/15459620802310770
#   When using data derived with the utci() function or any functions on which 
#   utci() relies, please also cite the following papers:
#       - C. Brimicombe, C. Di Napoli, T. Quintino, F. Pappenberger, R. 
#         Cornforth, and H.L. Cloke. "Thermofeel: A python thermal comfort 
#         indices library." SoftwareX (2022). 
#         https://doi.org/10.1016/j.softx.2022.101005
#       - Di Napoli, C., Hogan, R.J. & Pappenberger, F. Mean radiant temperature 
#         from global-scale numerical weather prediction models. Int J 
#         Biometeorol 64, 1233–1245 (2020). 
#         https://doi.org/10.1007/s00484-020-01900-5


########################### Install / Load Packages / Prep Directories ###############################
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
import heatmetrics_python
from heatmetrics_python import calc_cza_int
from heatmetrics_python import Tmrt
from heatmetrics_python import utci
from heatmetrics_python import wbgt
import itertools
import re
from collections import OrderedDict
import pandas as pd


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

####################################### User-Defined Parameters ####################################
# Set up directories to read in and output data
# 
era_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\ERA5_Hourly\\ERA5_Out_Parallel_2\\"     # ERA5-Land Rasters
       # Should be where all ERA5-Land were downloaded
era_25_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\ERA5_25km\\ERA5_Hourly\\ERA5_Out\\" # Should be where ERA5 (FDIR) was downloaded
era_interdir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\InterDir\\"        # Where static urbanicity/lat/lon were output
                                        # AND where ERA5 UTCI and WBGT outputs will be saved

# Set years to process 
#
minyear = 2000
maxyear = 2001

destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\census_data\\"  # Specify where you want to save the extracted files
#destination_dir = "YOUR LOCAL PATH"

# Download and extract shapefile
download_url = "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip"  # Replace with the actual URL
download_and_extract_census_data(download_url, destination_dir)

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

# Source functions from heatmetrics package:
#
# See https://github.com/Climate-CAFE/heatmetrics_python for instructions on
# installation and usage.

# Reference: K.R. Spangler, S. Liang, and G.A. Wellenius. "Wet-Bulb Globe 
# Temperature, Universal Thermal Climate Index, and Other Heat Metrics for US 
# Counties, 2000-2020." Scientific Data (2022). doi: 10.1038/s41597-022-01405-3
# Set series of year_months to index files and bring in one month at a time 
# for processing
#
# Set series of year_months to index files and bring in one month at a time 
# for processing
#
years = list(range(minyear, maxyear + 1))
months = [f"{i:02d}" for i in range(1, 13)]  # format months as two digits
year_months = [f"{year}_{month}" for year, month in itertools.product(years, months)]
year_months.sort()  # sorts the list in place

# Add one month in advance as the time transformation for disaggregation of 
# cumulative daily measures and time zone conversion may require added dates
#
year_months = [f"{minyear - 1}_12"] + year_months

# Assess input from vector list based on batch input
#
# The argument "b" will index against a list running from 2000_01 to 2020_12 to 
# indicate what month/year of data (for all variables) should be processed.
# If you are processing a small area, or short time series, modifying the script
# to run without required indexing may be useful. This can be done by removing 
# these lines and separately noting the rasters which should be read in for
# processing. A loop could be used with similar syntax, but would be very
# time consuming.

b = 1
year_pre = year_months[b - 1]
year_month = year_months[b]
year_post = year_months[b + 1]

# If year_pre is empty,

# Build query subset
#
years = year_pre+'|'+year_month+'|'+year_post

################################## Derivation of ERA5 Intermediates ###############################

# INITIAL SETUP 
# Set up ERA5 files
#
era_files = glob.glob(os.path.join(era_dir, '*.nc'))

# Read in for subset year month specified from batch input
#
era_files = [f for f in era_files if re.search(years, f)]

# Read in files for the year month specified from batch
#
era5_rast = xarray.open_mfdataset(era_files, combine='by_coords')

# For at least one date (3/31/2001), the downloaded ERA5 data includes
# duplicate layers. This causes errors in the code, so to address this
# we will restrict to unique layers. We can do this based on the layer names
#
# Get layer names
#
layer_names = era5_rast.coords['valid_time'].values

# Identify unique names
#
seen = set()
unique_mask = [not (name in seen or seen.add(name)) for name in layer_names]
# Subset the raster
#
# Get the unique layer names based on the mask
unique_layer_names = [name for name, keep in zip(layer_names, unique_mask) if keep]

# Select only those layers from the dataset
era5_rast = era5_rast.sel(valid_time = unique_layer_names)

# Build parameters of hours before and after input year
#
year_pre_fix = year_pre[0:4]+"-"+year_pre[5:7]
year_post_fix = year_post[0:4]+"-"+year_post[5:7]

times_in_month_pre = era5_rast.valid_time.sel(valid_time=era5_rast.valid_time.dt.strftime("%Y-%m") == year_pre_fix)
if times_in_month_pre.size > 0:
    rpre = times_in_month_pre.max()
else:
    rpre = -numpy.inf

times_in_month_post = era5_rast.valid_time.sel(valid_time=era5_rast.valid_time.dt.strftime("%Y-%m") == year_post_fix)
if times_in_month_post.size > 0:
    rpost = times_in_month_post.min()
else:
    rpost = numpy.inf

# Subset to maintain last hour of previous month and first of the next month
#
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast = era5_rast.where((era5_rast.valid_time >= pd.to_datetime(rpre.values)) & (era5_rast.valid_time <= pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast = era5_rast.where(era5_rast.valid_time >= pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast = era5_rast.where(era5_rast.valid_time <= pd.to_datetime(rpost.values), drop=True)

# Confirm all variables are available:
#    
# Extract the time coordinate as datetime64
time_vals = pd.to_datetime(era5_rast.valid_time.values)

# Extract MM-DD from each timestamp
month_day = time_vals.strftime("%m-%d")

# Count occurrences
count_by_mmdd = pd.Series(month_day).value_counts().sort_index()

print(count_by_mmdd)

for var_name, da in era5_rast.data_vars.items():
    print(f"{var_name}: shape = {da.shape}, size = {da.size}")

# The data from ERA5 if the previous call was effective should include the names
# below:
#
# d2m - 2-meter dew point temperature
# sp - surface pressure
# ssr - surface_net_solar_radiation
# ssrd - surface_solar_radiation_downwards
# str - surface_net_thermal_radiation
# strd - surface_thermal_radiation_downwards
# t2m - 2-meter air temperature
# u10 - 10m_u_component_of_wind
# v10 - 10m_v_component_of_wind

######################################### Resample 25km FDIR ######################################

# FDIR is required for the UTCI and WBGT algorithms. This is only available in 
# the 25km ERA5 product (as total_sky_direct_solar_radiation_at_surface).
# To use with other inputs at 9km resolution, we resample the raw data to the 
# ERA5-Land (9km) resolution
#
# List ERA 25km rasters
#
era_25_files = glob.glob(os.path.join(era_25_dir, '*.nc'))

# Read in for subset year month specified from batch input
#
era_25_files = [f for f in era_25_files if re.search(year_month, f)]

# Read in files for the year month specified from batch
#
fdir_25km = xarray.open_mfdataset(era_25_files, combine='by_coords')

# Subset to those two time steps
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    fdir_25km = fdir_25km.where((fdir_25km.valid_time >= pd.to_datetime(rpre.values)) & (fdir_25km.valid_time <= pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    fdir_25km = fdir_25km.where(fdir_25km.valid_time >= pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    fdir_25km = fdir_25km.where(fdir_25km.valid_time <= pd.to_datetime(rpost.values), drop=True)

# Resample to era5 temp using nearest neighbor. This is in line with Spangler 
# et al. 
#
# "We also obtained total sky direct solar radiation at surface from ERA528,29, 
# the reanalysis from which ERA5-Land is derived. We interpolated this from the 
# 0.25-degree ERA5 grid to the 0.1-degree ERA5-Land grid using nearest-neighbor 
# interpolation, following the approach of Yan et al.30."
#
# Yan, Y., Xu, Y. & Yue, S. A high-spatial-resolution dataset of human thermal 
# stress indices over South and East Asia. Scientific data 8, 229, 
# https://doi.org/10.1038/s41597-021-01010-w (2021).
#
era5_rast.rio.write_crs("WGS 84", inplace=True)
fdir_25km.rio.write_crs("WGS 84", inplace=True)
fdir_25km_proj = fdir_25km.rio.reproject(era5_rast.rio.crs)
fdir_25km_resamp = fdir_25km_proj.rio.reproject_match(era5_rast, resampling=Resampling.nearest)

# We want FDIR in Watts, so we convert from the hourly to seconds by dividing
# by 3600 (60 minutes x 60 seconds)
#
fdir_25km_resamp_W = fdir_25km_resamp / 3600

############################################ Solar Estimates ###################################

# Several solar data elements are needed to get mean radian temperature (Tmrt), 
# which is required for UTCI. Solar estimates are also taken as inputs for 
# WBGT. These functions require transformed solar estimates 
#
# The solar data is cumulative over time, so we need to refit to get the hourly
# estimates. We will loop through all days included in the data and subtract the
# previous hour's estimate from the 'current' hours. 
# For the Tmrt function, we also want to convert from Joules/m2
# to Watts. That is also done here after converting to hourly measures, by
# dividing the input by 3600 (60 mins x 60 sec)
#
# Get solar rasters
#
era5_rast_ssrd_in = era5_rast["ssrd"]
era5_rast_ssr_in = era5_rast["ssr"]
era5_rast_strd_in = era5_rast["strd"]
era5_rast_str_in = era5_rast["str"]

# Set up rasters for output (initialized separately due to required iteration
# through previous measures)
#
era5_rast_ssrd_W = era5_rast_ssrd_in
era5_rast_ssr_W = era5_rast_ssr_in
era5_rast_strd_W = era5_rast_strd_in
era5_rast_str_W = era5_rast_str_in

# Extract raster times into list
#
times_rast = era5_rast_ssrd_in['valid_time'].values

# Isolate unique times
#
dates_rast = sorted(set(pd.to_datetime(times_rast).normalize().date))[1:-1]
hours_rast = list(range(1, 25))
hours_rast = [f"{h:02d}" for h in hours_rast]

# For each hour in each day, loop through and recalculate solar estimate
#
for date_in in dates_rast:
  
    # Track progress
    print(date_in, "\n")
  
    # Extract index aligning with dates
    # 1. Convert time coordinate to strings to search for the date
    time_strings = era5_rast_ssrd_in.valid_time.dt.strftime("%Y-%m-%d").values

    # 2. Find indices matching the date string
    index_date = numpy.where(time_strings == date_in.strftime("%Y-%m-%d"))[0]

    # 3. Build final index array (include the hour before + first 24 matches)
    if len(index_date) > 0:
        min_idx = index_date[0]
        index_date = numpy.concatenate([[min_idx - 1], index_date[:24]])
    else:
        raise ValueError(f"No time values match date {date_in}")
    
    # Subset rasters to date specified for assessing hourly solar values
    # 4. Use `.isel()` to subset by index
    era5_rast_ssrd_date = era5_rast_ssrd_in.isel(valid_time=index_date)
    era5_rast_ssr_date  = era5_rast_ssr_in.isel(valid_time=index_date)
    era5_rast_strd_date = era5_rast_strd_in.isel(valid_time=index_date)
    era5_rast_st_date   = era5_rast_str_in.isel(valid_time=index_date)

    # Initialize rasters to update
    era5_rast_ssrd_date2 = era5_rast_ssrd_date
    era5_rast_ssr_date2 = era5_rast_ssr_date
    era5_rast_strd_date2 = era5_rast_strd_date
    era5_rast_st_date2 = era5_rast_st_date

    # Loop through times and revise to be subtract previous hour
    #
    for time_index in list(range(1, 25)):
        # Track progress
        print(time_index, "\n")

        # For 1:00AM, no subtraction is needed. Just divide and move on
        #
        if time_index == 2:
            era5_rast_ssrd_out = era5_rast_ssrd_date.isel(valid_time=time_index)/3600
            era5_rast_ssr_out = era5_rast_ssr_date.isel(valid_time=time_index)/3600
            era5_rast_strd_out = era5_rast_strd_date.isel(valid_time=time_index)/3600
            era5_rast_st_out = era5_rast_st_date.isel(valid_time=time_index)/3600
        else:
            # placeholder logic: e.g. subtract previous step (like `- era5_rast_ssrd_date[time_index - 1]`)
            # Calculate hourly solar radiation by subtracting the past hour from each
            # estimate and then convert to Watts by dividing by 3600 (60 mins x 60 sec)
            #
            era5_rast_ssrd_out = (
                era5_rast_ssrd_date.isel(valid_time=time_index)
                - era5_rast_ssrd_date.isel(valid_time=time_index - 1)
                ) / 3600
            era5_rast_ssr_out = (
                era5_rast_ssr_date.isel(valid_time=time_index)
                - era5_rast_ssr_date.isel(valid_time=time_index - 1)
                ) / 3600
            era5_rast_strd_out = (
                era5_rast_strd_date.isel(valid_time=time_index)
                - era5_rast_strd_date.isel(valid_time=time_index - 1)
                ) / 3600
            era5_rast_st_out = (
                era5_rast_st_date.isel(valid_time=time_index)
                - era5_rast_st_date.isel(valid_time=time_index - 1)
                ) / 3600

        # Assign the result back
        # Add to raster, We save results to a new layer because the above code relies 
        # on evaluating against the past solar estimates in their native format
        #
        era5_rast_ssrd_date2[dict(valid_time=time_index)] = era5_rast_ssrd_out
        era5_rast_ssr_date2[dict(valid_time=time_index)]  = era5_rast_ssr_out
        era5_rast_strd_date2[dict(valid_time=time_index)] = era5_rast_strd_out
        era5_rast_st_date2[dict(valid_time=time_index)]   = era5_rast_st_out

    # Write to updated raster output. We have to overwrite on a new raster because
    #
    era5_rast_ssrd_W[dict(valid_time=index_date[1:25])] = era5_rast_ssrd_date2.isel(valid_time=slice(1, 25))
    era5_rast_ssr_W[dict(valid_time=index_date[1:25])] = era5_rast_ssr_date2.isel(valid_time=slice(1, 25))
    era5_rast_strd_W[dict(valid_time=index_date[1:25])] = era5_rast_strd_date2.isel(valid_time=slice(1, 25))
    era5_rast_str_W[dict(valid_time=index_date[1:25])] = era5_rast_st_date2.isel(valid_time=slice(1, 25))


# Remove first and last layer
#
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast_ssrd_W = era5_rast_ssrd_W.where((era5_rast_ssrd_W.valid_time > pd.to_datetime(rpre.values)) & (era5_rast_ssrd_W.valid_time < pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast_ssrd_W = era5_rast_ssrd_W.where(era5_rast_ssrd_W.valid_time > pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast_ssrd_W = era5_rast_ssrd_W.where(era5_rast_ssrd_W.valid_time < pd.to_datetime(rpost.values), drop=True)
    
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast_ssr_W = era5_rast_ssr_W.where((era5_rast_ssr_W.valid_time > pd.to_datetime(rpre.values)) & (era5_rast_ssr_W.valid_time < pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast_ssr_W = era5_rast_ssr_W.where(era5_rast_ssr_W.valid_time > pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast_ssr_W = era5_rast_ssr_W.where(era5_rast_ssr_W.valid_time < pd.to_datetime(rpost.values), drop=True)
    
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast_strd_W = era5_rast_strd_W.where((era5_rast_strd_W.valid_time > pd.to_datetime(rpre.values)) & (era5_rast_strd_W.valid_time < pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast_strd_W = era5_rast_strd_W.where(era5_rast_strd_W.valid_time > pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast_strd_W = era5_rast_strd_W.where(era5_rast_strd_W.valid_time < pd.to_datetime(rpost.values), drop=True)
    
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast_str_W = era5_rast_str_W.where((era5_rast_str_W.valid_time > pd.to_datetime(rpre.values)) & (era5_rast_str_W.valid_time < pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast_str_W = era5_rast_str_W.where(era5_rast_str_W.valid_time > pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast_str_W = era5_rast_str_W.where(era5_rast_str_W.valid_time < pd.to_datetime(rpost.values), drop=True)

# We only need added bounds, redefine time bounds for rest of processing
#
if rpre !=  -numpy.inf and rpost != numpy.inf:  
    era5_rast = era5_rast.where((era5_rast.valid_time > pd.to_datetime(rpre.values)) & (era5_rast.valid_time < pd.to_datetime(rpost.values)), drop=True)
if rpre !=  -numpy.inf and rpost == numpy.inf:  
    era5_rast = era5_rast.where(era5_rast.valid_time > pd.to_datetime(rpre.values), drop=True)
if rpre ==  -numpy.inf and rpost != numpy.inf:  
    era5_rast = era5_rast.where(era5_rast.valid_time < pd.to_datetime(rpost.values), drop=True)

# Subset to a single varibale. We will use this as a 'template' raster since
# it will have the time dimension, number of layers, and extent that is repeated
# across inputs
#
era5_rast_t2m = era5_rast["t2m"]

########################################### Estimate CZA ############################################

# To estimate UTCI, we need to get mean radiant temperature (Tmrt). To get to
# Tmrt, we need to get CZA - the cosine of the zenith angle of the sun
#     (see calc_cza_int function for details)
# Inputs required: lat, lon, time (inc. hours)

# We will loop through layers to grab the year/month/day/hour/lat/lon
# and get the CZA for future use
#
# Get number of layers along the time or relevant dimension
n_layers = era5_rast_t2m.sizes["valid_time"]  # or "valid_time" or "band", depending on your data
# Create empty list of same length
output_list = [None] * n_layers

for i in range(n_layers):
    # Trace progress
    print(i)

    # Set up initial raster for time and number of layers
    r_i = era5_rast_t2m.isel(valid_time=i)
    # Get the datetime value at index i
    time_string = era5_rast_t2m.valid_time.values[i]  # returns a numpy.datetime64 object
    # Convert to pandas.Timestamp to easily extract components
    timestamp = pd.to_datetime(time_string)

    # Extract components
    y = int(timestamp.year)
    m = int(timestamp.month)  # two-digit string
    d = int(timestamp.day)   # two-digit string
    # For 00:00, h is being dropped. Add based on timestring lenght
    h = int(timestamp.hour) if len(str(timestamp)) >= 15 else int(0)  # handles missing hour
    
    # Get values of raster and identify non-NA areas
    #
    # 1. Extract values
    vals = r_i.values  # shape: (lat, lon)

    # 2. Identify non-NaN pixels
    valid_mask = ~numpy.isnan(vals)
    valid_idx = numpy.argwhere(valid_mask)

    if valid_idx.size == 0:
        # Skip empty time slices
        output_list[i] = r_i.copy(data=numpy.full_like(vals, numpy.nan))
        continue

    # 3. Get lat/lon values and meshgrid
    lat_vals = r_i["latitude"].values
    lon_vals = r_i["longitude"].values
    lat_grid, lon_grid = numpy.meshgrid(lat_vals, lon_vals, indexing='ij')

    # Get valid lat/lon coordinates
    lat_valid = lat_grid[valid_mask]
    lon_valid = lon_grid[valid_mask]

    # Along all cells set as NA, then full with CZA estimation outputs
    result_valid = list()
    for lat, lon in zip(lat_valid, lon_valid):
        cell_value = calc_cza_int.calc_cza_int(lat=lat, lon=lon, y=y, mon=m, d=d, hr=h)
        result_valid.append(cell_value)

    result_valid = numpy.array(result_valid)
    
    # 5. Fill back into result array
    result_vals = numpy.full_like(vals, numpy.nan)
    result_vals[valid_mask] = result_valid

    # 6. Create new DataArray and add time dim back
    r_i_updated = xarray.DataArray(
        result_vals[numpy.newaxis, :, :],  # add time dimension back
        dims=("valid_time", "latitude", "longitude"),
        coords={
            "valid_time": r_i.valid_time.values,
            "latitude": r_i["latitude"],
            "longitude": r_i["longitude"]
        },
        name=r_i.name
    )

    # 7. Store in list
    # List all CZA outputs for all layers
    output_list[i] = r_i_updated
    
# Stack all layers into one DataArray along the time dimension
output_cza_int = xarray.concat([da.squeeze(dim="valid_time") for da in output_list], dim="valid_time")

#################################### Save/Read in as Transition ####################################

era5_rast_ssrd_W.to_netcdf(os.path.join(era_interdir, "era5_rast_ssrd_W.nc"))
era5_rast_ssr_W.to_netcdf(os.path.join(era_interdir, "era5_rast_ssr_W.nc"))
era5_rast_strd_W.to_netcdf(os.path.join(era_interdir, "era5_rast_strd_W.nc"))
era5_rast_str_W.to_netcdf(os.path.join(era_interdir, "era5_rast_str_W.nc"))
output_cza_int.to_netcdf(os.path.join(era_interdir, "output_list.nc"))
fdir_25km_resamp_W.to_netcdf(os.path.join(era_interdir, "fdir_25km_resamp_W.nc"))
era5_rast.to_netcdf(os.path.join(era_interdir, "era5_rast.nc"))

era5_rast_ssrd_W = xarray.open_dataarray(os.path.join(era_interdir, "era5_rast_ssrd_W.nc"))
era5_rast_ssr_W = xarray.open_dataarray(os.path.join(era_interdir, "era5_rast_ssr_W.nc"))
era5_rast_strd_W = xarray.open_dataarray(os.path.join(era_interdir, "era5_rast_strd_W.nc"))
era5_rast_str_W = xarray.open_dataarray(os.path.join(era_interdir, "era5_rast_str_W.nc"))
output_cza_int = xarray.open_dataarray(os.path.join(era_interdir, "output_list.nc"))
fdir_25km_resamp_W = xarray.open_dataarray(os.path.join(era_interdir, "fdir_25km_resamp_W.nc"))
fdir_25km_resamp_W = fdir_25km_resamp_W.rename({'x': 'longitude', 'y': 'latitude'})
era5_rast = xarray.open_dataset(os.path.join(era_interdir, "era5_rast.nc"))
era5_rast_t2m = era5_rast["t2m"]

########################################## Mean radiant temp ###########################################

# "To calculate the mean radiant temperature following the approach
# used by Di Napoli (2020), https://doi.org/10.1007/s00484-020-01900-5"
# Tmrt function
#
# NOTE: ERROR WAS COMING THROUGH FROM Tmrt.R function - to correct I swapped
# the ifelse function for terra::if_el. It seems to have made the issue resolve.
# Mean radiant temperature takes in six different input rasters
#
Tmrt_out = xarray.apply_ufunc(
    Tmrt.Tmrt,
    era5_rast_ssrd_W, era5_rast_ssr_W, fdir_25km_resamp_W, era5_rast_strd_W, era5_rast_str_W, output_cza_int,
    vectorize=True,                             # enable broadcasting over all dims
    dask="parallelized",                        # optional, if using Dask-backed arrays
)

Tmrt_out = Tmrt_out.assign_coords(valid_time=era5_rast_t2m.valid_time)

# We want to estimate the difference between radiant temperature and air temp
# for UTCI. This is Tmrt minus ambient temp (t2m). 
#
DTmrt = Tmrt_out - era5_rast_t2m

########################################### Vapor pressures ##########################################

# We need vapor pressure inputs for UTCI!
# e = vapor pressure 
# Source: Lawrence, M. G. The relationship between relative humidity and the 
# dewpoint temperature in moist air - A simple conversion and applications. 
# B. Am. Meteorol. Soc. 86, 225–233, https://doi.org/10.1175/Bams-86-2-225 (2005).
#
# 2-meter dew point temperature is needed in Celsius - convert from Kelvin
#
era5_rast_d2m = era5_rast["d2m"]
era5_rast_d2m_C = era5_rast_d2m - 273.15

# Estimate vapor pressure
#
def compute_vapor_pressure(d2m_celsius):
    return 610.94 * numpy.exp((17.625 * d2m_celsius) / (243.04 + d2m_celsius))

e = compute_vapor_pressure(era5_rast_d2m_C)

# 2-meter air temperature is also needed in Celsius - convert from Kelvin
#
era5_rast_t2m_C = era5_rast_t2m - 273.15

# es = saturation pressure 
# Source: Lawrence, M. G. The relationship between relative humidity and the dewpoint temperature in moist air - A simple conversion and applications. B. Am. Meteorol. Soc. 86, 225–233, https://doi.org/10.1175/Bams-86-2-225 (2005).
#
e_s = compute_vapor_pressure(era5_rast_t2m_C)

# Convert both to kilo pascals
#
e = e / 1000
e_s = e_s / 1000

# Estimate relative humidity
#
relhum = 100 * (e / e_s)

############################################ Wind Speed ###########################################

# Get u speed and v speed
#
era5_rast_u10 = era5_rast["u10"]
era5_rast_v10 = era5_rast["v10"]

# To get UTCI, we also need wind speed!
# Following function from Spangler et al., the below will compute ws_init
# as the square root of the sum of the u and v components squared
#
u2 = era5_rast_u10 ** 2
v2 = era5_rast_v10 ** 2

# Get sum
#
u2v2 = u2 + v2

# Get wind speed
#
ws_init = numpy.sqrt(u2v2)

############################################## UTCI ##################################################

# UTCI REFERENCE AND SOURCE
# C. Brimicombe, C. Di Napoli, T. Quintino, F. Pappenberger, R. Cornforth, and 
# H.L. Cloke. "Thermofeel: A python thermal comfort indices library." SoftwareX 
# (2022). https://doi.org/10.1016/j.softx.2022.101005
#
# Di Napoli, C., Hogan, R.J. & Pappenberger, F. Mean radiant temperature from 
# global-scale numerical weather prediction models. Int J Biometeorol 64, 
# 1233–1245 (2020). https://doi.org/10.1007/s00484-020-01900-5
#
# To be able to run the utci function across the 5 raster layer inputs, we will
# "Vectorize" the function as below. This vectorization allows for use of the 
# lapp terra function which will apply the function across all cells of a layer
# with the five different inputs

Tair = era5_rast_t2m_C

utci_list = []

# Loop through to apply for all layers
#
for i in range(Tair.shape[0]):
    # Track progress
    print(i)

    Tair_i = Tair.isel(valid_time=i)
    e_i = e.isel(valid_time=i)
    es_i = e_s.isel(valid_time=i)
    ws_i = ws_init.isel(valid_time=i)
    DTmrt_i = DTmrt.isel(valid_time=i)

    # Apply function to layer
    utci_i = xarray.apply_ufunc(
        utci.utci,
        Tair_i, e_i, es_i, ws_i, DTmrt_i,
        input_core_dims=[[], [], [], [], []],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    utci_i = utci_i.expand_dims(valid_time=[Tair.valid_time[i].values])
    # Save layer
    utci_list.append(utci_i)


utci_out = xarray.concat([da.squeeze(dim="valid_time") for da in utci_list], dim="valid_time")
utci_out.name = "utci"
# Re-apply time
utci_out = utci_out.assign_coords(valid_time=Tair.valid_time)

# Ensure CRS is set
utci_out.rio.write_crs(era5_rast_t2m_C.rio.crs, inplace=True)  # or use Tair.rio.crs if known

# Save universal thermal climate index
#
# Save to multi-band GeoTIFF (one band per time slice)
utci_out.rio.to_raster(os.path.join(era_interdir, "utci_final_{}.tif".format(year_month)), overwrite = True)
utci_out.to_netcdf(os.path.join(era_interdir, "utci_final_{}.nc".format(year_month)))
pd.Series(utci_out.valid_time.values).to_csv(os.path.join(era_interdir, "utci_output_times.csv"), index=False)

###################################################### WBGT ################################################

# WET BULB GLOBE REFERENCE AND SOURCE
# Liljegren, J. C., Carhart, R. A., Lawday, P., Tschopp, S. & Sharp, R. Modeling 
# the Wet Bulb Globe Temperature Using Standard Meteorological Measurements. J. 
# Occup. Environ. Hyg. 5, 645-655 (2008). 
# https://doi.org/10.1080/15459620802310770
#
# Get surface pressure
#
era5_rast_pressure = era5_rast["sp"]
era5_rast_pressure = era5_rast_pressure / 100

# Read in urbanicity, lat, and lon rasters (time invariant)
#
nlcd_urban = xarray.open_dataarray(os.path.join(era_interdir, "nlcd_urbanicity.tif"))
nlcd_urban = nlcd_urban.rename({'x': 'longitude', 'y': 'latitude'}).squeeze(dim='band')

era5_lat = xarray.open_dataarray(os.path.join(era_interdir, "era5_lat_rast.tif"))
era5_lat = era5_lat.rename({'x': 'longitude', 'y': 'latitude'}).squeeze(dim='band')

era5_lon = xarray.open_dataarray(os.path.join(era_interdir, "era5_lon_rast.tif"))
era5_lon = era5_lon.rename({'x': 'longitude', 'y': 'latitude'}).squeeze(dim='band')

# Estimate fraction of SSR that is direct
#
frac_dir = xarray.where(
    era5_rast_ssrd_W > 0,
    fdir_25km_resamp_W / era5_rast_ssrd_W,
    0
)

n_layers = era5_rast_t2m.sizes["valid_time"]  # or "valid_time" or "band", depending on your data

wbgt_list = []

# Run loop to account for time and assess WBGT
#
for i in range(n_layers):
  
    # Track N layers
    print("\n****************************{}******************************\n".format(i))
  
    # Get input layer
    r_i = era5_rast_t2m.isel(valid_time=i)
    # Get the datetime value at index i
    time_string = era5_rast_t2m.valid_time.values[i]  # returns a numpy.datetime64 object
    # Convert to pandas.Timestamp to easily extract components
    timestamp = pd.to_datetime(time_string)

    # Extract components
    y = int(timestamp.year)
    m = int(timestamp.month) 
    d = float(timestamp.day) 
    # For 00:00, h is being dropped. Add based on timestring lenghth
    h = int(timestamp.hour) if len(str(timestamp)) >= 15 else int(0)  # handles missing hour

    # Calculate "decimal day"
    h_f = h / 24
    dec_d = d + h_f

    # Get valid indices
    vals = r_i.values  # shape: (lat, lon)
    valid_mask = ~numpy.isnan(vals)
    valid_idx = numpy.argwhere(valid_mask)
  
    if valid_idx.size == 0:
        # Skip empty time slices
        wbgt_list[i] = r_i.copy(data=numpy.full_like(vals, numpy.nan))
        continue

    era5_rast_ssrd_W_i = era5_rast_ssrd_W.isel(valid_time=i)
    output_cza_int_i = output_cza_int.isel(valid_time=i)
    frac_dir_i = frac_dir.isel(valid_time=i)
    era5_rast_pressure_i = era5_rast_pressure.isel(valid_time=i)
    era5_rast_t2m_C_i = era5_rast_t2m_C.isel(valid_time=i)
    relhum_i = relhum.isel(valid_time=i)
    ws_init_i = ws_init.isel(valid_time=i)

    output_cza_int_i.rio.write_crs("WGS 84", inplace=True)
    frac_dir_i.rio.write_crs("WGS 84", inplace=True)

    # Stack all
    rstack = [era5_lat, 
              era5_lon, 
              era5_rast_ssrd_W_i,
              output_cza_int_i,
              frac_dir_i,
              era5_rast_pressure_i,
              era5_rast_t2m_C_i,
              relhum_i,
              ws_init_i,
              nlcd_urban]
    
    ref = era5_rast_t2m
    for j in range(len(rstack)):
        rstack[j] = rstack[j].rio.reproject_match(ref)

    
    wbgt_i = xarray.apply_ufunc(
        wbgt.wbgt,
        y, m, dec_d, rstack[0], rstack[1], rstack[2], rstack[3], rstack[4], rstack[5], 
        rstack[6], rstack[7], rstack[8], 10, -0.052, rstack[9], 
        input_core_dims=[
        [], [], [],                    # y, m, dec_d (scalars)
        [],     # rstack[0]
        [],     # rstack[1]
        [],     # rstack[2]
        [],     # rstack[3]
        [],     # rstack[4]
        [],     # rstack[5]
        [],     # rstack[6]
        [],     # rstack[7]
        [],     # rstack[8]
        [], [],                         # 10, -0.052 (constants)
        []      # rstack[9]
        ],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )

    # Add time dimensions
    wbgt_i = wbgt_i.expand_dims(valid_time=[era5_rast_t2m_C.valid_time[i].values])
    # Save the layer
    wbgt_list.append(wbgt_i)

wbgt_out = xarray.concat([da.squeeze(dim="valid_time") for da in wbgt_list], dim="valid_time")
wbgt_out.name = "wbgt"
# Re-apply time
wbgt_out = wbgt_out.assign_coords(valid_time=era5_rast_t2m_C.valid_time)

# Ensure CRS is set
wbgt_out.rio.write_crs(era5_rast_t2m_C.rio.crs, inplace=True)  # or use Tair.rio.crs if known

# Save wet bulb globe
#
# Save to multi-band GeoTIFF (one band per time slice)
wbgt_out.rio.to_raster(os.path.join(era_interdir, "wbgt_final_{}.tif".format(year_month)), overwrite = True)
wbgt_out.to_netcdf(os.path.join(era_interdir, "wbgt_final_{}.nc".format(year_month)))
pd.Series(wbgt_out.valid_time.values).to_csv(os.path.join(era_interdir, "wbgt_output_times.csv"), index=False)
