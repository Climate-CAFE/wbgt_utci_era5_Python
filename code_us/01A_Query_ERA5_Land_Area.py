# Created by: Jinjie Liu
# Date Created: 07/10/2025
# Version Number: v1
# Date Modified: 08/11/2025

# Overview:
#   This code is to read in the US state boundaries and save the geographic
#   extent that should be queried from ERA5. 


import geopandas as gpd
import os
import pygris
import requests
import zipfile
import io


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


################################## User-Define Parameters ##################################
# Set directory. Establishing this at the start of the script is useful in case
# future adjustments are made to the path. There are subdirectories within this
# directory for reading in US state boundaries and for outputting
# the ERA5 rasters queried in this script. 
#

destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\census_data\\"  # Specify where you want to save the extracted files
#destination_dir = "YOUR LOCAL PATH"

# Download and extract shapefile
download_url = "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip"  # Replace with the actual URL
download_and_extract_census_data(download_url, destination_dir)


################################## Identify Extent for Download ################################
# LOAD Shapefile. This involves a US application for the Northeast US. One way to 
# download it is to use PYGRIS. But it will not give you the "REGION" column. The 
# other way is to download from the web and extract zip file and then read in the 
# existing shapefile. This way will give you the "REGION" column. 

shapefile_cut = gpd.read_file(os.path.join(destination_dir, "tl_2020_us_state.shp"))
#shapefile_cut = pygris.states(cache = True, year = 2020)

# We read in the boundaries here to establish the geographic
# extent that should be queried from ERA5. We subset to Northeast region
#
shapefile_cut = shapefile_cut.loc[shapefile_cut['REGION'] == '1']

# Assess bounding box. The bounding box represents the coordinates of the 
# extent of the shapefile, and will be used to specify the area we would like
# to query from Copernicus Climate Data Store. The API will allow any bounding 
# parameters; however, values that deviate from the original model grid scale
# will be interpolated onto a new grid. Therefore, it’s recommended that for 
# ERA5-Land (which is 0.1˚ resolution) the bounding coordinates be divisible by 
# 0.1 (e.g., 49.5˚N, -66.8˚E, etc.), and that coordinates for ERA5 be divisible
# by 0.25 (e.g., 49.25˚N, -66.75˚E, etc.)

input_bbox = shapefile_cut.total_bounds

# Add a small buffer around the bounding box to ensure the whole region 
# is queried, and round the parameters to a 0.1 resolution. A 0.1 resolution
# is applied because the resolution of netCDF ERA5 data is .25x.25
# https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference

input_bbox[0] = round(round(input_bbox[0], 1) - 0.1, 1)
input_bbox[1] = round(round(input_bbox[1], 1) - 0.1, 1)
input_bbox[2] = round(round(input_bbox[2], 1) + 0.1, 1)
input_bbox[3] = round(round(input_bbox[3], 1) + 0.1, 1)

# The ERA5 area query requires the area to be formatted specifically as below,
# as a list of ymax, xmin, ymin, xmax. 
query_area = [input_bbox[3], input_bbox[0], input_bbox[1], input_bbox[2]]

# save the geographic extent that should be queried from ERA5. 
with open(os.path.join(destination_dir, "query_area.txt"), "w") as file:
    for item in query_area:
        file.write(str(item) + "\n")