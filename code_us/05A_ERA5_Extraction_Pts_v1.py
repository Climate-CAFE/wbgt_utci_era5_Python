# Created by: Jinjie Liu
# Date Created: 07/10/2025
# Version Number: v1
# Date Modified: 08/12/2025
# Modifications:
#   Code modified from: https://github.com/Climate-CAFE/era5-daily-heat-aggregation-python
#
# *************************************************************** #
# ~~~~~~~  ERA5 Re-Analysis Raster Aggregation Point      ~~~~~~~ #
# *************************************************************** #
#   Adapted from scripts developed by Keith Spangler, Muskaan Khemani for 
#       processing raster data onto polygon boundaries:
#       https://github.com/Climate-CAFE/population_weighting_raster_data/blob/main/Population_Weighting_Raster_to_Census_Units.R
#
# Overview:
#     Process ERA5 rasters to administrative boundaries. This script is the 
#     first in a two-step raster processing process (following the steps to 
#     create hourly WBGT and UTCI in scripts 1-4). In this script we build
#     a polygon grid that intersects our polygons of interest against the grid
#     of ERA5 WBGT and UTCI inputs. This will be used to calculate area-weighted
#     estimates of heat metrics at the polygon level

# Load required packages
#
# Note need to install the latest version of packages to meet version requirement.
# To install GDAL for Python on Windows, first download binaries of gdal and python
# bindings from https://github.com/cgohlke/geospatial-wheels/releases. Then type:
# pip install C:\Users\liuji\Downloads\GDAL-3.9.2-cp310-cp310-win_amd64.whl, for
# example for GDAL version 3.9.2, python version 3.10, and 64 bits on Windows.

import geopandas as gpd
import os 
import glob
import xarray
import rioxarray
import shapely
from shapely.geometry import Polygon, box
from shapely.validation import make_valid, explain_validity
from shapely.ops import unary_union
import numpy
from osgeo import gdal, ogr
import requests
import zipfile
import io
import pygris
import pandas as pd
from functools import reduce



# S2 is for computing distances, areas, etc. on a SPHERE (using
# geographic coordinates, i.e., lat/lon in decimal-degrees); no need for this
# extra computational processing time if using PROJECTED coordinates,
# since these are already mapped to a flat surface. Here, ERA5 data
# is indeed in geographic coordinates, but the scale of areas we are 
# interested in is very small, and hence the error introduced by 
# ignoring the Earth's curvature over these tiny areas is negligible and
# a reasonable trade off given the dramatic reduction in processing time. Moreover,
# the areas we calculate are not an integral part of the process
# and any error in that step would not materially impact the final output.
# Python GeoPandas package uses Shapely under the hood, which is a library
# for manipulating and analyzing planar not spherical geometric objects.

# Check package version numbers

if gpd.__version__ < "1.0.1" or xarray.__version__ < "2024.9.0" \
    or rioxarray.__version__ < "0.17.0" or shapely.__version__ < "2.0.6" \
    or numpy.__version__ >= "2.0.0" or gdal.__version__ < "3.9.2":

    print("WARNING: packages are outdated and may result in errors.")

######################################### USER-DEFINED FUNCTIONS #####################################

# Create a fishnet grid using GDAL
def make_fishnet(outputGridfn,xmin,xmax,ymin,ymax,rows,cols):
    # Calculate grid parameters
    xmin = float(xmin)
    xmax = float(xmax)
    ymin = float(ymin)
    ymax = float(ymax)
    gridWidth = float((xmax-xmin) / cols)
    gridHeight = float((ymax-ymin) / rows)

    # Start grid cell envelope
    ringXleftOrigin = xmin
    ringXrightOrigin = xmin + gridWidth
    ringYtopOrigin = ymax
    ringYbottomOrigin = ymax-gridHeight

    # Create the output shapefile
    outDriver = ogr.GetDriverByName('ESRI Shapefile')
    if os.path.exists(outputGridfn):
        os.remove(outputGridfn)
    outDataSource = outDriver.CreateDataSource(outputGridfn)
    outLayer = outDataSource.CreateLayer(outputGridfn, geom_type=ogr.wkbPolygon)
    # Add fields to the layer
    featureDefn = outLayer.GetLayerDefn()

    # Create grid cells
    countcols = 0
    while countcols < cols:
        countcols += 1

        # Reset envelope for rows
        ringYtop = ringYtopOrigin
        ringYbottom =ringYbottomOrigin
        countrows = 0

        while countrows < rows:
            countrows += 1
            ring = ogr.Geometry(ogr.wkbLinearRing)
            ring.AddPoint(ringXleftOrigin, ringYtop)
            ring.AddPoint(ringXrightOrigin, ringYtop)
            ring.AddPoint(ringXrightOrigin, ringYbottom)
            ring.AddPoint(ringXleftOrigin, ringYbottom)
            ring.AddPoint(ringXleftOrigin, ringYtop)
            poly = ogr.Geometry(ogr.wkbPolygon)
            poly.AddGeometry(ring)

            # Add new geom to layer
            outFeature = ogr.Feature(featureDefn)
            outFeature.SetGeometry(poly)
            outLayer.CreateFeature(outFeature)
            outFeature = None

            # New envelope for next poly
            ringYtop = ringYtop - gridHeight
            ringYbottom = ringYbottom - gridHeight

        # New envelope for next poly
        ringXleftOrigin = ringXleftOrigin + gridWidth
        ringXrightOrigin = ringXrightOrigin + gridWidth

    # Save and close DataSources
    outDataSource = None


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

######################################### USER-DEFINED PARAMETERS ####################################
# Set up directories to read in and output data

era_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\ERA5_Hourly\\ERA5_Out_Parallel_2\\"     # ERA5-Land Rasters
#era_dir = "YOUR LOCAL PATH TO DOWNLOADED .NC FILES"
points_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\ERA5_Fishnet\\" # Where you will output grid/polygon merge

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

# Query counties in region - we first use the above to set the states we need,
# then download the actual shape here
#
state_fips = shapefile['STATEFP'].tolist()
input_shape = pygris.counties(state=state_fips, year = 2020)

########################################## Develop Grid ###########################################

# Read in ERA5 raster data
#
era_files = glob.glob(os.path.join(era_dir, '*.nc'))

# We just need one variable, as the grid is the same across the board
#
# Filter files with "2m_temperature2000_01" in the filename
filtered_files = [f for f in era_files if "2m_temperature_2000_01" in f]

# Stack all of the hourly files by year

era_stack = xarray.open_mfdataset(filtered_files, combine='by_coords')

# When the file has latitude and longitude coordinates, the grid_mapping parameter is None.
# To assign a CRS (Coordinate Reference System) to the "grid_mapping" attribute of longitude
# and latitude data, you typically need to specify the CRS code, usually using the EPSG code 
# for "WGS84" (EPSG:4326), within the relevant metadata associated with your data, often using
# a "crs" variable that references the grid_mapping attribute in your data format (like NetCDF) 
# according to CF conventions; essentially, you're telling the system that your longitude and 
# latitude values are based on the WGS84 standard. 

era_stack.rio.write_crs("WGS 84", inplace=True)

############################### CREATE A FISHNET GRID OF THE RASTER EXTENT #########################
#
# Here, we are making a shapefile that is a fishnet grid of the raster extent.
# It will essentially be a polygon of lines surrounding each ERA5 cell.
#
# Reference/credit: https://gis.stackexchange.com/a/243585

era_extent = era_stack.rio.bounds()

xmin = era_extent[0]
xmax = era_extent[2]
ymin = era_extent[1]
ymax = era_extent[3]

height = era_stack.rio.height
width = era_stack.rio.width

era_coords = [(xmin, ymin), (xmin, ymax), (xmax, ymax), (xmax, ymin), (xmin, ymin)]
era_polygon = Polygon(era_coords)

# Create fishnet of the ERA5 polygon. This takes some time.
# And write fishnet to output for use in later scripts at the same time.

make_fishnet(os.path.join(points_dir, 'era_fishnet.shp'), xmin,xmax,ymin,ymax,height,width)

# Read in the created fishnet shape file and check for its crs. In this case, crs is None.

ogr_shp = gpd.read_file(os.path.join(points_dir, 'era_fishnet.shp'))
print(ogr_shp.crs)

# Set the CRS for the created fishnet shape file as the same one from the stacked raster files. 
new_crs = era_stack.rio.crs.data  # Replace with the desired CRS
ogr_shp = ogr_shp.set_crs(new_crs)

# Save the shapefile with the new CRS
ogr_shp.to_file(os.path.join(points_dir, 'era_fishnet.shp'))

################################### Form Fishnet - Shape Union #######################################

# Rename geom column to geometry if necessary, to align with fishnet
#
if "geometry" not in input_shape.columns: 
    input_shape = input_shape.rename(columns = {"geom": "geometry"})

# Read in the fishnet created previously
#
era_fishnet = gpd.read_file(os.path.join(points_dir, 'era_fishnet.shp'))

# Match the CRS of the wards shapefile to the fishnet and era data and confirm match
#
input_shape = input_shape.to_crs(era_fishnet.crs)

# Run check to ensure CRS are equal
#
assert input_shape.crs == era_fishnet.crs, "ERROR: CRS's don't match."

################################# CREATE UNION BETWEEN FISHNET AND WARDS #############################
# Reference/credit: https://stackoverflow.com/a/68713743
#
def my_union_b(a, b):
    # Ensure same CRS
    if a.crs != b.crs:
        b = b.to_crs(a.crs)

    # Unary union of geometries
    b_union = unary_union(b.geometry)
    a_union = unary_union(a.geometry)

    # 1. Parts of a not in b
    op1 = a.copy()
    op1['geometry'] = op1.geometry.difference(b_union)

    # 2. Parts of b not in a
    op2 = b.copy()
    op2['geometry'] = op2.geometry.difference(a_union)

    # 3. Intersection of a and b
    op3 = gpd.overlay(a, b, how='intersection')

    # Clean up empty geometries (optional)
    op1 = op1[~op1.is_empty & op1.geometry.notnull()]
    op2 = op2[~op2.is_empty & op2.geometry.notnull()]
    op3 = op3[~op3.is_empty & op3.geometry.notnull()]

    # 4. Combine all pieces (handling different schemas)
    
    # Align op1 and op2
    op1, op2 = op1.align(op2, join='outer', axis=1, fill_value=None)

    # Align op1 and op3 (op1 already aligned with op2)
    op1, op3 = op1.align(op3, join='outer', axis=1, fill_value=None)

    # Align op2 and op3 (to ensure all three are aligned)
    op2, op3 = op2.align(op3, join='outer', axis=1, fill_value=None)

    # Combine
    result = pd.concat([op1, op2, op3], ignore_index=True)

    # Convert back to GeoDataFrame
    result = gpd.GeoDataFrame(result, geometry='geometry', crs=a.crs)

    return result

def my_union_a(a, b):
	b_combined = b.dissolve(by=None, aggfunc="first")
	op1_geo = a['geometry'].difference(b_combined['geometry'][0]) 
	op1 = a
	op1['geometry']=op1_geo
	a_combined = a.dissolve(by=None, aggfunc="first")
	op2_geo = b['geometry'].difference(a_combined['geometry'][0])
	op2 = b
	op2['geometry'] = op2_geo
	op3 = gpd.overlay(b, a, how='intersection') 
	union = pd.concat([op1, op2, op3], ignore_index=True)
	return gpd.GeoDataFrame(union)

# Ensure geometries are valid
#
input_shape.geometry = input_shape.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
era_fishnet.geometry = era_fishnet.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)

# Create the union between the fishnet and blocks layers
#
fishnetward = my_union_b(era_fishnet, input_shape)
fishnetward['UniqueID'] = list(range(1, fishnetward.shape[0]+1))
#fishnetward.to_csv('D:\\CAFE_DATA_MANAGEMENT\\ERA5_Python\\fishnetward.csv')

# Automated QC -- Check to see if the union has introduced any geometry errors
#                 and fix as appropriate
#
try:
	era_fishnet.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
except Exception as e:
	print("An error occurred:", e)
	print("There is an issue with the geopandas object \n")
	print("..... Attempting fix \n")

	geo_types = fishnetward['geometry'].geom_type.unique()
	print("..... Geometry types in geopandas object 'fishnetward':", geo_types, "\n")

	for j in range(len(geo_types)):
		fishnetward_subset = fishnetward[fishnetward['geometry'].geom_type == geo_types[j]]
		if j == 0:
			updated_fishnetward = fishnetward_subset
			continue
		pd.concat([updated_fishnetward, fishnetward_subset], ignore_index=True)

	try:
		updated_fishnetward.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
	except Exception as e:
		print("An error occurred:", e)
		print("..... ERROR NOT RESOLVED")
	else:
		print("..... :) issue has been fixed!")

		updated_fishnetward = updated_fishnetward.sort_values(by="UniqueID")
		result = numpy.isclose(updated_fishnetward['UniqueID'], fishnetward['UniqueID'])
		if all(result):
			print(":) unique ID's match. Reassigning 'updated_fishnetward' to 'fishnetward'")
			fishnetward = updated_fishnetward    
		else:
			print("ERROR: Unique IDs do not match") 
else:
	print('Nothing went wrong')


# Automated QC check -- ensure that there is a variable identifying the geographies
#                       that will be used for aggregation (here US state wards). 
#                       Note that these variable names may change
#                       depending on the version and country used. 
# Specify name of the geographic identifier in your administrative boundary data
#
geo_name = "GEOID"

# Extract name from dataset
#
geo_id_var = fishnetward.filter(like=geo_name).columns.to_list()[0]

# Identify the polygons of the fishnet that do not intersect with the ward
# data; drop them.
#
before_dim = fishnetward.shape[0]
fishnetward = fishnetward[fishnetward[geo_id_var].notna()]
after_dim = fishnetward.shape[0]

print("Dropped", before_dim - after_dim, "polygons that do not intersect with census data")

# Some polygons formed in the union are incredibly small -- this adds unnecessary
# computation time without materially reducing error. Drop the small polygons.
# NOTE: Typically, when calculating areas of polygons, you would want to convert to
#       a projected CRS appropriate for your study domain. For the purpose of identifying
#       negligibly small areas to drop here, the error introduced by using geographic
#       coordinates for calculating area at this scale is negligible.
#
fishnetward = fishnetward.to_crs(3857)
fishnetward['Area_m2'] = fishnetward['geometry'].area.astype(float)

fishnetward = fishnetward[fishnetward['Area_m2'] > 10]
fishnetward = fishnetward.to_crs(4326)

###################################### CONVERT POLYGON TO POINTS ######################################
#
# The final step is to create the extraction points. This is a point shapefile
# that will enable us to extract ERA5 data from an entire stack of rasters rather
# than individually processing zonal statistics on each raster layer. 
#
# NOTE: This step throws a warning message related to using geographic coordinates 
#       rather than a projected CRS. This step is only placing a point inside the 
#       polygon to identify which ERA5 grid cell we need to extract from; as all
#       of the input data are on the same CRS and the spatial scale of the polygons
#       is extremely small, this does not introduce substantive error.
#
fishnetward['geometry'] = fishnetward['geometry'].representative_point()
extraction_pts = fishnetward

############################### CALCULATE LAND-AREA WEIGHTED AVG BY WARD ##############################

# Get the total area by ward to calculate the spatial weight value (typically 1.0)
#

# Define a function to calculate sums such that if all values are NA then it returns
# NA rather than 0.
#
def sumfun(x):
	if x.isnull().all():
		return None
	else:
		return x.sum(skipna=True)

# Calculate the sum area by ward
#
ptstotal = extraction_pts.groupby(geo_id_var, as_index=False).agg({'Area_m2': lambda x: sumfun(x)})
ptstotal = ptstotal.rename(columns={'Area_m2': 'Area_m2.sumfun'})

# Merge area and calculate spatial weight of points
#
data_frames = [extraction_pts, ptstotal]
extraction_pts = reduce(lambda  left,right: pd.merge(left,right,on=[geo_id_var], how='left'), data_frames)

extraction_pts['SpatWt'] = extraction_pts['Area_m2'] / extraction_pts['Area_m2.sumfun']

# Reset index and drop it to avoid writing it as a column
extraction_pts = extraction_pts.reset_index(drop=True)

# If there's an 'FID' column already, drop it to avoid conflict with GPKG internal FID
if 'FID' in extraction_pts.columns:
    extraction_pts = extraction_pts.drop(columns='FID')

# Save to GeoPackage
output_path = os.path.join(points_dir, "era5_county_usreg1_extraction_pts.gpkg")
extraction_pts.to_file(output_path, driver="GPKG", index=False)

