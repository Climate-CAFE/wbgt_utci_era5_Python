# Created by: Jinjie Liu
# Date Created: 07/11/2025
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
#     second in a two-step raster processing process (following the steps to 
#     create hourly WBGT and UTCI in scripts 1-4). We will use the linked
#     grid cell - polygon points to extract WBGT and UTCI daily values and
#     then estimate polygon-level area weighted daily measures.
#
#     First, we need to estimate daily minimum, mean, and maximum WBGT and UTCI
#     from the hourly data. To get this we need to convert from the UTC time zone
#     in which the ERA5 data is distributed, to local time (as the min, mean, 
#     and max should be based on local time). We are here applying the code
#     with the assumption that a consistent time zone applies for the time 
#     period.

# Install required packages
#
import geopandas as gpd
import shapely
from shapely.validation import make_valid, explain_validity
import pandas as pd
import numpy as np
from functools import reduce
import glob
import math
import os 
import xarray
import rioxarray
import pytz
from pytz import timezone
from datetime import datetime
import xvec 
import re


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
    or np.__version__ >= "2.0.0" or xvec.__version__ < "0.3.0":

	print("WARNING: packages are outdated and may result in errors.")

#################################### User Defined Parameters #######################################

# Set up directories to read in and output data
#
era_interdir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\InterDir\\" # Directory where WBGT and UTCI are output
outdir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\OutputData\\"     # Output directory for county-aggregated WBGT/UTCI
points_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\ERA5_Fishnet\\" # Input directory for extraction points (5A)

# Time zone specification. 
# The SpatRaster as downloaded from Copernicus will include hourly data based on
# the UTC time zone. When we calculate our daily summary statistics in the loop
# below, we want to make sure we are calculating statistics from midnight to
# midnight, using the local time zone. Specify the time zone relevant for your 
# data below. Note: If you are attempting to aggregate across multiple distinct
# time zones, additional processing is necessary. This capability is in development
# for an additional version of this process. To see a list of all time zones,
# run: OlsonNames()
#
tz_country = "US/Eastern"

# Set name of geographic feature across which you want to summarize. This
# should be a column in the extraction_pts datasets
#
agg_geo = "GEOID"

# Set year to process
#
years_to_agg = list(range(2000, 2001))

################################### Run Processing to Daily Aggregate #############################

# Define a function to calculate sums such that if all values are NA then it returns
# NA rather than 0.
#
def sumfun(x):
	if x.isnull().all():
		return None
	else:
		return x.sum(skipna=True)

# Read in extraction points
#
extraction_pts = gpd.read_file(os.path.join(points_dir, "era5_county_usreg1_extraction_pts.gpkg"))

# Read in water (will be masked)
#
water_perm = rioxarray.open_rasterio(os.path.join(era_interdir, "jrc_perm_era5.tif"), masked=True)

# Set up path for all ERA5 wbgt and utci files
#
# List all tif files matching 'utci' or 'wbgt'
era_files_all = os.listdir(era_interdir)

# Filter for utci/wbgt tif files excluding those with "12" in the filename
era_files = [
    os.path.join(era_interdir, f)
    for f in era_files_all
    if (re.search(r"(utci|wbgt).*\.tif$", f) and "12" not in f)
]

# Run loop to apply across years

for year in years_to_agg: 
	print("Now processing {}\n".format(year))

	# Subset to year from all files 
	#
	era_files_yr = [file for file in era_files if str(year) or str(year-1) in file]
	
	# Filter the paths
	wbgt_files = [f for f in era_files_yr if "wbgt" in f.split('\\')[-1]]
	utci_files = [f for f in era_files_yr if "utci" in f.split('\\')[-1]]

	# Load and combine WBGT and UTCI raster files into xarray datasets
	wbgt = xarray.open_mfdataset(wbgt_files, combine='by_coords')
	utci = xarray.open_mfdataset(utci_files, combine='by_coords')

	utci_times = pd.read_csv(os.path.join(era_interdir, "utci_output_times.csv"), parse_dates=['0'])['0']
	utci = utci.rename({"band": "valid_time"})
	utci = utci.assign_coords(valid_time=utci_times)

	wbgt_times = pd.read_csv(os.path.join(era_interdir, "utci_output_times.csv"), parse_dates=['0'])['0']
	wbgt = wbgt.rename({"band": "valid_time"})
	wbgt = wbgt.assign_coords(valid_time=wbgt_times)

	# If water_perm has multiple bands (e.g., band, y, x), get just one
	if "band" in water_perm.dims:
		water_mask = water_perm.isel(band=0)
	else:
		water_mask = water_perm

	# Create a mask where water == 1 (to be excluded)
	mask_water = water_mask == 1

	# Align dimensions and coordinates before masking
	wbgt = wbgt.where(~mask_water)
	utci = utci.where(~mask_water)

	####################################### Time Zone Conversion ####################################
	# Align times
	#
	wbgt = wbgt.assign_coords(valid_time=utci.valid_time)

	# Step 1: Extract valid_time as pandas index
	utci_times = utci['valid_time'].to_index()
	wbgt_times = wbgt['valid_time'].to_index()

	# Step 2: Localize to UTC (if naive) and convert to target timezone
	if utci_times.tz is None:
		utci_times = utci_times.tz_localize("UTC").tz_convert(tz_country)
	else:
		utci_times = utci_times.tz_convert(tz_country)

	if wbgt_times.tz is None:
		wbgt_times = wbgt_times.tz_localize("UTC").tz_convert(tz_country)
	else:
		wbgt_times = wbgt_times.tz_convert(tz_country)

	# Step 3: Assign back to xarray
	utci = utci.assign_coords(valid_time=utci_times.values)
	wbgt = wbgt.assign_coords(valid_time=wbgt_times.values)

	# Subset stack to exclude the times that run past specified year due to 
	# time zone adjustment, and to exclude the previous year that was read in 
	# for time zone adjustment
	#
	utci_mask = (utci.valid_time < pd.Timestamp(str(year + 1)+"-01-01")) & (utci.valid_time >= pd.Timestamp(str(year)+"-01-01"))
	#utci = utci.where(utci_mask, drop=True)
	utci = utci.sel(valid_time=utci_mask)
	utci.attrs["name"] = "utci"

	wbgt_mask = (wbgt.valid_time < pd.Timestamp(str(year + 1)+"-01-01")) & (wbgt.valid_time >= pd.Timestamp(str(year)+"-01-01"))
	#wbgt = wbgt.where(wbgt_mask, drop=True)
	wbgt = wbgt.sel(valid_time=wbgt_mask)
	wbgt.attrs["name"] = "wbgt"

	# Get n layers
	#
	layer_n = utci.sizes["valid_time"]

	######################################## Daily Aggregation ######################################
	# Create a time sequence starting from January first of the year date
	#
	start_date = pd.to_datetime(str(year)+"-01-01 00:00", utc=True).tz_convert(tz_country)

	time_seq = pd.date_range(start = start_date, periods = utci.sizes["valid_time"], freq = "h")

	# Convert our time sequence to a factor format. This will allow for use as 
	# a grouping variable in assessing daily level summary measures
	#
	time_seq_ind = xarray.DataArray(time_seq.date, dims=['valid_time'])

	# Set list of rasters. We will do the same processing of daily minimum, mean,
	# and maximum for the two variables we queried through ERA5, so we set
	# the lasters in a list and conduct the processing as below
	#
	list_rasters = [utci, wbgt]

	for i in range(len(list_rasters)):    
		# Tracker for viewing progress
		#
		print("Now processing raster {}\n ".format(i))
    
		# Aggregate to daily mean temperature
		#
		daily_mean = list_rasters[i].groupby(time_seq_ind, restore_coord_dims=True).apply(np.mean)
		daily_mean = daily_mean.expand_dims({'y':list_rasters[i]['y']})
		daily_mean = daily_mean.expand_dims({'x':list_rasters[i]['x']})

		# Aggregate to daily maximum temperature
		#
		daily_max = list_rasters[i].groupby(time_seq_ind, restore_coord_dims=True).apply(np.max)
		daily_max = daily_max.expand_dims({'y':list_rasters[i]['y']})
		daily_max = daily_max.expand_dims({'x':list_rasters[i]['x']})
		
		# Aggregate to daily minimum temperature
		#
		daily_min = list_rasters[i].groupby(time_seq_ind, restore_coord_dims=True).apply(np.min)
		daily_min = daily_min.expand_dims({'y':list_rasters[i]['y']})
		daily_min = daily_min.expand_dims({'x':list_rasters[i]['x']})
		
		# Project points to WGS84 (coordinate system for ERA stack)
		#
		extraction_pts = extraction_pts.set_crs(epsg=4326)

		# Extract daily summaries to point-based grid
		#
		mean_pts = daily_mean.xvec.extract_points(extraction_pts['geometry'], x_coords="x", y_coords="y")
		max_pts = daily_max.xvec.extract_points(extraction_pts['geometry'], x_coords="x", y_coords="y")
		min_pts = daily_min.xvec.extract_points(extraction_pts['geometry'], x_coords="x", y_coords="y")

		# Join results with extraction points (includes geographic identifiers)
		#
		mean_pts = gpd.GeoDataFrame(mean_pts.to_dataarray().squeeze(), geometry=mean_pts.coords['geometry'].values, columns=[date.strftime("%Y-%m-%d") for date in mean_pts.coords['group'].values])
		mean_pts = extraction_pts.merge(mean_pts, on='geometry')
		max_pts = gpd.GeoDataFrame(max_pts.to_dataarray().squeeze(), geometry=max_pts.coords['geometry'].values, columns=[date.strftime("%Y-%m-%d") for date in max_pts.coords['group'].values])
		max_pts = extraction_pts.merge(max_pts, on='geometry')
		min_pts = gpd.GeoDataFrame(min_pts.to_dataarray().squeeze(), geometry=min_pts.coords['geometry'].values, columns=[date.strftime("%Y-%m-%d") for date in min_pts.coords['group'].values])
		min_pts = extraction_pts.merge(min_pts, on='geometry')

		####################### Link Missing Data ##################################
		# For this processing, we will introduce NAs for counties that are wholly
		# in coastal regions (for instance Nantucket County, MA). ERA5 only includes
		# grids with less than 50% ocean. To maintain the reliability of our
		# estimates we will maintain this missingness. 
		#
		# For code to link to the nearest grid cells that are not water and use
		# as an estimate, see: https://github.com/Climate-CAFE/era5-daily-heat-aggregation-python
		# Convert the extracted data to a data frame
		#

		# Convert the extracted data to a pandas data frame
		# Remove geometry column
		mean_pts_df = pd.DataFrame(mean_pts.drop(columns='geometry'))
		mean_pts_df['ID'] = range(1, len(mean_pts_df) + 1)
		max_pts_df = pd.DataFrame(max_pts.drop(columns='geometry'))
		max_pts_df['ID'] = range(1, len(max_pts_df) + 1)
		min_pts_df = pd.DataFrame(min_pts.drop(columns='geometry'))
		min_pts_df['ID'] = range(1, len(min_pts_df) + 1)

		# Extract columns relevant to ERA5 data
		era5_cols = [column for column in mean_pts_df.columns if column not in extraction_pts.columns]

		# Set names for ERA5 variables based on input raster naming
		#
		mean_name = list_rasters[i].attrs['name'] + "_mean"
		max_name = list_rasters[i].attrs['name'] + "_max"
		min_name = list_rasters[i].attrs['name'] + "_min"

		id_vars_list = [column for column in extraction_pts.columns.to_list() if column not in ['geometry']]+['ID']
		
		# Transpose the data frame to get time series format (long-form)
		#
		mean_long = pd.melt(mean_pts_df, id_vars = id_vars_list, var_name="date", value_name=mean_name).sort_values(by=[agg_geo, 'date']).reset_index(drop=True)
		max_long = pd.melt(max_pts_df, id_vars = id_vars_list, var_name="date", value_name=max_name).sort_values(by=[agg_geo, 'date']).reset_index(drop=True)
		max_long = max_long[['UniqueID', 'date', max_name]]
		min_long = pd.melt(min_pts_df, id_vars = id_vars_list, var_name="date", value_name=min_name).sort_values(by=[agg_geo, 'date']).reset_index(drop=True)
		min_long = min_long[['UniqueID', 'date', min_name]]

		# Combine data into single dataframe
		#
		data_frames = [mean_long, max_long, min_long]
		era5_long = reduce(lambda  left,right: pd.merge(left,right,on=["UniqueID", "date"], how='left'), data_frames)

		# Join together all measures
		#
		if i == 0:
			era5_full = era5_long
		elif i != 0:
			era5_long = era5_long[["UniqueID", "date", mean_name, max_name, min_name]]
			era5_full = reduce(lambda  left,right: pd.merge(left,right,on=["UniqueID", "date"], how='left'), [era5_full, era5_long])
      
	########################################## County Aggregation ###################################
	# In this step, we will use the extraction points to extract the ERA5 grid cell
	# underlying each portion of a ward across the entire raster stack of values.
	# We again will follow the same process for each individual variable, and use 
	# a loop to conduct the processing
	#
	varnames = [column for column in era5_full.columns if column not in extraction_pts.columns.to_list() + ["date", "ID"]]
	
	for i in range(len(varnames)):
		print("Now processing {} \n".format(varnames[i]))
    
		# Before we calculate the final weighted average of the ERA5 measure, we need to check for missing data.
		# If a value is NA on one of the polygons, then it will give an underestimate of the
		# temperature since the weights will no longer add to 1. Example: there are two
		# polygons, each with 50% area. If Tmax is 30 C in one and NA in the other, then
		# the area weighted average (which removes NA values) would give: (30 * 0.5) + (NA * 0.5) = 15 C.
		# Therefore, we need to re-weight the weights based on the availability of data.
		#
		varname = varnames[i]
		era5_full = era5_full[~era5_full[varname].isnull()]
		avail = era5_full.groupby([agg_geo, 'date'], as_index=False).agg({'SpatWt': lambda x: sumfun(x)})
		avail = avail.rename(columns={'SpatWt': 'SpatWt.sumfun'})

		# Merge this value back into the longform ERA5 data
		#
		era5_full = reduce(lambda  left,right: pd.merge(left,right,on=[agg_geo, "date"], how='left'), [era5_full, avail])
		
		# Re-weight the area weight by dividing by total available weight
		#
		era5_full['SpatWt'] = era5_full['SpatWt'] / era5_full['SpatWt.sumfun']

		# QC: check that the weights of *available data* all add to 1
		#
		era5_full = era5_full[~era5_full[varname].isnull()]
		check = era5_full.groupby([agg_geo, 'date'], as_index=False).agg({'SpatWt': lambda x: sumfun(x)})
		check = check.rename(columns={'SpatWt': 'SpatWt.sumfun'})


		if len(check[round(check['SpatWt.sumfun'], 4) != 1]) > 0: 
			print("ERROR: weights do not sum to 1\n") 
			break 
		else:
			print(":) weights sum to 1\n")
			era5_full=era5_full.drop('SpatWt.sumfun', axis=1)

		# Multiply the variable of interest (here "newvarname") by the weighting value and then
		# sum up the resultant values within admin boundaries. This is an area-weighted average.
		#
		tempvar = varname+"_Wt"
		era5_full[tempvar] = era5_full[varname] * era5_full["SpatWt"]

		final = era5_full.groupby([agg_geo, 'date'], as_index=False).agg({tempvar: lambda x: sumfun(x)})
		
		# Automated QC to confirm that the dimensions are correct
		#
		if len(extraction_pts[agg_geo].unique())  * len(era5_full['date'].unique()) != final.shape[0]:
			print("ERROR: incorrect dimensions of final df\n")
			break
		else:
			print(":) dimensions of final df are as expected\n")
    

		# Set name for output
		#
		matched_names = [x for x in final.columns if bool(re.search(varname, x))]
		for name in matched_names:
			final = final.rename(columns={name: varname})

		if i == 0:
			finaloutput = final
		else:
			finaloutput = reduce(lambda  left,right: pd.merge(left,right,on=[agg_geo, "date"], how='left'), [finaloutput, final])
	  
	######################################## Quality Control of Output ##############################
	print("The final output has {} rows.\n".format(finaloutput.shape[0]))
	print("The first few lines of the output are: \n")
	print(finaloutput.head(10))

	# Automated QC: missing data
	#
	missing_utci_max = finaloutput[finaloutput['utci_max'].isnull()]
	missing_utci_min = finaloutput[finaloutput['utci_min'].isnull()]
	missing_utci_mean = finaloutput[finaloutput['utci_mean'].isnull()]
	missing_wbgt_max = finaloutput[finaloutput['wbgt_max'].isnull()]
	missing_wbgt_min = finaloutput[finaloutput['wbgt_min'].isnull()]
	missing_wbgt_mean = finaloutput[finaloutput['wbgt_mean'].isnull()]
	
	if len(missing_utci_max) > 0 | len(missing_wbgt_max) > 0:
		print("WARNING: Note the number of missing ward-days by variable: \n")
		print("UTCI Max: {}\n".format(len(missing_utci_max)))
		print("WBGT Max: {}\n".format(len(missing_wbgt_max)))
    
		print("The first few lines of missing UTCI_max (if any) are printed below: \n")
		print(missing_utci_max.head())

		print("The first few lines of missing WBGT_max (if any) are printed below: \n")
		print(missing_wbgt_max.head())
	else: 
		print(":) No missing temperature values! \n") 

	# Automated QC: impossible temperature values
	#
	num_temp_errors_utci = len(finaloutput[(finaloutput['utci_max'] < finaloutput['utci_mean']) | 
									   (finaloutput['utci_max'] < finaloutput['utci_min']) | 
									   (finaloutput['utci_min'] > finaloutput['utci_mean']) | 
									   (finaloutput['utci_min'] > finaloutput['utci_max'])])

	num_temp_errors_wbgt = len(finaloutput[(finaloutput['wbgt_max'] < finaloutput['wbgt_mean']) | 
									   (finaloutput['wbgt_max'] < finaloutput['wbgt_min']) | 
									   (finaloutput['wbgt_min'] > finaloutput['wbgt_mean']) | 
									   (finaloutput['wbgt_min'] > finaloutput['wbgt_max'])])
  
	if num_temp_errors_utci > 0 | num_temp_errors_wbgt > 0:
		print("ERROR: impossible temperature values. Applicable rows printed below:")
		print(finaloutput[(finaloutput['utci_max'] < finaloutput['utci_mean']) |
					(finaloutput['utci_max'] < finaloutput['utci_min']) |
					(finaloutput['utci_min'] > finaloutput['utci_mean']) |
					(finaloutput['utci_min'] > finaloutput['utci_max'])])

		print(finaloutput[(finaloutput['wbgt_max'] < finaloutput['wbgt_mean']) |
					(finaloutput['wbgt_max'] < finaloutput['wbgt_min']) |
					(finaloutput['wbgt_min'] > finaloutput['wbgt_mean']) |
					(finaloutput['wbgt_min'] > finaloutput['wbgt_max'])])
	else: 
		print(":) all temperature values are of correct *relative* magnitude") 

	# Output results by year to output directory
	#
	finaloutput.to_csv(os.path.join(outdir, "country_agg_era5_"+str(year)+"_wbgt_utci.csv"))
  
  
  
  
  
  
 