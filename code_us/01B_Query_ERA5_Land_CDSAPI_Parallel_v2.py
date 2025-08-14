# Created by: Jinjie Liu
# Date Created: 7/10/2025
# Version Number: v2
# Date Modified: 08/11/2025

# Overview:
#     This code uses the CDS API to download ERA5 temperature measures
#     from The Copernicus Climate Data Store. More details on the CDS API
#     setup, installation and usage are accessible at:
#     https://cds.climate.copernicus.eu/how-to-api#install-the-cds-api-client
#     Please explore the website provided and note the provided instructions
#     for how to sign up for a Copernicus account and to access the relevant
#     user and key inputs below required to query data.
#
#     The Copernicus Climate Data Store API restricts the number of requests
#     actively running at a given time. Requests will sit in a queue, which
#     can be monitored at https://cds.climate.copernicus.eu/requests?tab=all
#
#     Smaller requests move more quickly through the queue. In order to 
#     maximize the request efficiency this request sets up separate requests
#     for the region of interest for each month/year and variable. Based 
#     on information shared through the CDS web forum, the number of hours
#     and number of variables will affect queue time, but the size of the area
#     typically will not. Depending on your time series and area of interest,
#     you may be required to divide your request due to limits on the maximum
#     download size for a single request.
#     
#     This script uses the parallel processing functionality from the 
#     multiprocessing package to submit all months of data for a single year and 
#     variable at once. For each variable, it downloads data in parallel over 
#     both years and months within a year. Parallel processing allows for the 
#     addition of more requests to the queue at a given time without waiting for 
#     requests to be completed. This script also benchmarks its performance of 
#     downloading hourly measures of ERA5-Land data in parallel over years and
#     months in a given year for each variable. 
#
#     This example uses the Northeast United States as a test case. The shapefile
#     for the extent is downloaded using the requests and zipfile packages.
#
#

# Load required packages
#
# Note: need to install the latest version of packages to meet version requirement. 
# Version 0.7.2 or higher for the cdsapi package is required in order to be able to 
# use the new data stores.

import cdsapi 
import geopandas as gpd
import os
from timeit import timeit
import matplotlib.pyplot as plt
import time
from multiprocessing import Pool, current_process
from multiprocessing import Lock
import pandas as pd
import pygris
import requests
import zipfile
import io
import numpy as np

# You don't need to set key for web API in the program. This is becuase the web API
# url and your key have been saved to the file C:\Users\YOURUSERNAME\.cdsapirc. When
# you make a request, the program can automatically find those information from that
# file. Note: your user ID and API key should never be shared externally.

# Do these steps to create account, get API key, and agree to the Term of Use:
# 1. Create an ECMWF account by self-registering. Go to: https://www.ecmwf.int/. Click Log in.
# 2. Once you log in, go to Climate Data Store webpage: https://cds.climate.copernicus.eu/.
# Click your log-in icon, then click "Your profile" to get user ID and key. 
# 3. Visit user profile to accept the terms and conditions in the profile page. 
# 4. One must agree to the Terms of Use of a dataset before downloading any data out of it. 
# This step must be done manually from the dataset page (at the bottom of the download form).
# For example, Go to ERA-5 land data Download page 
# https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=download.
# Go to "Terms of use" block to accept the data licence to use products.
# 5. Visit user profile page again to double check that Dataset licences to use Copernicus 
# products shows up there and has been accepted. 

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
        
        print("Download successfully")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")
    except zipfile.BadZipFile:
        print("Error: Downloaded file is not a valid zip file")

def read_query_area(file_name):
    query_boundary = []
    with open(file_name, "r") as file:
        for line in file:
            try:
                query_boundary.append(float(line.strip()))
            except ValueError:
                print(f"Skipping invalid line: {line.strip()}")
    return query_boundary

################################ User-Define Parameters #####################################
# The set of inputs below specify the range of years to request, and sets
# the series of months to query. This is because CDS API only allows to request 
# a single month of data at most, since there is a limit on the data size that 
# can be downloaded in a given request. Since smaller requests move more quickly 
# through the CDS API queue, so we set up month- and variable-level requests in 
# an effort to increase the efficiency.
#
query_years = list(range(2000, 2002))
query_years_str = [str(x) for x in query_years]

query_months = list(range(1, 13))
query_months_str = [str(x).zfill(2) for x in query_months]

# Set variables list
#
variable_list = ["2m_temperature",
                "2m_dewpoint_temperature",
                "surface_net_solar_radiation",
                "surface_net_thermal_radiation",
                "surface_solar_radiation_downwards",
                "surface_thermal_radiation_downwards",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "surface_pressure"]

file_path = os.path.join("D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\census_data\\", 
                         "query_area.txt")
standard_query_area = read_query_area(file_path)

lock = Lock()
################################## Build Requests #############################################

# To build the requests, we input each variable, each year and each month
# to the request. 
def process_task(zips):
    with lock:
        # Set directory. Establishing this at the start of the script is useful in case
        # future adjustments are made to the path. There are subdirectories within this
        # directory for reading in US state boundaries and for outputting
        # the ERA5 rasters queried in this script. 
        #
        ecmw_dir =  "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\ERA5_Hourly\\"  # Directory where rasters will be output to
        destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\census_data\\"  # Specify where you want to save the extracted files
        #ecmw_dir = "YOUR LOCAL PATH"
        #destination_dir = "YOUR LOCAL PATH"

        # Download and extract shapefile
        download_url = "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip"  # Replace with the actual URL
        download_and_extract_census_data(download_url, destination_dir)

        # Identify extent for download.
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

        variable, year_str, month_str = zips

        # The below is the formatted API request language. All of the inputs
        # specified below in proper formatting can be identified by forming a 
        # request using the Copernicus CDS point-and-click interface for data
        # requests. https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-land?tab=form
        # Select the variables, timing, and netcdf as the output format, and then 
        # select "Show API Request" at the bottom of the screen. 
        #
        # Note that the argument in the download() function is the file path and 
        # file name that data will be exported to and stored at. If using a loop, 
        # ensure that the unique features of each request are noted in the output.
        # Here we have each of the year, variable, and months in the filename so 
        # we won't accidentally overwrite.

        # Check query area
        print(query_area)

        if query_area != standard_query_area:
            print("query area changes!")
            query_area = standard_query_area
            print(query_area)

        # Note: need to create "ERA5_Out_Parallel" subfolder on your path

        dataset = "reanalysis-era5-land"
        request = {
                    "product_type": "reanalysis",
                    "variable": [variable], 
                    "year": year_str,
                    "month": month_str,
                    "day": [  
                            "01", "02", "03",
                            "04", "05", "06",
                            "07", "08", "09",
                            "10", "11", "12",
                            "13", "14", "15",
                            "16", "17", "18",
                            "19", "20", "21",
                            "22", "23", "24",
                            "25", "26", "27",
                            "28", "29", "30",
                            "31"],
                    "time": [
                            "00:00", "01:00", "02:00",
                            "03:00", "04:00", "05:00",
                            "06:00", "07:00", "08:00",
                            "09:00", "10:00", "11:00",
                            "12:00", "13:00", "14:00",
                            "15:00", "16:00", "17:00",
                            "18:00", "19:00", "20:00",
                            "21:00", "22:00", "23:00"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                    "area": query_area
        }

        client = cdsapi.Client()
        try:
            client.retrieve(dataset, request).download(os.path.join(ecmw_dir,
                                                                    "ERA5_Out_Parallel", 
                                                                    "era5-9km-country-{}_{}_{}.nc".format(variable, year_str, month_str)))
        except:
            time.sleep(10)
            client.retrieve(dataset, request).download(os.path.join(ecmw_dir,
                                                                    "ERA5_Out_Parallel", 
                                                                    "era5-9km-country-{}_{}_{}.nc".format(variable, year_str, month_str)))
    
        # Track progress
        print(f'running on process: {current_process()._identity[0]}', variable, year_str, month_str)

################################## Submit Requests in Parallel ####################################

# Construct input format required for parallel processing
#
def give_input(variables, years_str, months_str):

    # Download data over months in a given year in parallel
    with Pool(processes=8) as pool:
        try:
            pool.map(process_task, zip(variables, years_str, months_str))
        except:
            try: 
                time.sleep(50)
                pool.map(process_task, zip(variables, years_str, months_str))
            except:
                time.sleep(50)
                pool.map(process_task, zip(variables, years_str, months_str))
        pool.close()
        pool.join()

    # Track progress
    print("All tasks completed.")


if __name__ == '__main__':
    # Create a dict to hold benchmarks
    benchmarks = dict()

    # Loop each variable and benchmark processing time
    for i in range(len(variable_list)):
        # Track progress
        print('Now processing {}'.format(variable_list[i]))
        
        total_result = 0
        variable = variable_list[i]
        # Create a list of the same variable repeated 12 times
        variable_repeat = [variable] * len(query_months_str)
        # Loop each year
        for year_str in query_years_str:
            # Track progress
            print("Now processing {}".format(year_str))

            # Create a list of the same year repeated 12 times
            year_repeat = [year_str] * len(query_months_str)

            # benchmark the task
            result = timeit(lambda: give_input(variable_repeat, year_repeat, query_months_str), setup='from __main__ import give_input', number=1)
            # report the result
            print('Time: {} seconds'.format(result))
            total_result = total_result + result
        
        # report the result
        print('Total Time: {} seconds'.format(total_result))
        benchmarks[variable] = total_result

    # Save benchmarks
    benchmarks_parallel = pd.DataFrame(benchmarks.items(), columns=['Variable', 'Time'])
    benchmarks_parallel.to_csv('D:\\CAFE_DATA_MANAGEMENT\\wbgt_utci_era5_Python\\RawData\\ERA5_Hourly\\ERA5_Out_Parallel\\benchmarks_parallel.csv')
    
    # Plot benchmarks
    plt.bar(benchmarks_parallel['Variable'], benchmarks_parallel['Time'], color='skyblue')
    plt.xlabel('Variable')
    plt.ylabel('Time (seconds)')
    plt.xticks(rotation=45) # Rotate x-axis labels by 45 degrees
    plt.show()





