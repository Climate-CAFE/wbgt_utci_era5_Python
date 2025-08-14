# Area-Level Estimation of Wet Bulb Globe Temperature and Universal Thermal Climate Index Pipeline 

## Project Overview
Python code is provided for all steps from data download to raster-level summation of hourly wet bulb globe temperature and universal thermal climate index (UTCI). Python scripts aggregate 10+ input meteorological variables to WBGT and UTCI using the heatmetrics Python package, and spatiotemporally aggregate the WBGT and UTCI to daily, county-level metrics for use in epidemiologic analyses. Comments throughout provide guidance on setting up required accounts, downloading additional data, and understanding potential pitfalls in the process.

The download of ERA5 data in this repository advances on the approach described in the [ERA5 Daily Aggregation tutorial](https://github.com/Climate-CAFE/era5-daily-heat-aggregation-python), and again uses the CDS API to efficiently query hourly ERA5-Land and ERA5 hourly data on single pressure levels data. The heatmetrics Python package is then used for the processing of the meteorological and land use variables to relevant metrics of heat stress. The heatmetrics package must be installed and imported for use of script 4 in this repository. Please see [this repository](https://github.com/Climate-CAFE/heatmetrics_python) for instructions on its installation and usage.

This repository was translated from the [R repository](https://github.com/Climate-CAFE/wbgt_utci_era5) to Python.

## Dependencies
Packages used in this repository include:

- import cdsapi for era5 data query
- import geopandas for spatial operations on geometric types
- import xarray for raster data
- import rioxarray for raster data
- import shapely for manipulation and analysis of geometric objects 
- from osgeo import gdal, ogr for creating a fishnet grid
- import os for creating/removing a file path
- import glob for findng all the pathnames matching a specified pattern 
- import numpy for scientific computing
- import pandas for manipulation of structured data 
- from functools import reduce for merging datasets
- import math for mathematical calculations
- import pytz for cross platform timezone calculations
- from datetime import datetime for manipulating dates and times
- import xvec for extending Xarray to work with vector data 
- import re for using regular expression  
- import pygris to access US Census Bureau TIGER/Line shapefiles
- import requests to dpwnload from web
- import zipfile for handling zip file
- import multiprocessing for parallel processing
- import matplotlib for plot
- import timeit to benchmark performance
- import rasterio to process rasters
- import heatmetrics_python to calculate heat metrics
- import itertools to create iterators for efficient looping
