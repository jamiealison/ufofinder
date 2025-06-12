# -*- coding: utf-8 -*-
"""
Created on Wed Mar 27 15:13:45 2024

@author: au694732
"""

import ufofinder

#update before running
#folder = "Test"
folder= "Radar Grabs 2025 02 24-02"

#adjust these parameters based on result of scan_circle_new.py for each folder
# subject to change whenever you have a different resolution, etc.
# CAUTION: only use integers here except for warp
# The center of the radar circle in image coordinates.
x_centre=1000
y_centre=951
# Radius of the radar circle.
radius=928
# A vertical distortion correction factor (ellipse instead of circle).
warp=0.990

#algorithm parameters
# DO NOT CHANGE! 
# unless a training has been performed to improve performance
hst=28
rst=18
hbf=0
mis=0
mia=0
maa=740
mid=100
lwr=8
hue=42
hi=20

# Whether to draw results (e.g. circles around UFOs).
draw=True
lim=0
egFile=2

# A tuple of thresholds and settings used for image analysis.
# calculated by training the detector on annotated data
pars = [hue,hi,mis,mia,maa,mid,lwr,hst,rst,hbf]

ufofinder.predict(pars,folder,x_centre,y_centre,radius,warp,lim=lim,draw=draw,egFile=egFile)