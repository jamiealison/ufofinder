# -*- coding: utf-8 -*-
"""
Created on Tue Jan  9 16:27:34 2024

@author: au694732
"""

import numpy as np, math, cv2, os, skimage.measure,pandas as pd,time,scipy.spatial, json

def predict(pars,folder,x_centre,y_centre,radius,warp,lim=101,draw=False,egFile=0):
    
    print("Predicting {}".format(pars))
    
    # Record start time
    start_time = time.time()
    
    hue,hi,mis,mia,maa,mid,lwr,hst,rst,hbf=pars
    
    indir=os.path.join("C:\\Users","au784040","Documents_C","NS1_Vert_Radar", "TestData", folder)
    outdir=os.path.join("C:\\Users","au784040","Documents_C","NS1_Vert_Radar","Predictions", folder)
    
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    
    #set ellipse radius
    radius2=int(radius*warp)
    
    # List all files in the directory ending with ".jpg"
    jpg_files = [f for f in os.listdir(indir) if f.lower().endswith(".jpg")]
    
    files=sorted(jpg_files)
    
    print("1: initial setup:   "+(str(time.time()-start_time)))
    
    if lim==0:
        lim=len(files)
        count = 0
    
    if len(files)<lim:
        raise ValueError("lim is higher than the number of jpgs in the directory")
    
    for file in files[:lim]:
        print(file)

        count+= 1
        
        print(f"File {count} of {lim}")

        # Load the image
        image = cv2.imread(os.path.join(indir,file))

        # --- Skip image if no blue pixels are present, i.e. radar not on---
        hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Check for blue
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([140, 255, 255])
        blue_mask = cv2.inRange(hsv_img, lower_blue, upper_blue)
        blue_pixel_count = np.sum(blue_mask > 0)

        if blue_pixel_count < 50: #or green_pixel_count > 500:
            print(f"Skipping {file}: blue missing or 'Radar Standby' detected.")
            continue
        # ------------------------------------------------

        image_masked = np.copy(image)
        image_angles = np.copy(image)
        
        r=image_masked[:,:,2]
        
        # Convert the image from BGR to HSV color space
        hls_image = cv2.cvtColor(image_masked, cv2.COLOR_BGR2HLS)
        #print(np.max(hls_image[:, :, 0]))
        
        h = hls_image[:, :, 0] #Hue
        s = hls_image[:, :, 2] #Saturation
        l = hls_image[:, :, 1] #Lightness
        l_x = 255-(2*np.abs(127.5-l.astype(float)))
        l_x = l_x.astype(np.uint8)
        # Builds a "s_cone" (cone-shaped) filter to enhance yellow highlights.
        s_cone=np.minimum(s,l_x)
        
        #cv2.imwrite(outdir+"an_output_image_hue.png", h)
        #cv2.imwrite(outdir+"an_output_image_s_cone.png", s_cone)
        
        s_below_min=s_cone<mis
        h[s_below_min]=0
        
        # h_sm=scipy.ndimage.uniform_filter(h,size=3)
        # cv2.imwrite(wd+"an_output_image_r_sm.png", h_sm)
        
        h_th=np.logical_and(h>=hue-hi,h<=hue+hi).astype(int) * 255
        if file==files[egFile]:
            cv2.imwrite(os.path.join(outdir, "an_output_image_relevant.png"), h_th)
        
        # ------------------------------------------------

        yellownesses=[]
        #angles=[90]
        angles=[x / 2.0 for x in range(0, 720)] # 0 to 360 degrees in 0.5-degree steps
        #MAYBE: decrease number of angles to test?
        
        print("2: image loaded and colorspace converted   "+(str(time.time()-start_time)))
        
        for angle in angles:
        
            # Define a line (start and end points)
            line=line_ends_from_angle(x_centre, y_centre, radius, angle, warp)
            
            # Get pixels that intersect the line
            intersecting_pixels = pixels_on_line(h_th, line)
            
            # Convert the list of coordinates to a NumPy array for indexing
            coordinates_array = np.array(intersecting_pixels)
            
            # Extract x and y coordinates separately
            x_coords, y_coords = coordinates_array[:, 0], coordinates_array[:, 1]
            
            #mean intensity along the line
            #Measures "yellowness" (high hue + saturation) to detect horizon lines (where radar beams hit sea level).
            yellowness=np.mean(h_th[y_coords, x_coords])
            
            # below is to plot the horizon lines
            if(yellowness>hst and file==files[egFile]):
                #plot the line using cv2 functionality
                color = (0, 0, int(yellowness))  # Pure red color for horizon lines (BGR format)
                # for item in color:
                #     print(f"Item: {item}, Type: {type(item)}")
                thickness = 2  # Thickness of the circle outline
                cv2.line(image_angles, line[0:2], line[2:4], color, thickness) 
                
            yellownesses=yellownesses+[np.round(yellowness)]
        
        # if no horizon can be detected skip image (Radar likely not functioning)
        if not np.any(np.array(yellownesses) > hst):
            print(f"Skipping {file}: No strong yellowness => no horizon detected.")
            continue  

        print("3: horizon lines detected   "+(str(time.time()-start_time)))
        
        horizon_r = angles[0:360][np.argmax(yellownesses[0:360])]
        horizon_l = angles[360:720][np.argmax(yellownesses[360:720])]
        #print(horizon_r)
        #print(horizon_l)
        
        yellownesses=np.array(yellownesses).astype(int)
        #print(yellownesses)
        
        horizons = pd.DataFrame({'angle': angles, 'strength': yellownesses})
        artefact_horizons=horizons.loc[horizons['strength']>rst,['angle']]
        artefact_horizons=artefact_horizons['angle'].tolist()
        #print(artefact_horizons)
        
        # Use detected horizons ± half the horizon buffer for clean boundaries:
        horizon_r_clean = horizon_r - hbf / 2
        horizon_l_clean = horizon_l + hbf / 2
        #horizon_r_clean=angles[np.where(yellownesses>hst)[0][0]]-hbf/2 if np.any(yellownesses>hst) else 90
        #horizon_l_clean=angles[np.where(yellownesses>hst)[0][-1]]+hbf/2 if np.any(yellownesses>hst) else 270
        #print(horizon_r_clean)
        #print(horizon_l_clean)
        
        adj_horizon_r=horizon_r_clean
        adj_horizon_l=horizon_l_clean
        #adj_horizon_r=70
        #adj_horizon_l=290
        
        circle_mask = np.zeros_like(image)
        # cv2.circle(circle_mask, (x_centre, y_centre), radius, (255, 255, 255), thickness=-1)
        #ellipse centered at (x,y)
        cv2.ellipse(circle_mask, (x_centre, y_centre), (radius,radius2), 0, 0, 360, (255, 255, 255), thickness=-1)
        
        image_masked=np.copy(image)
        image_masked[circle_mask[:,:,0]==0,:]=0
        
        print("4: circle mask generated   "+(str(time.time()-start_time)))
        
        horizon_mask=np.zeros_like(image)
        #-90 to the start angle as the function thinks 0 is east. +270 to the second angle to add 360 while accounting for the east problem. 
        # Second angle must be larger than the first as drawing is always clockwise.
        cv2.ellipse(horizon_mask, (x_centre, y_centre), (radius,radius2), 0, adj_horizon_l-90, adj_horizon_r+270, (255, 255, 255), thickness=-1)
        
        #here we use an artificial horizon to quantify bad weather conditions
        fake_horizon_r=70
        fake_horizon_l=290
        
        horizon_mask_2 = np.zeros_like(image)
        # elliptical arc between left/right horizons
        cv2.ellipse(horizon_mask_2, (x_centre, y_centre), (radius,radius2), 0, fake_horizon_l-90, fake_horizon_r+270, (255, 255, 255), thickness=-1)
        
        #Measures weather severity by checking red channel intensity in the radar horizon area.
        r[horizon_mask_2[:,:,0]==0]=0
        weather=np.percentile(r[horizon_mask_2[:,:,0]!=0],95)
         
        
        print("5: horizon masks generated   "+(str(time.time()-start_time)))
        
        #important - we remove the areas outside the from the hue mask, but not the areas below the horizon
        h_th[circle_mask[:,:,0]==0,]=0
        
        #for one predefined file print some images
        if file==files[egFile]:
            # Save the image as JPEG
            cv2.imwrite(os.path.join(outdir, "an_output_image_weather.png"), r)
            cv2.imwrite(os.path.join(outdir, "an_output_image_segments.png"), h_th)
            cv2.imwrite(os.path.join(outdir, "an_output_image_masked.png"), image_masked)
            cv2.imwrite(os.path.join(outdir, "an_output_image_horizons.png"), image_angles)
            cv2.imwrite(os.path.join(outdir, "an_output_image_horizon_mask.png"), horizon_mask)
        
        #below may be useful when finding bad weather
        #valid=np.transpose(np.where(horizon_mask[:,:,0] > 0))
        #valid_r=np.percentile(image_masked[valid[:,0],valid[:,1],2], 95)
        #print(valid_r)
        
        #Labels contiguous bright areas in h_th (thresholded hue image)
        image_ufos,n_ufos=skimage.measure.label(h_th,return_num=True)
        print("6: UFOs detected before filtering: {},     {}".format(n_ufos,str(time.time()-start_time)))
        
        ufos_dict=skimage.measure.regionprops_table(image_ufos, properties=('label','centroid','bbox','area','axis_major_length','axis_minor_length'))
        ufos=pd.DataFrame(ufos_dict)
        
        dx = abs(x_centre - ufos["centroid-1"])
        dy = abs(y_centre - ufos["centroid-0"])
        d = np.sqrt(dx**2+(dy/warp)**2)
        #note the distance is in strange units - "WARPED PIXELS"
        ufos=ufos.assign(distance=d)
        
        #filters
        #best do removal of close-by detections first
        out=d>mid
        ufos=ufos[out]
        ufos["file"]=file
        ufos["horizon_l"]=horizon_l
        ufos["horizon_r"]=horizon_r
        pix_x=ufos["centroid-1"].astype(int).tolist()
        pix_y=ufos["centroid-0"].astype(int).tolist()
        ufos["above_horizon"]=horizon_mask[pix_y, pix_x,0] == 255
        #below an alternative way to calculate whether ufos are above horizon, but horizon mask is now so fast that it's not needed
        #ufos['above_line'] = ufos[["centroid-1","centroid-0"]].apply(lambda row: is_point_above_horizon(row, x_centre, y_centre,adj_horizon_r,adj_horizon_l), axis=1)
        ufos['angle'] = ufos[["centroid-1","centroid-0"]].apply(lambda row: angle_of_point(row, x_centre, y_centre), axis=1)
        ufos["radial_artefact"]=ufos["angle"].apply(lambda row: angle_in_artefacts(row, artefact_horizons))
        #ensure distinction between raidal artefacts and below horizon
        ufos.loc[ufos["above_horizon"]==False,["radial_artefact"]]=False
        ufos=ufos[ufos["area"]>=mia]
        ufos=ufos[ufos["area"]<=maa]
        ufos=ufos[ufos["axis_major_length"]/ufos["axis_minor_length"]<=lwr]
        ufos=ufos[ufos["axis_major_length"]>0]
        ufos=ufos[ufos["axis_minor_length"]>0]
        ufos=ufos[ufos["above_horizon"]==True]
        ufos=ufos[ufos["radial_artefact"]==False]
        ufos["weather_indicator"]=weather
        
        print("7: ufos filtered   "+(str(time.time()-start_time)))
        
        if draw:
            for ufo in range(0,len(ufos)):
                cv2.circle(image, (int(ufos["centroid-1"].iloc[ufo]),int(ufos["centroid-0"].iloc[ufo])), 10, (255,255,255), 3)
            
            #print(image.shape)
            #image_with_alpha = cv2.merge([image, horizon_mask[:,:,0]])
            #print(image_with_alpha.shape)
            #cv2.imwrite(outdir+file.replace("jpg", "png"), image_with_alpha)
            cv2.imwrite(os.path.join(outdir, file.replace("jpg", "png")), image)
            
        print("8: ufos drawn and written to png (if draw = True)   "+(str(time.time()-start_time)))
        
        #old saving condition
        # did not save weather information for images without 
        #if file==files[0]:
        #    all_ufos=ufos.copy()
        #else:
        #    all_ufos=pd.concat([all_ufos, ufos], ignore_index=True)

        if ufos.empty:
            ufos = pd.DataFrame({
                'file': [file],
                'horizon_l': [horizon_l],
                'horizon_r': [horizon_r],
                'weather_indicator': [weather],
                'centroid-1': [np.nan],
                'centroid-0': [np.nan],
                'bbox-0': [np.nan],
                'bbox-1': [np.nan],
                'bbox-2': [np.nan],
                'bbox-3': [np.nan],
                'area': [np.nan],
                'axis_major_length': [np.nan],
                'axis_minor_length': [np.nan],
                'distance': [np.nan],
                'above_horizon': pd.Series([pd.NA], dtype="boolean"),
                'angle': [np.nan],
                'radial_artefact': pd.Series([pd.NA], dtype="boolean")
            })

        if 'all_ufos' not in locals():
            all_ufos = ufos.copy()
        else:
            all_ufos = pd.concat([all_ufos, ufos], ignore_index=True)
    
    all_ufos.to_csv(os.path.join(outdir, 'detected_ufos.csv'), index=False) 
    
    print("9: ufos written to csv   "+(str(time.time()-start_time)))

def evaluate(folder,lim=101,egFile=0):

    indir="O:/Tech_ECOS-all/TEO_IKP 2024-2025/Nordø Syd Fugle dataoverførsel/Vertikal Radar screendumps/"+folder+"/"
    outdir="C:/Users/au784040/Documents_C/NS1_Vert_Radar/Predictions"+folder+"/"
    

    pred=pd.read_csv(outdir+"detected_ufos.csv")
    
    obs=pd.read_csv(r"O:\Tech_ECOS-OWF-Screening\Fugle-flagermus-havpattedyr\BIRDS\Ship_BasedSurveys\VerticalRadar\Annotations\RDN\project_20231007_final.csv")
    #obs = obs.drop('name', axis=1)
    
    obs = obs.loc[obs["region_shape_attributes"] != "{}"]
    
    #below is to unserialize the dictionary column
    obs["region_shape_attributes"]=obs["region_shape_attributes"].apply(json.loads)
    #print(obs.columns)
    
    attr=pd.json_normalize(obs["region_shape_attributes"].tolist())
    #need to reset the index to ensure they link properly. Watch out in case there 
    #are missing data in some region_attributes column entries...
    attr.reset_index(drop=True, inplace=True)
    obs.reset_index(drop=True, inplace=True)
    #print(attr.columns)
    
    # List all files in the directory ending with ".jpg"
    jpg_files = [f for f in os.listdir(indir) if f.lower().endswith(".jpg")]
    
    files=sorted(jpg_files)
    
    # Concatenate the original DataFrame with the normalized columns
    obs = pd.concat([obs, attr], axis=1)
    
    for file in files[:lim]:
    
        this_pred=pred.loc[pred["file"]==file].copy()
        this_obs=obs.loc[obs["filename"]==file].copy()
        
        #WARNING
        #currently skipping files where either dframe is empty for convenience
        if this_pred.empty or this_obs.empty:
            continue
    
        # # Drop the original 'Details' column if needed
        # obs = obs.drop('region_shape_attributes', axis=1)
        
        o_xy=list(zip(this_obs["cx"],this_obs["cy"]))
        p_xy=list(zip(this_pred["centroid-1"],this_pred["centroid-0"]))
        
        print(file)
        # Build KD trees for both sets of points
        kdtree_set1 = scipy.spatial.cKDTree(o_xy)
        kdtree_set2 = scipy.spatial.cKDTree(p_xy)
        
        # Query nearest neighbors for each point in this_obs
        distances, indices = kdtree_set2.query(o_xy)
        
        this_obs.loc[:,"match_id"]=indices
        this_obs.loc[:,"match_dist"]=distances
        this_obs=this_obs.sort_values(by="match_dist",ascending=True)
        this_obs["match"]=this_obs["match_dist"]<15
        this_obs.loc[this_obs.duplicated(subset=[x for x in this_obs.columns if x != "region_shape_attributes"]),"match"]=False
        
        # Query nearest neighbors for each point in this_pred
        distances, indices = kdtree_set1.query(p_xy)
        
        this_pred.loc[:,"match_id"]=indices
        this_pred.loc[:,"match_dist"]=distances
        this_pred=this_pred.sort_values(by="match_dist",ascending=True)
        this_pred["match"]=this_pred["match_dist"]<15
        this_pred.loc[this_pred.duplicated(),"match"]=False
        
        # tp=sum(this_pred["match"])
        # fp=sum(np.logical_not(this_pred["match"]))
        # fn=sum(np.logical_not(this_obs["match"]))
        # print(tp,fp,fn)
        
        try:
            all_pred=pd.concat([all_pred, this_pred], ignore_index=True)
            all_obs=pd.concat([all_obs, this_obs], ignore_index=True)
        except NameError:
            all_pred=this_pred.copy()
            all_obs=this_obs.copy()
        
        if file==files[egFile]:
    
            # Load the image
            image = cv2.imread(indir+file)
            
            for ufo in range(0,len(this_obs)):
                cv2.circle(image, (int(this_obs["cx"].iloc[ufo]),int(this_obs["cy"].iloc[ufo])), 10, (255,255,255), 3)
            
            cv2.imwrite(outdir+"ufos_observed.png", image)
            
            for ufo in range(0,len(this_pred)):
                cv2.circle(image, (int(this_pred["centroid-1"].iloc[ufo]),int(this_pred["centroid-0"].iloc[ufo])), 10, (0,255,0), 3)
                
            cv2.imwrite(outdir+"ufos_detected.png", image)
    
    if 'all_pred' not in locals():
        tp=0
        fp=0
    else:
        tp=sum(all_pred["match"])
        fp=sum(np.logical_not(all_pred["match"]))
        all_pred.to_csv(outdir+"detected_ufos_eval.csv")
    
    if 'all_obs' not in locals():
        fn=0
    else:
        fn=sum(np.logical_not(all_obs["match"]))
        all_obs.to_csv(outdir+"observed_ufos_eval.csv")
    
    try:
        pre=tp/(tp+fp)
    except ZeroDivisionError:
        pre=0
        f1=0
    try:
        rec=tp/(tp+fn)
    except ZeroDivisionError:
        rec=0
        f1=0
    try:
        f1=2*(pre*rec)/(pre+rec)
    except ZeroDivisionError:
        f1=0
    print(tp,fp,fn,pre,rec,f1)
    return(pre,rec,f1)

def compare(file1,file2):

    datasets = {"obs1": pd.read_csv(file1), "obs2": pd.read_csv(file2)}

    for name, dataset in datasets.items():
        obs = dataset.loc[dataset["region_shape_attributes"] != "{}"].copy()
        obs["region_shape_attributes"]=obs["region_shape_attributes"].apply(json.loads)
        attr=pd.json_normalize(obs["region_shape_attributes"].tolist())
        #need to reset the index to ensure they link properly. Watch out in case there 
        #are missing data in some region_attributes column entries...
        attr.reset_index(drop=True, inplace=True)
        obs.reset_index(drop=True, inplace=True)
        #to get rid of 'r' for circle annotations
        attr=attr[["name","cx","cy"]]
        # print(attr.columns)
        # Concatenate the original DataFrame with the normalized columns
        obs = pd.concat([obs, attr], axis=1)
        datasets[name] = obs

    files=list(set(pd.concat([datasets["obs1"]["filename"],datasets["obs2"]["filename"]])))
    print(len(files))
    
    matchs=[]
    only1s=[]
    only2s=[]
    mismatch=0
    
    for file in files[:]:
        
        print(file)
        matches = {"obs1": [], "obs2": []}
        for name, dataset in datasets.items():
            this_obs=dataset.loc[dataset["filename"]==file].copy()
            other_item = {key: value for key, value in datasets.items() if not key == name}
            other_dataset=next(iter(other_item.values()))
            other_obs=other_dataset.loc[other_dataset["filename"]==file].copy()
            if this_obs.empty:
                matches[name]=[0,len(other_obs)]
                continue
            if other_obs.empty:
                matches[name]=[0,len(this_obs)]
                continue
            xy1=list(zip(this_obs["cx"],this_obs["cy"]))
            xy2=list(zip(other_obs["cx"],other_obs["cy"]))
            kdtree2 = scipy.spatial.cKDTree(xy2)
            distances, indices = kdtree2.query(xy1)
            this_obs.loc[:,"match_id"]=indices
            this_obs.loc[:,"match_dist"]=distances
            this_obs["match"]=this_obs["match_dist"]<15
            this_obs.loc[this_obs[["match","match_id"]].duplicated(),"match"]=False
            # print(len(this_obs))
            # print(this_obs[["match_id","match","match_dist"]].sort_values(by=["match_id"]))
            matches[name]=[sum(this_obs["match"]),sum(this_obs["match"]==False)]
        
        print(matches)
        if not matches["obs1"][0]==matches["obs2"][0]:
            mismatch+=1
            # raise ValueError("{}: Somehow different numbers of matching points between the two sets, needs debugging".format(file))

        matchs.append(max(matches["obs1"][0],matches["obs2"][0]))
        only1s.append(matches["obs1"][1])
        only2s.append(matches["obs2"][1])

    matchdf=pd.DataFrame({"file":files,"match":matchs,"only1":only1s,"only2":only2s})
    if mismatch>0:
        print("{} mismatch in the number of matches between obs tables. This can happen because second priorities for matches are not currently checked".format(mismatch))

    return(matchdf)

# file1=r"O:\Tech_ECOS-OWF-Screening\Fugle-flagermus-havpattedyr\BIRDS\Ship_BasedSurveys\VerticalRadar\Annotations\RDN\project_20231007_final.csv"
# file2=r"O:\Tech_ECOS-OWF-Screening\Fugle-flagermus-havpattedyr\BIRDS\Ship_BasedSurveys\VerticalRadar\Annotations\TEO\071023 via_export_csv_teo.csv"

# matchdf=compare(file1,file2)
# print(sum(matchdf["match"]),sum(matchdf["only1"]),sum(matchdf["only2"]))
# print(sum(matchdf["match"])/(sum(matchdf["match"])+sum(matchdf["only1"])))
# print(sum(matchdf["match"])/(sum(matchdf["match"])+sum(matchdf["only2"])))

def train(pars,folder,x_centre,y_centre,radius,warp,lim=101,draw=False,egFile=0):
    
    predict(pars,folder,x_centre,y_centre,radius,warp,lim,draw,egFile)
    return(evaluate(folder,lim=lim)[2])

def line_ends_from_angle(x_centre, y_centre, radius, angle,warp):
    
    # Convert bearing from degrees to radians
    bearing_rad = math.radians(angle)

    # #change + to minus for both x and y because in images the positive y coordinate runs "south" so to speak
    
    # Calculate new latitude
    y_new = y_centre - (radius * math.cos(bearing_rad))*warp

    # Calculate new longitude
    x_new = x_centre + radius * math.sin(bearing_rad)

    return x_centre, y_centre, np.round(x_new).astype(int), np.round(y_new).astype(int)

#below is from chatgpt. I have tested it and it appears to work quite perfectly
def bresenham_line(x0, y0, x1, y1):
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        points.append((x0, y0))

        if x0 == x1 and y0 == y1:
            break

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

    return np.array(points)

def pixels_on_line(image, line):
    line_pixels = bresenham_line(*line)
    intersection_pixels = []

    for pixel in line_pixels:
        x, y = pixel
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            intersection_pixels.append((x, y))

    return intersection_pixels

def is_point_above_horizon(point, x_centre, y_centre, horizon_r, horizon_l):
    x, y = point
    x-=x_centre
    y=y_centre-y
    #note added reciprocal to math.tan to account for 0 being up
    if x<0:
        angle=horizon_l
        #taking the negative of the slope on the left side
        slope = -1/math.tan(math.radians(angle))  # Convert angle to radians and calculate slope
    else:
        angle=horizon_r
        slope = 1/math.tan(math.radians(angle))  # Convert angle to radians and calculate slope
        
    line_value = slope * abs(x)
    
    return y > line_value

def angle_of_point(point, x_centre, y_centre):
    x, y = point
    # Calculate the angle in radians using atan2
    angle_rad = math.atan2(y_centre-y, x_centre-x)
    # Convert the angle to degrees and shift it so that 0 degrees is north
    angle_deg = (math.degrees(angle_rad)-90) % 360
    
    return angle_deg

def angle_in_artefacts(angle,artefacts):
    diffs=[angle - artefact for artefact in artefacts]
    abs_diffs=[abs(x) for x in diffs]
    small_diffs=[x<0.5 for x in abs_diffs]
    return any(small_diffs)
