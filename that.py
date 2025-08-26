import cv2
import numpy as np


circles = cv2.imread("images/blob.png")
filters = cv2.SimpleBlobDetector_Params()
#size filter
filters.filterByArea = True
filters.minArea = 200

# circle filter
filters.filterByCircularity = True
filters.minCircularity = 0.3

#convexity filter

filters.filterByConvexity = True  ###
filters.minConvexity = 0.5

# inertia filter

filters.filterByInertia = True
filters.minInertiaRatio = 0.4



blobdetector = cv2.SimpleBlobDetector_create(filters)

keypoints = blobdetector.detect(circles)

print(keypoints)




blank = np.zeros((1,1))
blobs=cv2.drawKeypoints(circles,keypoints,blank,(56,26,255),cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)



numofblob = len(keypoints)
print(numofblob)


text = cv2.putText(blobs,"uhave"+str(numofblob)+"blobs",(20,50),cv2.FONT_HERSHEY_TRIPLEX,2,(60,34,120),1)







cv2.imshow("title",text)
cv2.waitKey(0)