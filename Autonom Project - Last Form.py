import cv2
import numpy as np

def birincifonks():
    cam = cv2.VideoCapture("car1.mp4")
    #İŞLENECEK GÖRÜNTÜ SEÇİLDİ
    kernel = np.ones((3,3), np.uint8)

    def crop_ver(image, sapma=100): # KESME İŞLEMLERİ YAPILIYOR
        x,y = image.shape[:2]
        print(x,y)
        value= np.array([
            [(sapma,x-sapma),(int((y*3.2)/8),int(x*0.6)),
             (int((y*5)/8),int(x*0.6)),(y,x-sapma)]],np.int32)
        return value

    def crop_al(image, value): # KESME İŞLEMLERİ YAPILIYOR
        x,y = image.shape[:2]
        mask = np.zeros(shape = (x, y), dtype=np.uint8)
        mask = cv2.fillPoly(mask, value, 255)   
        masked = cv2.bitwise_and(image, image, mask=mask)
        # cv2.imshow("masked",masked)
        return masked

    def edge_filtre(image):
        image = cv2.erode(image, kernel, iterations=1)
        image = cv2.dilate(image, kernel, iterations=1)
        image = cv2.medianBlur(image, 9)
        # image = cv2.GaussianBlur(image, (25,25), 2)
        image = cv2.Canny(image,10,50)

        # cv2.imshow("canny",image)
        return image
        
    def hough(image, threshold=20):
        left_av = []
        right_av = []
        lines = cv2.HoughLines(image, 1, np.pi/180, 
                               threshold)
        if not isinstance(lines, type(None)):
            for line in lines:
                for rho, theta in line:
                    a = np.cos(theta)
                    b = np.sin(theta)
                    x0 = a*rho
                    y0 = b*rho
                    
                    x1 = int(x0 + 10000*(-b))
                    y1 = int(y0 + 10000*(a))
                    x2 = int(x0 - 10000*(-b))
                    y2 = int(y0 - 10000*(a))
                    
                    if (x2-x1)==0:
                        x2-x1 == 360
                    else:
                        slope = (y2-y1)/(x2-x1)
                        
                    print(x2-x1)

                    if slope > 0.2:
                        right_av.append((x1,y1,x2,y2))
                    elif slope < -0.2:
                        left_av.append((x1,y1,x2,y2))
                        
            right_avg = np.average(right_av, axis=0)
            left_avg = np.average(left_av, axis=0)
            
            if not isinstance(right_avg, type(np.nan)):
                if not isinstance(left_avg, type(np.nan)):
                    return right_avg, left_avg
                else:
                    return right_avg, None
            else:
                if not isinstance(left_avg, type(np.nan)):
                    return None, left_avg
                else:
                    return None,None
        else:
            return None, None

    def draw_line(image, lines):
        img = image.copy()
        x,y = image.shape[:2]
        crop_img = image[0:int(x*0.6),:]
        
        lines = np.int0(np.around(lines))
        if lines is not None:
            x1, y1, x2, y2 = lines
            cv2.line(img, (x1,y1), (x2,y2), (255,255,0), 12)
            
        img[0:int(x*0.6),:] = crop_img
        
        return img

    while cam.isOpened(): # İŞLENMENİN YAPILACAĞI KISIM
            car_cascade = cv2.CascadeClassifier("cars.xml") # CAR CASCADE FONKSİYONU UYGULANIYOR.
            ret, frame = cam.read() # ALINAN GÖRÜNTÜ KARELERİNE AYRILIYOR.
            
            if not ret: # KARELERE AYRILMADIĞI DURUMDA BİTİŞ GERÇEKLEŞİYOR.
                print("done")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # MASKELEME AYARLARI OLUŞTURULUYOR
            
            gray = cv2.equalizeHist(gray) # MASKELEME AYARLARI OLUŞTURULUYOR
            
            cars = car_cascade.detectMultiScale(gray, 1.1, 2, minSize=(1,1), maxSize=(1000,1000)) # ARABA TESPİTİ AYARLARI YAPILIYOR.
            
            for ö, ç, ğ, h in cars:
                cv2.rectangle(frame, (ö,ç), (ö+ğ, ç+h), (0,0,255), 3)  # ARABA TESPİTİ UYARISI YAPACAK KARE AYARLARI YAPILIYOR.
            
            img = frame.copy() 
            
            value = crop_ver(img) # SON KIRPMA İŞLEMİ GERÇEKLEŞTİRİLİYOR.
            img = crop_al(img, value) # SON KIRPMA İŞLEMİ GERÇEKLEŞTİRİLİYOR.
            
            img_gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)  # MASKELEME YAPILIYOR.
            img_hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV) # MASKELEME YAPILIYOR.
            
            lower = np.array([0,0,160])
            upper = np.array([180,45,255])
            
            mask = cv2.inRange(img_hsv,lower,upper)
            res = cv2.bitwise_and(img,img,mask=mask)
            
            edges = edge_filtre(res)
            right_lines, left_lines = hough(edges)
            
            zeros = np.zeros_like(img)
            if left_lines is not None:
                zeros = draw_line(zeros, left_lines)
                frame = cv2.addWeighted(frame,1,zeros,1,0)
            if right_lines is not None:
                zeros = draw_line(zeros, right_lines)
                frame = cv2.addWeighted(frame,1,zeros,1,0)
        
            cv2.imshow("frame",frame)
            cv2.imshow("mask",mask)
            
            if cv2.waitKey(33) == ord("q"):
                break    

    cam.release()
    cv2.destroyAllWindows()




# İKİNCİ ALTERNATİFE GEÇİŞ - İKİNCİ ALTERNATİFE GEÇİŞ - İKİNCİ ALTERNATİFE GEÇİŞ - İKİNCİ ALTERNATİFE GEÇİŞ






def ikincifonks():
    cam = cv2.VideoCapture("car1.mp4")
    sapma = 100
    kernel = np.ones((5,5),dtype=np.uint8)
    haarcascade = cv2.CascadeClassifier("haarcascade_fullbody.xml")
    car_cascade = cv2.CascadeClassifier("cars.xml")
    font = cv2.FONT_ITALIC
       
    def crop_matris(img):
        x, y = img.shape[:2]
        value= np.array([
            [(sapma,x-sapma),(int((y*3.2)/8),int(x*0.6)),
             (int((y*5)/8),int(x*0.6)),(y,x-sapma)]],np.int32)
        return value

        
    def crop_image(img, matris):
        x, y = img.shape[:2]
        mask = np.zeros(shape = (x,y), dtype=np.uint8)
        mask = cv2.fillPoly(mask, matris, 255)
        mask = cv2.bitwise_and(img, img, mask=mask)
        return mask

    def filt(img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.inRange(img, 150, 255)
        img = cv2.erode(img, kernel)
        img = cv2.dilate(img, kernel)
        img = cv2.medianBlur(img, 9)
        img = cv2.Canny(img, 40, 200)
        return img

    def line_mean(lines):
        left = []
        right = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            slope = (y2-y1)/(x2-x1+0.00001)
            if slope < -0.2:
                right.append((x1,y1,x2,y2))
            elif slope > 0.2:
                left.append((x1,y1,x2,y2))
            right_mean = np.mean(right, axis=0)
            left_mean = np.mean(left, axis=0)
            #burası 0'a bölme uyarısı verebilir!
        if not isinstance(right_mean, type(np.nan)):
            if not isinstance(left_mean, type(np.nan)):
                return right_mean, left_mean
            else:
                return right_mean, None
        else:
            if not isinstance(left_mean, type(np.nan)):
                return None, left_mean
            else:
                return None, None
            
    def draw_line(img, line):
        line = np.int32(np.around(line))
        x1, y1, x2, y2 = line
        cv2.line(img, (x1,y1), (x2,y2), (0,0,255), 10)
        return img

    def draw_polylines(img, matris):
        dst = np.array([[matris[0][1,0],matris[0][1,1]],
                        [matris[0][0,0],matris[0][0,1]],
                        [matris[0][3,0],matris[0][3,1]],
                        [matris[0][2,0],matris[0][2,1]]],np.int32)
        cv2.polylines(img, [dst],True,(0,255,255),2)
        return img


    def pedestrian_detection(img):
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
        bodies = haarcascade.detectMultiScale(gray,1.1,4)
        
        for x,y,w,h in bodies:
            cv2.rectangle(img,(x,y),(x+w,y+h), (0,0,255), 2)
        
    def car_detection(img):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            cars = car_cascade.detectMultiScale(gray, 1.1, 5,minSize=(65,65))
            
            for x, y, w, h in cars:
                cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,255), 3)
                img[y:y+h, x:x+w, 2] = 255
    def nothing(x):
        pass
    def zebra_lane(img):
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        mask = cv2.GaussianBlur(gray,
                                   (5, 5), 0)
        
        thresh = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        thresh = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        ret, thresh = cv2.threshold(mask,
                                    196, 255,
                                    cv2.THRESH_BINARY)
        cv2.imshow("thresh",thresh)
        

        contours, hier = cv2.findContours(thresh,
                                          cv2.RETR_LIST,
                                          cv2.CHAIN_APPROX_SIMPLE)
        
        for c in contours:
            if  cv2.contourArea(c) > 2500 or cv2.contourArea(c)<500 :
                continue
        
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            cv2.drawContours(img, [box], 0, (0, 0, 255), 2)

            
    while cam.isOpened():
        
        ret, image = cam.read()
        if not ret:
            print("bitti")
            break
        
        img_org = image.copy()
        
        #img = car_detection(img_org)
        
        img = zebra_lane(img_org)
        
        matris = crop_matris(image)

        img = crop_image(image, matris)    

        img = filt(img)

        
        lines = cv2.HoughLinesP(img, 1, np.pi/180, 20, 
                                minLineLength = 5, maxLineGap = 200)
        
        image = draw_polylines(img_org, matris)
        

        
        if lines is not None:
            right_line, left_line = line_mean(lines)
            if right_line is not None:
                image = draw_line(image, right_line)
            if left_line is not None:
                image = draw_line(image, left_line)
            

        cv2.imshow("image",image)
        # cv2.imshow("img",img)
        
        key = cv2.waitKey(4) & 0xFF
        if key == 27:
            print("kapatıldı")
            break


    cam.release()
    cv2.destroyAllWindows()
    
    
alter=int(input("hangi alternatif??"))

if alter == 1:
    birincifonks()
    
elif alter == 2:
    ikincifonks()