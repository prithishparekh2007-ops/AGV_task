import cv2
import numpy as np

def optical_flow(I1, I2, input_point, window_size, max_level, tau):
    pyr1 = [I1.astype(np.float32)]
    pyr2 = [I2.astype(np.float32)]
    
    for _ in range(max_level):
        pyr1.append(cv2.pyrDown(pyr1[-1]))
        pyr2.append(cv2.pyrDown(pyr2[-1]))
        
    next_point = np.copy(input_point)
    w = window_size // 2
    
    for i, pt in enumerate(input_point):
        px, py = pt[0][0], pt[0][1]
        guess_vx = 0.0
        guess_vy = 0.0
        
        for level in range(max_level, -1, -1):
            scale = 2 ** level
            x = px / scale
            y = py / scale
            
            img1 = pyr1[level]
            img2 = pyr2[level]
            
            x_int, y_int = int(round(x)), int(round(y))
            
            if x_int - w < 0 or x_int + w >= img1.shape[1] or y_int - w < 0 or y_int + w >= img1.shape[0]:
                continue
                
            patch1 = img1[y_int-w:y_int+w+1, x_int-w:x_int+w+1]
            Ix = cv2.Sobel(img1, cv2.CV_32F, 1, 0, ksize=3)[y_int-w:y_int+w+1, x_int-w:x_int+w+1].flatten()
            Iy = cv2.Sobel(img1, cv2.CV_32F, 0, 1, ksize=3)[y_int-w:y_int+w+1, x_int-w:x_int+w+1].flatten()
            A = np.vstack((Ix, Iy)).T
            ATA = A.T @ A
            
            try:
                eigenvalues = np.linalg.eigvals(ATA)
                if np.min(eigenvalues) < tau:
                    if level > 0:
                        guess_vx *= 2
                        guess_vy *= 2
                    continue
            except np.linalg.LinAlgError:
                continue
                
            for _ in range(5):
                nx_int = int(round(x_int + guess_vx))
                ny_int = int(round(y_int + guess_vy))
                
                if nx_int - w < 0 or nx_int + w >= img2.shape[1] or ny_int - w < 0 or ny_int + w >= img2.shape[0]:
                    break
                    
                patch2 = img2[ny_int-w:ny_int+w+1, nx_int-w:nx_int+w+1]
                It = (patch2 - patch1).flatten()
                b = -It.reshape(-1, 1)
                
                ATb = A.T @ b
                nu = np.linalg.pinv(ATA) @ ATb
                
                guess_vx += nu[0][0]
                guess_vy += nu[1][0]
                
                if np.linalg.norm(nu) < 0.01:
                    break
                    
            if level > 0:
                guess_vx *= 2
                guess_vy *= 2
                
        next_point[i][0][0] += guess_vx
        next_point[i][0][1] += guess_vy
        
    return next_point

def main():
    cap = cv2.VideoCapture('OPTICAL_FLOW.mp4') 
    
    ret, old_frame = cap.read()
    if not ret:
        return
        
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if p0 is not None and len(p0) > 0:
            p1 = optical_flow(old_gray, frame_gray, p0, window_size=15, max_level=2, tau=1e-4)
            
            good_new = []
            
            for i, (new, old) in enumerate(zip(p1, p0)):
                a, b = new.ravel()
                c, d = old.ravel()
                
                if 0 <= a < frame.shape[1] and 0 <= b < frame.shape[0]:
                    good_new.append(new)
                    
                    if (a - c)**2 + (b - d)**2 > 1.0:
                        frame = cv2.circle(frame, (int(a), int(b)), 5, (0, 0, 255), -1)
            
            if len(good_new) > 0:
                p0 = np.array(good_new, dtype=np.float32).reshape(-1, 1, 2)
            else:
                p0 = None
            
            if p0 is None or len(p0) < 10:
                new_features = cv2.goodFeaturesToTrack(frame_gray, mask=None, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
                if new_features is not None:
                    if p0 is not None:
                        p0 = np.vstack((p0, new_features))
                    else:
                        p0 = new_features
        else:
            p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

        cv2.imshow('Sparse Optical Flow Tracker', frame)
        
        if cv2.waitKey(30) & 0xFF == 27:
            break
            
        old_gray = frame_gray.copy()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
