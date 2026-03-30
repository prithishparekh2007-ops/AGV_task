import cv2
import numpy as np
import pybullet as p
import time
from simulation_setup import setup_simulation

class VisualPotentialFieldController:
    def __init__(self, car_id, steering_joints, motor_joints, width=320, height=240):
        self.car_id = car_id
        self.steering_joints = steering_joints
        self.motor_joints = motor_joints
        self.width = width
        self.height = height
        self.fov = 60
        self.aspect = self.width / self.height
        self.near = 0.1
        self.far = 100.0
        
        self.lk_params = dict(
            winSize=(25, 25),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.feature_params = dict(
            maxCorners=150,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )

        self.prev_gray = None
        self.prev_points = None
        self.current_steering = 0.0

    def get_camera_image(self):
        pos, orn = p.getBasePositionAndOrientation(self.car_id)
        rot_matrix = p.getMatrixFromQuaternion(orn)
        rot_matrix = np.array(rot_matrix).reshape(3, 3)
        
        camera_offset = np.array([0.5, 0.0, 0.5])
        camera_pos = pos + rot_matrix.dot(camera_offset)
        target_offset = np.array([5.0, 0.0, 0.0])
        camera_target = camera_pos + rot_matrix.dot(target_offset)
        up_vector = rot_matrix.dot(np.array([0, 0, 1]))
        
        view_matrix = p.computeViewMatrix(camera_pos, camera_target, up_vector)
        proj_matrix = p.computeProjectionMatrixFOV(self.fov, self.aspect, self.near, self.far)
        
        img_arr = p.getCameraImage(self.width, self.height, view_matrix, proj_matrix)
        rgba = np.reshape(img_arr[2], (self.height, self.width, 4))
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return bgr, gray

    def compute_control(self, bgr, gray):
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_points = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
            return self.current_steering
            
        if self.prev_points is not None and len(self.prev_points) > 0:
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None, **self.lk_params
            )

            good_new = next_points[status == 1]
            good_old = self.prev_points[status == 1]
            flow_vectors = good_new - good_old
            
            obs_x_sum = 0
            weight_sum = 0
            
            for pt, vec in zip(good_old, flow_vectors):
                x, y = pt.ravel()
                vx, vy = vec.ravel()
                mag = np.sqrt(vx**2 + vy**2)
                
                if mag > 1.0:
                    dist = np.sqrt((x - self.width/2)**2 + (y - self.height)**2)
                    ttc = dist / mag
                    
                    if 0 < ttc < 30:
                        weight = 1.0 / ttc
                        obs_x_sum += x * weight
                        weight_sum += weight

            if weight_sum > 0:
                avg_obs_x = obs_x_sum / weight_sum
                center_x = self.width / 2
                offset = avg_obs_x - center_x
                
                if abs(offset) < 20:
                    offset = -20.0 
                
                target_steering = (offset / center_x) * 0.25 
            else:
                target_steering = 0.0
                
            self.current_steering += (target_steering - self.current_steering) * 0.4
            self.current_steering = np.clip(self.current_steering, -0.4, 0.4)
                
            self.prev_points = good_new.reshape(-1, 1, 2)
            if len(self.prev_points) < 30:
                self.prev_points = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
                
        self.prev_gray = gray
        return self.current_steering

    def drive(self):
        for j in self.motor_joints:
            p.setJointMotorControl2(
                self.car_id, j, p.VELOCITY_CONTROL, targetVelocity=8.0, force=1000
            )

        bgr, gray = self.get_camera_image()
        steering_angle = self.compute_control(bgr, gray)
        
        for j in self.steering_joints:
            p.setJointMotorControl2(
                self.car_id, j, p.POSITION_CONTROL, targetPosition=steering_angle
            )

if __name__ == "__main__":
    car_id, steer_j, motor_j = setup_simulation(gui=True)
    agent = VisualPotentialFieldController(car_id, steer_j, motor_j)
    dt = 1.0 / 60.0

    try:
        while True:
            agent.drive()
            p.stepSimulation()
            time.sleep(dt)
    except KeyboardInterrupt:
        p.disconnect()
