"""Offline extract of the lane control calculations. No motor or ROS I/O."""
from collections import deque
import numpy as np


class StanleyController:
    image_center_x = 320.0
    pixel_to_meter = 1.9 / 650.0
    deg_to_servo_scale = 5.0 / 3.0
    deg_to_servo_offset = 0.0
    max_delta_angle = 15.0
    gain_schedule_start_speed = 4.0
    gain_schedule_end_speed = 12.0
    k_straight_low_speed = 1.0
    k_straight_high_speed = 0.65
    k_curve_low_speed = 1.20
    k_curve_high_speed = 0.90
    k_obstacle = 1.80
    adaptive_heading_weight_enabled = True
    heading_weight_low_speed = 0.30
    heading_weight_straight_high_speed = 0.18
    heading_weight_hough_high_speed = 0.14
    heading_weight_curve_high_speed = 0.30
    heading_weight_rise_alpha = 0.65
    heading_weight_fall_alpha = 0.35

    def __init__(self):
        self.current_speed = 0.0
        self.current_heading_weight = self.heading_weight = self.heading_weight_low_speed
        self.is_obstacle_detected = False
        self.curve_state = "straight"
        self.angle_buffer = deque(maxlen=1)
        self.previous = 0.0

    def step(self, center_px, heading_rad, speed, curve=False, obstacle=False, source="legacy"):
        """Replay one sample with the extracted methods, without mission overrides."""
        if not np.isfinite([center_px, heading_rad, speed]).all():
            raise ValueError("Expected finite lane position, heading and speed")
        self.current_speed = speed
        self.curve_state = "curve" if curve else "straight"
        self.is_obstacle_detected = obstacle
        self.update_scheduled_cross_track_gain()
        self.update_scheduled_heading_weight({"heading_source": source})
        raw, _, _ = self.compute_steering_angle_stanley(center_px, heading_rad, self.current_k)
        self.previous = self.smooth_angle(self.limit_angle_change(self.clamp_angle(raw), self.previous))
        return self.previous

    @staticmethod
    def clamp_angle(angle):
        return max(min(float(angle), 100.0), -100.0)

    def speed_schedule_ratio(self):
        return float(np.clip(
            (
                abs(self.current_speed)
                - self.gain_schedule_start_speed
            ) / (
                self.gain_schedule_end_speed
                - self.gain_schedule_start_speed
            ),
            0.0,
            1.0,
        ))

    def compute_steering_angle_stanley(
            self, lane_center_x, lane_angle_rad, k):
        cte_pixel = float(lane_center_x) - self.image_center_x
        cte = cte_pixel * self.pixel_to_meter
        heading_error = float(lane_angle_rad)
        raw_cte_term = np.arctan2(k * cte, 3.0)
        heading_term = self.current_heading_weight * heading_error
        cte_term = raw_cte_term
        heading_cte_conflict = heading_term * raw_cte_term < 0.0
        self.last_raw_cte_term = float(raw_cte_term)
        self.last_heading_cte_conflict = bool(heading_cte_conflict)
        steering_angle_rad = heading_term + cte_term
        servo_angle = (
            np.degrees(steering_angle_rad) * self.deg_to_servo_scale
            + self.deg_to_servo_offset
        )
        return servo_angle, heading_error, cte_term

    def limit_angle_change(self, current, last):
        delta = float(current) - float(last)
        delta = max(-self.max_delta_angle, min(self.max_delta_angle, delta))
        return float(last) + delta

    def smooth_angle(self, new_angle):
        self.angle_buffer.append(float(new_angle))
        return sum(self.angle_buffer) / len(self.angle_buffer)

    def update_scheduled_cross_track_gain(self):
        """Update Stanley CTE gain without changing its fixed denominator."""
        speed_ratio = self.speed_schedule_ratio()
        if self.is_obstacle_detected:
            self.current_k = self.k_obstacle
        elif self.curve_state.strip().lower() == 'curve':
            self.current_k = float(np.interp(
                speed_ratio,
                [0.0, 1.0],
                [self.k_curve_low_speed, self.k_curve_high_speed],
            ))
        else:
            self.current_k = float(np.interp(
                speed_ratio,
                [0.0, 1.0],
                [self.k_straight_low_speed,
                 self.k_straight_high_speed],
            ))
        return speed_ratio

    def update_scheduled_heading_weight(self, metadata=None):
        """Damp only straight heading noise and recover curve authority fast."""
        if not self.adaptive_heading_weight_enabled:
            self.current_heading_weight = self.heading_weight
            return self.current_heading_weight

        metadata = metadata or self.default_control_metadata()
        speed_ratio = self.speed_schedule_ratio()
        straight_weight = float(np.interp(
            speed_ratio,
            [0.0, 1.0],
            [self.heading_weight_low_speed,
             self.heading_weight_straight_high_speed],
        ))
        hough_weight = float(np.interp(
            speed_ratio,
            [0.0, 1.0],
            [self.heading_weight_low_speed,
             self.heading_weight_hough_high_speed],
        ))
        curve_weight = float(np.interp(
            speed_ratio,
            [0.0, 1.0],
            [self.heading_weight_low_speed,
             self.heading_weight_curve_high_speed],
        ))

        curve_state = str(metadata.get(
            'curve_state', self.curve_state)).strip().lower()
        heading_source = str(metadata.get(
            'heading_source', 'legacy')).strip().lower()
        severity = float(np.clip(
            metadata.get('curvature_severity', 0.0), 0.0, 1.0))
        if curve_state == 'curve':
            # A confirmed curve gets full curve heading authority.
            severity = 1.0
        target_weight = (
            straight_weight
            + (curve_weight - straight_weight) * severity
        )
        if heading_source == 'hough' and curve_state != 'curve':
            target_weight = min(target_weight, hough_weight)
        alpha = (
            self.heading_weight_rise_alpha
            if target_weight > self.current_heading_weight
            else self.heading_weight_fall_alpha
        )
        self.current_heading_weight += alpha * (
            target_weight - self.current_heading_weight)
        return self.current_heading_weight
