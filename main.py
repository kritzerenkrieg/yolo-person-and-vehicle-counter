from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import cv2
import numpy as np
import time
import json

PERSON = 0
MOTORCYCLE = 3
CAR = 2

# =========================
# LOAD CONFIG
# =========================
with open('config.json', 'r') as f:
    config = json.load(f)

# Extract config values
MAX_MISSING_FRAMES = config['tracking']['max_missing_frames']
STANDARD_WIDTH = config['video']['standard_width']
STANDARD_HEIGHT = config['video']['standard_height']

model = YOLO(config['model']['path'])

# =========================
# GEOMETRY
# =========================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter
    return inter / union if union > 0 else 0

def overlap_ratio(inner, outer):    
    xA = max(inner[0], outer[0])
    yA = max(inner[1], outer[1])
    xB = min(inner[2], outer[2])
    yB = min(inner[3], outer[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    inner_area = (inner[2] - inner[0]) * (inner[3] - inner[1])

    return inter / inner_area if inner_area > 0 else 0

def containment_ratio(inner, outer):
    xA = max(inner[0], outer[0])
    yA = max(inner[1], outer[1])
    xB = min(inner[2], outer[2])
    yB = min(inner[3], outer[3])

    inter = max(0, xB - xA) * max(0, yB - yA)
    inner_area = (inner[2] - inner[0]) * (inner[3] - inner[1])

    return inter / inner_area if inner_area > 0 else 0

def get_centroid(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def get_bottom_center(box):
    """Get the bottom center point of a bounding box"""
    return ((box[0] + box[2]) / 2, box[3])

def ccw(A, B, C):
    """Check if three points are counter-clockwise"""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def line_intersect(A, B, C, D):
    """Check if line segment AB intersects with line segment CD"""
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

def get_line_side(point, line_start, line_end):
    """Determine which side of a line a point is on"""
    return ((line_end[0] - line_start[0]) * (point[1] - line_start[1]) - 
            (line_end[1] - line_start[1]) * (point[0] - line_start[0]))

def is_in_zone(box, zones, zone_type=None):
    """Check if a bounding box center is inside any zone (polygon) of specified type"""
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    
    for zone in zones:
        if not zone.get('enabled', True):
            continue
        
        # Filter by zone type if specified
        if zone_type and zone.get('type') != zone_type:
            continue
        
        points = np.array(zone['points'], dtype=np.int32)
        result = cv2.pointPolygonTest(points, (center_x, center_y), False)
        if result >= 0:
            return True, zone['name']
    
    return False, None

def check_person_above_bike(person_box, bike_box, threshold=0.75):
    """
    Check if person is above bike and overlaps with the upper line of bike bounding box.
    """
    person_top = person_box[1]
    bike_top = bike_box[1]
    
    if person_top > bike_top:
        return False
    
    bike_left = bike_box[0]
    bike_right = bike_box[2]
    bike_top_line_length = bike_right - bike_left
    
    person_left = person_box[0]
    person_right = person_box[2]
    
    overlap_left = max(person_left, bike_left)
    overlap_right = min(person_right, bike_right)
    overlap_length = max(0, overlap_right - overlap_left)
    
    if bike_top_line_length == 0:
        return False
    
    overlap_ratio = overlap_length / bike_top_line_length
    
    return overlap_ratio >= threshold

def check_rider_below_person(person_box, rider_box, threshold=0.75):
    """
    Check if rider (below) overlaps with the bottom border of person above.
    The rider's top bounding box should overlap at least threshold% of person's bottom border.
    """
    person_bottom = person_box[3]
    rider_top = rider_box[1]
    
    # Rider should be below the person
    if rider_top > person_bottom:
        return False
    
    # Calculate person's bottom border length
    person_left = person_box[0]
    person_right = person_box[2]
    person_bottom_line_length = person_right - person_left
    
    # Calculate rider's top border position
    rider_left = rider_box[0]
    rider_right = rider_box[2]
    
    # Calculate overlap between rider's horizontal span and person's bottom border
    overlap_left = max(person_left, rider_left)
    overlap_right = min(person_right, rider_right)
    overlap_length = max(0, overlap_right - overlap_left)
    
    if person_bottom_line_length == 0:
        return False
    
    overlap_ratio = overlap_length / person_bottom_line_length
    
    return overlap_ratio >= threshold


# =========================
# INPUT SOURCE
# =========================
input_source_type = config['video'].get('input_source', 'file')
if input_source_type == 'device':
    input_source = config['video'].get('camera_index', 0)
elif input_source_type == 'rtsp':
    input_source = config['video'].get('rtsp_url', '')
else:  # file
    input_source = config['video']['input_path']

# =========================
# TRACKING
# =========================
results = model.track(
    input_source,
    classes=[PERSON, MOTORCYCLE, CAR],
    persist=True,
    stream=True,
    conf=config['model']['conf_threshold'],
    iou=config['model']['iou_threshold'],
    tracker=config['model']['tracker'],
    max_det=config['model']['max_detections']
)

# =========================
# STATE (TTL-SAFE)
# =========================
frame_idx = 0
last_seen = {}
last_seen_motorcycles = {}
last_seen_cars = {}
riding_people_ids = set()
child_people_ids = set()  # Confirmed children
child_candidate_frames = {}  # Track frames person has small box: {pid: frame_count}
adult_candidate_frames = {}  # Track frames person has large box: {pid: frame_count}
passenger_candidate_frames = {}  # Track frames person detected as passenger: {pid: frame_count}
age_history = {}  # Track age classification history: {pid: {'child': count, 'adult': count}}
entered_as_child = {}  # Track if person entered as child: {pid: True/False}
last_seen_for_decision = {}  # Track frames after last seen for permanent decision: {pid: frame_count}
prev_centroids = {}
prev_motorcycle_centroids = {}
prev_car_centroids = {}
rider_positions = {}
motorcycle_positions = {}
car_positions = {}
recent_person_positions = {}
recent_motorcycle_positions = {}
recent_car_positions = {}

line_counts = {}
for line in config['lines']:
    line_counts[line['name']] = {
        'walker_in': 0,
        'walker_out': 0,
        'child_in': 0,
        'child_out': 0,
        'adult_in': 0,
        'adult_out': 0,
        'rider_in': 0,
        'rider_out': 0,
        'motorcycle_in': 0,
        'motorcycle_out': 0,
        'car_in': 0,
        'car_out': 0
    }
counted_crossings = {}
counted_motorcycle_crossings = {}
counted_car_crossings = {}

video_writer = None
video_fps = None
output_id = int(time.time())
output_path = f"outputs/output{output_id}.mp4"

try:
    for r in results:
        frame_idx += 1

        if r.boxes.id is None:
            continue

        frame = r.orig_img.copy()
        
        orig_h, orig_w = frame.shape[:2]
        frame = cv2.resize(frame, (STANDARD_WIDTH, STANDARD_HEIGHT))
        
        scale_x = STANDARD_WIDTH / orig_w
        scale_y = STANDARD_HEIGHT / orig_h

        if video_writer is None:
            # Get original FPS from input source
            if input_source_type in ['device', 'rtsp']:
                video_fps = 30.0  # Default for camera/rtsp
            else:
                cap = cv2.VideoCapture(input_source)
                video_fps = cap.get(cv2.CAP_PROP_FPS)
                if video_fps == 0 or video_fps is None:
                    video_fps = 30.0  # Fallback FPS
                cap.release()
            
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                output_path, fourcc, video_fps, (STANDARD_WIDTH, STANDARD_HEIGHT)
            )

        annotator = Annotator(frame, line_width=2, font_size=0.4)

        boxes = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        ids = r.boxes.id.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        persons = []
        vehicles = []
        motorcycles = []
        cars = []

        for box, cls, pid, conf in zip(boxes, classes, ids, confs):
            if cls == PERSON:
                persons.append((box, pid, conf))
                last_seen[pid] = frame_idx
                recent_person_positions[pid] = (box, frame_idx)
            elif cls == MOTORCYCLE:
                vehicles.append((box, conf))
                motorcycles.append((box, pid, conf))
                last_seen_motorcycles[pid] = frame_idx
                recent_motorcycle_positions[pid] = (box, frame_idx)
            elif cls == CAR:
                cars.append((box, pid, conf))
                last_seen_cars[pid] = frame_idx
                recent_car_positions[pid] = (box, frame_idx)

        # TTL cleanup
        expired_ids = [pid for pid, last in last_seen.items() if frame_idx - last > MAX_MISSING_FRAMES]
        for pid in expired_ids:
            # Apply majority vote when ID expires
            if pid in age_history:
                child_count = age_history[pid]['child']
                adult_count = age_history[pid]['adult']
                # Determine final classification based on majority
                final_is_child = child_count > adult_count
                # Update entered_as_child with final decision
                entered_as_child[pid] = final_is_child
            
            last_seen.pop(pid, None)
            riding_people_ids.discard(pid)
            child_people_ids.discard(pid)
            child_candidate_frames.pop(pid, None)
            adult_candidate_frames.pop(pid, None)
            passenger_candidate_frames.pop(pid, None)
            prev_centroids.pop(pid, None)
            # Start tracking for permanent decision
            if pid not in last_seen_for_decision:
                last_seen_for_decision[pid] = 0
        
        # Track IDs for permanent decision after exit
        tracking_frames = config['age_detection']['tracking_frames_after_exit']
        ids_to_remove = []
        for pid in list(last_seen_for_decision.keys()):
            last_seen_for_decision[pid] += 1
            if last_seen_for_decision[pid] >= tracking_frames:
                # Permanent decision - remove from all tracking
                entered_as_child.pop(pid, None)
                age_history.pop(pid, None)
                ids_to_remove.append(pid)
        
        for pid in ids_to_remove:
            last_seen_for_decision.pop(pid, None)
        
        expired_motorcycle_ids = [mid for mid, last in last_seen_motorcycles.items() if frame_idx - last > MAX_MISSING_FRAMES]
        for mid in expired_motorcycle_ids:
            last_seen_motorcycles.pop(mid, None)
            prev_motorcycle_centroids.pop(mid, None)
        
        expired_car_ids = [cid for cid, last in last_seen_cars.items() if frame_idx - last > MAX_MISSING_FRAMES]
        for cid in expired_car_ids:
            last_seen_cars.pop(cid, None)
            prev_car_centroids.pop(cid, None)
        
        old_crossings = [key for key in counted_crossings.keys() if key[0] not in last_seen]
        for key in old_crossings:
            counted_crossings.pop(key, None)
        
        old_motorcycle_crossings = [key for key in counted_motorcycle_crossings.keys() if key[0] not in last_seen_motorcycles]
        for key in old_motorcycle_crossings:
            counted_motorcycle_crossings.pop(key, None)
        
        old_car_crossings = [key for key in counted_car_crossings.keys() if key[0] not in last_seen_cars]
        for key in old_car_crossings:
            counted_car_crossings.pop(key, None)
        
        old_positions = [pos for pos, (_, last_frame) in rider_positions.items() if frame_idx - last_frame > 90]
        for pos in old_positions:
            rider_positions.pop(pos, None)
        
        old_motorcycle_positions = [pos for pos, (_, last_frame) in motorcycle_positions.items() if frame_idx - last_frame > 90]
        for pos in old_motorcycle_positions:
            motorcycle_positions.pop(pos, None)
        
        old_car_positions = [pos for pos, (_, last_frame) in car_positions.items() if frame_idx - last_frame > 90]
        for pos in old_car_positions:
            car_positions.pop(pos, None)
        
        old_recent_persons = [pid for pid, (_, last_frame) in recent_person_positions.items() if frame_idx - last_frame > MAX_MISSING_FRAMES + 120]
        for pid in old_recent_persons:
            recent_person_positions.pop(pid, None)
        
        old_recent_motorcycles = [mid for mid, (_, last_frame) in recent_motorcycle_positions.items() if frame_idx - last_frame > MAX_MISSING_FRAMES + 120]
        for mid in old_recent_motorcycles:
            recent_motorcycle_positions.pop(mid, None)
        
        old_recent_cars = [cid for cid, (_, last_frame) in recent_car_positions.items() if frame_idx - last_frame > MAX_MISSING_FRAMES + 120]
        for cid in old_recent_cars:
            recent_car_positions.pop(cid, None)

        # Person duplicate suppression - COMMENTED OUT to improve crowded detection
        # This was preventing detection of persons in crowds when they overlap
        filtered_persons = []
        for i, (box_i, pid_i, conf_i) in enumerate(persons):
            # suppressed = False
            # 
            # if not suppressed:
            #     for old_pid, (old_box, last_frame) in recent_person_positions.items():
            #         if old_pid == pid_i:
            #             continue
            #         
            #         grace_period = MAX_MISSING_FRAMES + config['tracking']['duplicate_id_grace_period_frames']
            #         if frame_idx - last_frame <= grace_period:
            #             old_still_exists = any(pid == old_pid for _, pid, _ in persons)
            #             
            #             if not old_still_exists:
            #                 iou_threshold = config['tracking']['person_iou_overlap_threshold']
            #                 if iou(box_i, old_box) >= iou_threshold:
            #                     suppressed = True
            #                     last_seen.pop(pid_i, None)
            #                     riding_people_ids.discard(pid_i)
            #                     prev_centroids.pop(pid_i, None)
            #                     recent_person_positions.pop(pid_i, None)
            #                     break
            # 
            # if not suppressed:
            #     filtered_persons.append((box_i, pid_i, conf_i))
            
            # Simply add all detected persons without suppression
            filtered_persons.append((box_i, pid_i, conf_i))

        # Motorcycle duplicate suppression
        filtered_motorcycles = []
        for i, (box_i, mid_i, conf_i) in enumerate(motorcycles):
            suppressed = False
            for j, (box_j, mid_j, conf_j) in enumerate(motorcycles):
                if i == j:
                    continue
                motorcycle_iou = config['suppression']['motorcycle_same_frame_iou']
                if iou(box_i, box_j) >= motorcycle_iou:
                    if conf_i < conf_j:
                        suppressed = True
                        break
                    elif conf_i == conf_j:
                        area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
                        area_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1])
                        if area_i < area_j:
                            suppressed = True
                            break
            if not suppressed:
                filtered_motorcycles.append((box_i, mid_i, conf_i))

        # Car duplicate suppression
        filtered_cars = []
        for i, (box_i, cid_i, conf_i) in enumerate(cars):
            suppressed = False
            for j, (box_j, cid_j, conf_j) in enumerate(cars):
                if i == j:
                    continue
                car_iou = config['suppression'].get('car_same_frame_iou', 0.5)
                if iou(box_i, box_j) >= car_iou:
                    if conf_i < conf_j:
                        suppressed = True
                        break
                    elif conf_i == conf_j:
                        area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
                        area_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1])
                        if area_i < area_j:
                            suppressed = True
                            break
            if not suppressed:
                filtered_cars.append((box_i, cid_i, conf_i))

        # Draw vehicles
        for m_box, mid, m_conf in filtered_motorcycles:
            annotator.box_label(m_box, f"motorcycle {int(mid)} {m_conf:.2f}", color=(0, 165, 255))
        
        for c_box, cid, c_conf in filtered_cars:
            annotator.box_label(c_box, f"car {int(cid)} {c_conf:.2f}", color=(255, 165, 0))

        # Process persons
        for p_box, pid, conf in filtered_persons:
            riding = pid in riding_people_ids
            is_child = pid in child_people_ids
            bottom_center = get_bottom_center(p_box)
            
            # Age detection (only for non-riders)
            if not riding:
                in_age_zone, zone_name = is_in_zone(p_box, config['zones'], 'age_detection')
                if in_age_zone:
                    # Calculate box height
                    box_height = p_box[3] - p_box[1]
                    
                    # Single threshold for height detection
                    child_threshold = config['age_detection']['height_threshold']
                    confirmation_frames = config['age_detection']['confirmation_frames']
                    
                    if box_height < child_threshold:
                        # Small box detected - increment child candidate frames
                        if pid not in child_candidate_frames:
                            child_candidate_frames[pid] = 0
                        child_candidate_frames[pid] += 1
                        
                        # Reset adult candidate frames
                        adult_candidate_frames[pid] = 0
                        
                        # Confirm as child after threshold frames
                        if child_candidate_frames[pid] >= confirmation_frames:
                            is_child = True
                            child_people_ids.add(pid)
                            # Track that this person entered as child
                            entered_as_child[pid] = True
                            
                            # Record in age history
                            if pid not in age_history:
                                age_history[pid] = {'child': 0, 'adult': 0}
                            age_history[pid]['child'] += 1
                    else:
                        # Large box detected - increment adult candidate frames
                        if pid not in adult_candidate_frames:
                            adult_candidate_frames[pid] = 0
                        adult_candidate_frames[pid] += 1
                        
                        # Reset child candidate frames
                        child_candidate_frames[pid] = 0
                        
                        # If currently marked as child, check if should revert to adult
                        if is_child and adult_candidate_frames[pid] >= confirmation_frames:
                            # Revert to adult after consistent large height
                            is_child = False
                            child_people_ids.discard(pid)
                            entered_as_child[pid] = False
                        
                        # If not already marked as child, mark as adult
                        if pid not in entered_as_child:
                            entered_as_child[pid] = False
                        
                        # Record in age history if confirmed as adult
                        if pid in entered_as_child and not entered_as_child[pid]:
                            if pid not in age_history:
                                age_history[pid] = {'child': 0, 'adult': 0}
                            age_history[pid]['adult'] += 1
            
            # Rider detection
                in_zone, zone_name = is_in_zone(p_box, config['zones'], 'rider_detection')
                if in_zone:
                    for v_box, _ in vehicles:
                        if check_person_above_bike(p_box, v_box, threshold=0.75):
                            riding = True
                            riding_people_ids.add(pid)
                            grid_size = config['tracking']['spatial_grid_size']
                            grid_pos = (int(bottom_center[0] / grid_size) * grid_size, int(bottom_center[1] / grid_size) * grid_size)
                            rider_positions[grid_pos] = (pid, frame_idx)
                            break
                    
                    # Check if person is above another rider (passenger detection)
                    if not riding:
                        passenger_detected = False
                        for o_box, o_pid, _ in filtered_persons:
                            if o_pid in riding_people_ids and o_pid != pid:
                                # Check if rider (below) covers 75% of this person's bottom border
                                if check_rider_below_person(p_box, o_box, threshold=0.75):
                                    passenger_detected = True
                                    break
                        
                        if passenger_detected:
                            # Increment passenger candidate frames
                            if pid not in passenger_candidate_frames:
                                passenger_candidate_frames[pid] = 0
                            passenger_candidate_frames[pid] += 1
                            
                            # Confirm as rider after 30 frames
                            if passenger_candidate_frames[pid] >= 30:
                                riding = True
                                riding_people_ids.add(pid)
                                grid_size = config['tracking']['spatial_grid_size']
                                grid_pos = (int(bottom_center[0] / grid_size) * grid_size, int(bottom_center[1] / grid_size) * grid_size)
                                rider_positions[grid_pos] = (pid, frame_idx)
                        else:
                            # Reset passenger candidate frames if not detected
                            passenger_candidate_frames[pid] = 0
            
            if riding:
                grid_size = config['tracking']['spatial_grid_size']
                grid_pos = (int(bottom_center[0] / grid_size) * grid_size, int(bottom_center[1] / grid_size) * grid_size)
                
                duplicate_found = False
                time_window = config['tracking']['spatial_time_window_frames']
                distance_threshold = config['tracking']['spatial_distance_threshold']
                for existing_pos, (existing_pid, last_frame) in list(rider_positions.items()):
                    if frame_idx - last_frame < time_window:
                        distance = ((grid_pos[0] - existing_pos[0])**2 + (grid_pos[1] - existing_pos[1])**2)**0.5
                        if distance < distance_threshold and existing_pid != pid:
                            duplicate_found = True
                            break
                
                if not duplicate_found:
                    rider_positions[grid_pos] = (pid, frame_idx)

            # COMMENTED OUT: This was preventing detection of walkers near riders in crowds
            # if not riding:
            #     for o_box, o_pid, _ in filtered_persons:
            #         if o_pid in riding_people_ids and o_pid != pid:
            #             if overlap_ratio(p_box, o_box) >= 0.80:
            #                 riding = True
            #                 riding_people_ids.add(pid)
            #                 break

            color = (0, 255, 0) if riding else (0, 0, 0)  # Green for riders, Black for walkers
            label = f"person {int(pid)} {conf:.2f}"
            if not riding:
                # Check if age has been determined
                if pid in entered_as_child:
                    if entered_as_child[pid]:
                        label = f"child {int(pid)} {conf:.2f}"
                        color = (255, 128, 0)  # Orange for children
                    else:
                        label = f"adult {int(pid)} {conf:.2f}"
                        color = (255, 0, 0)  # Red for adults
                # else: remains as "person" with black color (undetermined)
            annotator.box_label(p_box, label, color=color)
            
            # Line crossing detection
            if pid in prev_centroids:
                prev_point = prev_centroids[pid]
                
                for line_cfg in config['lines']:
                    line_name = line_cfg['name']
                    line_start = tuple(line_cfg['start'])
                    line_end = tuple(line_cfg['end'])
                    in_direction = line_cfg.get('in_direction', 'down')
                    
                    if line_intersect(prev_point, bottom_center, line_start, line_end):
                        crossing_key = (pid, line_name)
                        
                        if crossing_key not in counted_crossings:
                            side_before = get_line_side(prev_point, line_start, line_end)
                            side_after = get_line_side(bottom_center, line_start, line_end)
                            
                            is_in = False
                            if in_direction == 'down':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'up':
                                is_in = side_before > 0 and side_after < 0
                            elif in_direction == 'right':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'left':
                                is_in = side_before > 0 and side_after < 0
                            
                            direction = 'in' if is_in else 'out'
                            counted_crossings[crossing_key] = direction
                            
                            if riding:
                                if is_in:
                                    line_counts[line_name]['rider_in'] += 1
                                else:
                                    line_counts[line_name]['rider_out'] += 1
                            else:
                                # Count all walkers
                                if is_in:
                                    line_counts[line_name]['walker_in'] += 1
                                else:
                                    line_counts[line_name]['walker_out'] += 1
                                
                                # Use final classification from entered_as_child (set when ID expired)
                                # This ensures consistent counting based on majority vote across entire tracking
                                count_as_child = False
                                if pid in entered_as_child:
                                    count_as_child = entered_as_child[pid]
                                elif is_child:
                                    # If not yet finalized, use current state (for active tracking)
                                    count_as_child = True
                                
                                # Count based on classification
                                if count_as_child:
                                    if is_in:
                                        line_counts[line_name]['child_in'] += 1
                                    else:
                                        line_counts[line_name]['child_out'] += 1
                                else:
                                    if is_in:
                                        line_counts[line_name]['adult_in'] += 1
                                    else:
                                        line_counts[line_name]['adult_out'] += 1
            
            prev_centroids[pid] = bottom_center
        
        # Process motorcycles for line crossing
        for m_box, mid, conf in filtered_motorcycles:
            bottom_center = get_bottom_center(m_box)
            
            grid_size = config['tracking']['spatial_grid_size']
            grid_pos = (int(bottom_center[0] / grid_size) * grid_size, int(bottom_center[1] / grid_size) * grid_size)
            is_duplicate = False
            
            time_window = config['tracking']['spatial_time_window_frames']
            distance_threshold = config['tracking']['spatial_distance_threshold']
            for existing_pos, (existing_mid, last_frame) in list(motorcycle_positions.items()):
                if frame_idx - last_frame < time_window:
                    distance = ((grid_pos[0] - existing_pos[0])**2 + (grid_pos[1] - existing_pos[1])**2)**0.5
                    if distance < distance_threshold and existing_mid != mid:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                motorcycle_positions[grid_pos] = (mid, frame_idx)
            
            if mid in prev_motorcycle_centroids:
                prev_point = prev_motorcycle_centroids[mid]
                
                for line_cfg in config['lines']:
                    line_name = line_cfg['name']
                    line_start = tuple(line_cfg['start'])
                    line_end = tuple(line_cfg['end'])
                    in_direction = line_cfg.get('in_direction', 'down')
                    
                    if line_intersect(prev_point, bottom_center, line_start, line_end):
                        crossing_key = (mid, line_name)
                        
                        if crossing_key not in counted_motorcycle_crossings:
                            side_before = get_line_side(prev_point, line_start, line_end)
                            side_after = get_line_side(bottom_center, line_start, line_end)
                            
                            is_in = False
                            if in_direction == 'down':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'up':
                                is_in = side_before > 0 and side_after < 0
                            elif in_direction == 'right':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'left':
                                is_in = side_before > 0 and side_after < 0
                            
                            direction = 'in' if is_in else 'out'
                            counted_motorcycle_crossings[crossing_key] = direction
                            
                            if is_in:
                                line_counts[line_name]['motorcycle_in'] += 1
                            else:
                                line_counts[line_name]['motorcycle_out'] += 1
            
            prev_motorcycle_centroids[mid] = bottom_center
        
        # Process cars for line crossing
        for c_box, cid, conf in filtered_cars:
            bottom_center = get_bottom_center(c_box)
            
            grid_size = config['tracking']['spatial_grid_size']
            grid_pos = (int(bottom_center[0] / grid_size) * grid_size, int(bottom_center[1] / grid_size) * grid_size)
            is_duplicate = False
            
            time_window = config['tracking']['spatial_time_window_frames']
            distance_threshold = config['tracking']['spatial_distance_threshold']
            for existing_pos, (existing_cid, last_frame) in list(car_positions.items()):
                if frame_idx - last_frame < time_window:
                    distance = ((grid_pos[0] - existing_pos[0])**2 + (grid_pos[1] - existing_pos[1])**2)**0.5
                    if distance < distance_threshold and existing_cid != cid:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                car_positions[grid_pos] = (cid, frame_idx)
            
            if cid in prev_car_centroids:
                prev_point = prev_car_centroids[cid]
                
                for line_cfg in config['lines']:
                    line_name = line_cfg['name']
                    line_start = tuple(line_cfg['start'])
                    line_end = tuple(line_cfg['end'])
                    in_direction = line_cfg.get('in_direction', 'down')
                    
                    if line_intersect(prev_point, bottom_center, line_start, line_end):
                        crossing_key = (cid, line_name)
                        
                        if crossing_key not in counted_car_crossings:
                            side_before = get_line_side(prev_point, line_start, line_end)
                            side_after = get_line_side(bottom_center, line_start, line_end)
                            
                            is_in = False
                            if in_direction == 'down':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'up':
                                is_in = side_before > 0 and side_after < 0
                            elif in_direction == 'right':
                                is_in = side_before < 0 and side_after > 0
                            elif in_direction == 'left':
                                is_in = side_before > 0 and side_after < 0
                            
                            direction = 'in' if is_in else 'out'
                            counted_car_crossings[crossing_key] = direction
                            
                            if is_in:
                                line_counts[line_name]['car_in'] += 1
                            else:
                                line_counts[line_name]['car_out'] += 1
            
            prev_car_centroids[cid] = bottom_center

        # Draw zones
        for zone in config.get('zones', []):
            if zone.get('enabled', True):
                zone_name = zone.get('name', 'zone')
                zone_type = zone.get('type', 'unknown')
                points = np.array(zone['points'], dtype=np.int32)
                
                # Different colors for different zone types
                zone_colors = {
                    'rider_detection': (255, 0, 255),  # Magenta
                    'age_detection': (255, 165, 0),    # Orange
                    'counting': (0, 255, 0),           # Green
                    'restricted': (0, 0, 255),         # Red
                    'monitoring': (255, 255, 0)        # Cyan
                }
                color = zone_colors.get(zone_type, (128, 128, 128))  # Gray default
                
                cv2.polylines(frame, [points], True, color, 2)
                label = f"{zone_name} ({zone_type})"
                cv2.putText(frame, label, (points[0][0], points[0][1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw counting lines
        for line_cfg in config['lines']:
            line_start = tuple(line_cfg['start'])
            line_end = tuple(line_cfg['end'])
            line_color = tuple(line_cfg.get('color', [0, 255, 255]))
            cv2.line(frame, line_start, line_end, line_color, 3)
            
            text_pos = (line_start[0], line_start[1] - 10)
            cv2.putText(frame, line_cfg['name'], text_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 2)
        
        # Display counts
        y_offset = 30
        for line_name, counts in line_counts.items():
            text = f"{line_name} - P:{counts['walker_in']}/{counts['walker_out']} C:{counts['child_in']}/{counts['child_out']} A:{counts['adult_in']}/{counts['adult_out']} R:{counts['rider_in']}/{counts['rider_out']} M:{counts['motorcycle_in']}/{counts['motorcycle_out']} Car:{counts['car_in']}/{counts['car_out']}"
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            y_offset += 20

        cv2.imshow("YOLO Tracking", frame)
        video_writer.write(frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

except KeyboardInterrupt:
    print("Interrupted — saving video")

finally:
    if video_writer is not None:
        video_writer.release()
    cv2.destroyAllWindows()

print("Saved video:", output_path)
print("\nLine crossing counts:")
for line_name, counts in line_counts.items():
    print(f"  {line_name}:")
    print(f"    Walkers  - In: {counts['walker_in']:3d}, Out: {counts['walker_out']:3d}")
    print(f"      Children - In: {counts['child_in']:3d}, Out: {counts['child_out']:3d}")
    print(f"      Adults   - In: {counts['adult_in']:3d}, Out: {counts['adult_out']:3d}")
    print(f"    Riders   - In: {counts['rider_in']:3d}, Out: {counts['rider_out']:3d}")
    print(f"    Motorcycles - In: {counts['motorcycle_in']:3d}, Out: {counts['motorcycle_out']:3d}")
    print(f"    Cars     - In: {counts['car_in']:3d}, Out: {counts['car_out']:3d}")
