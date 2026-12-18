import math
import os
import time

import numpy as np
import mediapipe as mp
import cv2 as cv
from pathlib import Path

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarkerResult, HandLandmarkerOptions, HandLandmarker, RunningMode, \
    HandLandmarksConnections

from Logic.DataUtilities.DataCollectorInterface import DataCollectorInterface
from Logic.HandLandmark.LandmarkDetectorClientInterface import LandmarkDetectorClientInterface


class LandmarkDetector(DataCollectorInterface):
    def __init__(self,
                 client: LandmarkDetectorClientInterface,
                 hand_landmarker_model_path: Path,
                 running_mode: int = 0,
                 camera_index: int = 0):

        if running_mode == 0:
            self.time_skip = 0
            self.apply_landmarks = True
        elif running_mode == 1:
            self.time_skip = 1
            self.apply_landmarks = False
        else:
            print("\033[38;2;255;165;0mRunning mode arguments must be 0 or 1, exiting...\033[0m\n")
            exit()

        self.hand_landmarker_model_path = hand_landmarker_model_path

        self.base_options = mp.tasks.BaseOptions
        self.hand_landmarker = mp.tasks.vision.HandLandmarker
        self.hand_landmarker_options = mp.tasks.vision.HandLandmarkerOptions
        self.hand_landmarker_result = mp.tasks.vision.HandLandmarkerResult
        self.vision_running_mode = mp.tasks.vision.RunningMode

        self.mp_drawing = mp.tasks.vision.drawing_utils
        self.mp_drawing_styles = mp.tasks.vision.drawing_styles
        self.hard_connections = mp.tasks.vision.HandLandmarksConnections

        self.latest_result = None

        self.client = client

        self.camera_index = camera_index

        self.running = True

    def _capture_landmarks(self,
                           current_result: HandLandmarkerResult,
                           output_image: mp.Image,
                           timestamp_ms: int):

        if not current_result.hand_world_landmarks:
            self.latest_result = current_result
            return
        else:
            # take the coordinates of the wrist
            wrist_x = current_result.hand_world_landmarks[0][0].x
            wrist_y = current_result.hand_world_landmarks[0][0].y
            wrist_z = current_result.hand_world_landmarks[0][0].z

            # take the coordinates of the middle finger mcp
            mf_mcp_x = current_result.hand_world_landmarks[0][9].x
            mf_mcp_y = current_result.hand_world_landmarks[0][9].y
            mf_mcp_z = current_result.hand_world_landmarks[0][9].z

            # calculate the Euclidean distance between mf_mcp and the wrist (taking the wrist as the origin)
            mf_mcp_to_wrist_dist = math.sqrt(
                (mf_mcp_x - wrist_x) ** 2 + (mf_mcp_y - wrist_y) ** 2 + (mf_mcp_z - wrist_z) ** 2)

            temp_array = []
            if current_result.handedness[0][0].category_name == "Right":
                temp_array.append(0)
            elif current_result.handedness[0][0].category_name == "Left":
                temp_array.append(1)
            else:
                print("CATEGORY NAME UNEXPECTED")

            for landmark in current_result.hand_world_landmarks[0]:  # I take just the first hand (because num_hands=1)
                # apply wrist-normalization apply wrist-to-middle-finger-knuckle distance normalization convert data
                # to float32 (mediapipe produces 17 decimals so a double type, hence float64) I converted at the end,
                # because np is 10 times slower than python with scalar operations: 200ns vs 20ns
                temp_array.append(np.float32((landmark.x - wrist_x) / mf_mcp_to_wrist_dist))
                temp_array.append(np.float32((landmark.y - wrist_y) / mf_mcp_to_wrist_dist))
                temp_array.append(np.float32((landmark.z - wrist_z) / mf_mcp_to_wrist_dist))

            self.latest_result = current_result
            self.client.handle_landmark(temp_array)

    # override
    def collect_data(self):

        # 0 is the camera index, if you want (have?) the second camera use 1 and so on
        cap = cv.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Cannot open camera")
            exit()

        # Create a hand landmarker instance with the live stream mode:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.abspath(self.hand_landmarker_model_path)),
            running_mode=RunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=self._capture_landmarks
        )
        with HandLandmarker.create_from_options(options) as land_marker:
            while self.running:
                # Capture frame by frame
                ret, frame = cap.read()

                # If frame is read correctly ret is True
                if not ret:
                    print("Can't receive frame (stream end?). Exiting...")
                    break

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                # Get frame in ms
                current_timestamp = int(time.time() * 1000)
                land_marker.detect_async(mp_image, current_timestamp)

                if self.apply_landmarks:
                    # Apply hand landmarks on frame
                    if self.latest_result is not None and self.latest_result.hand_landmarks:
                        for hand_landmarks in self.latest_result.hand_landmarks:
                            self.mp_drawing.draw_landmarks(
                                frame,
                                hand_landmarks,
                                HandLandmarksConnections.HAND_CONNECTIONS,
                                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                                self.mp_drawing_styles.get_default_hand_connections_style()
                            )

                # The frames are horizontally flipped, so I flip them back
                flipped_frame = cv.flip(frame, flipCode=1)

                cv.imshow('frame', flipped_frame)

                # TODO: viene rimpiazzato da un set() di running dall'esterno (quindi avremo bisogno di un setter)
                if cv.waitKey(1) == ord('q'):
                    self.running = False
                time.sleep(self.time_skip)

        # Free resources
        cap.release()
        cv.destroyAllWindows()
        self.running = True  # nel caso si volesse usare lo stesso oggetto per una seconda raccolta


"""
_capture_landmarks è settato come result_callback della classe che si occupa di rilevare gli hand landmarks dal frame,
il result_callback è chiamato in maniera asincrona. Non c'è però pericolo che mentre _capture_landmarks esegue, la 
classe che rileva gli hand landmarks nel frattempo, rilevando un altro frame, chiami in maniera asincrona un altro
call_back (portando quindi al bisogno di gestione di accesso concorrente a latest_result). Il motivo è che Google ha 
implementato un dispatcher che crea una callback queue e che quindi evita call_back concorrenti. L'implementazione 
del dispatcher è questa:
https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/core/async_result_dispatcher.py
Questo è il metodo che si occupa di mantenere in fila i call back:

def _dispatcher_loop(self) -> None:
    # The main loop for the dispatcher thread.
    while True:
      # Drain elements that are currently in the queue.
      while not self._data_queue.empty():
        packet = self._data_queue.get_nowait()
        self._process_packet(packet)

      if self._state == _DispatcherState.SHUTTING_DOWN:
        break

      try:
        # Block until the C callback writes to the pipe again
        os.read(self._pipe_read_fd, 1)
      except OSError:
        # Pipe might error during shutdown. Ignore.
        continue

Pertanto, anche se vengono elaborati ulteriori fotogrammi mentre show_result è in esecuzione, i relativi callback 
vengono accodati ed eseguiti in sequenza, anziché simultaneamente.

Oltre ciò, già che ci sono, appunto qui dove Google riporta quale posizione nella lista di landmarks
corrisponde a quale coordinata:
https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/drawing_styles/hand_landmarker/HandLandmark
"""
