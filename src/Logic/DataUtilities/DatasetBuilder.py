import csv
import json
import re
from pathlib import Path

from Logic.DataUtilities.DataCollectorInterface import DataCollectorInterface
from Logic.HandLandmark.LandmarkDetectorClientInterface import LandmarkDetectorClientInterface


class DatasetBuilder(LandmarkDetectorClientInterface):
    def __init__(self,
                 gestures_encoding_path: Path,
                 gesture_name: str,
                 csv_training_dataset_path: Path,
                 representation_quotas_path: Path,
                 field_names: [str]):

        self.capture_gesture_counter = 0

        self.gestures_encoding_path = gestures_encoding_path
        self.gesture_name = gesture_name
        with open(self.gestures_encoding_path, "r", encoding="utf-8") as file:
            gestures_encoding_json = json.load(file)
        self.gesture_encoding = [gestures_encoding_json[gesture_name]]
        self.field_names = field_names

        self.csv_training_dataset_path = csv_training_dataset_path
        self.representation_quotas_path = representation_quotas_path

        self.result_array = []

        self.data_collector = None

    # override
    def handle_landmark(self, normalized_hand_landmark: []):
        self.result_array.append(normalized_hand_landmark)

    def build_dataset(self):
        # TODO: find the vectors that are most similar to each other (with a cosine similarity above a
        #       threshold) and, for each such pair, remove one of them to avoid redundant examples

        for coordinate in self.result_array:
            print(f"input: {coordinate} output: {self.gesture_encoding}")
            self.capture_gesture_counter += 1
        print(f"Campioni per mano {self.gesture_name}: {self.capture_gesture_counter}")

        # Ask if the user is satisfied with the list; if so, save the [Landmark, Target] pair to
        # `self.csv_training_dataset_path` (the data is saved by appending).
        user_answer = input("La lista di coordinate è soddisfacente? s/n")
        if user_answer.lower() == "s":
            with open(self.csv_training_dataset_path, 'a', newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=self.field_names, restval='raise')
                for coordinate in self.result_array:
                    # unify the coordinates and the label
                    coordinate.extend(self.gesture_encoding)
                    # create a dict where every column of the csv corresponds to a coordinate value
                    csv_row = dict(zip(self.field_names, coordinate))
                    # write the dict
                    writer.writerow(csv_row)

            # print to the file self.representation_quotas_path: [self.gesture_name, self.capture_gesture_counter]
            # saving is performed by first reading and then writing (the values are added together and updated)
            with open(self.representation_quotas_path, 'r', encoding="utf-8") as file:
                lines = file.readlines()
                updated_lines = []

                for line in lines:
                    if re.match(r"^" + self.gesture_name + ":", line):
                        line = re.sub(r"\d+", lambda match: str(int(match.group(0)) + self.capture_gesture_counter),
                                      line, count=1)
                    updated_lines.append(line)

            with open(self.representation_quotas_path, 'w', encoding="utf-8") as file:
                file.writelines(updated_lines)

    def change_gesture_encoding(self, gesture_name: str):
        with open(self.gestures_encoding_path, "r", encoding="utf-8") as file:
            gestures_encoding_json = json.load(file)
        self.gesture_encoding = [gestures_encoding_json[gesture_name]]

    def set_data_collector(self, data_collector: DataCollectorInterface):
        self.data_collector = data_collector

    def gather_data(self):
        if self.data_collector is None:
            print("\033[38;2;255;165;0mData collector not set, exiting...\033[0m\n")
            exit()
        self.data_collector.collect_data()
