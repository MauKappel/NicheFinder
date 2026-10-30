import os
import h5py
import csv
import numpy as np
from datetime import datetime
import sqlite3

# Define the list of MIName entries to check
REQUIRED_MINAMES = [
    "GEN_AREA_CIRC.A",
    "GEN_AREA_CIRC.C",
    "GEN_AREA_CIRC.D1",
    "GEN_AREA_CIRC.D2",
    "GEN_DIST.D"
]

def has_single_gendist_measurement(db_path):
    """
    Check if there is exactly one measurement in the database and it is GEN_DIST.D.
    """
    # If there's no local archive, treat as no measurement
    if not db_path or not os.path.exists(db_path):
        return False
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # Fetch all MIName entries
        cursor.execute("SELECT MIName FROM Measure")
        rows = cursor.fetchall()
        conn.close()
        
        # Check if there's exactly one measurement and it's GEN_DIST.D
        return len(rows) == 1 and rows[0][0] == "GEN_DIST.D"

    except Exception as e:
        print(f"Error querying database {db_path}: {e}")
    return False

def has_any_relevant_measurement(db_path):
    """
    Return True if at least one MIName from REQUIRED_MINAMES exists in the exam DB.
    """
    # If there's no local archive, treat as none relevant
    if not db_path or not os.path.exists(db_path):
        return False
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT MIName FROM Measure")
        rows = cursor.fetchall()
        conn.close()
        existing_minames = {row[0] for row in rows}
        return len(existing_minames.intersection(REQUIRED_MINAMES)) > 0
    except Exception as e:
        print(f"Error querying database {db_path}: {e}")
    return False

def check_minames_in_db(db_path):
    """
    Check if all required MIName entries are present in the Measure table for the given SeriesKey.
    """
    # If there's no local archive, treat as missing required MIName entries
    if not db_path or not os.path.exists(db_path):
        return False
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # Fetch MIName entries for the given SeriesKey
        cursor.execute("SELECT MIName FROM Measure")
        rows = cursor.fetchall()
        existing_minames = {row[0] for row in rows}
        conn.close()
        print(existing_minames)
        print(bool(existing_minames) and existing_minames.issubset(REQUIRED_MINAMES))
        # Extract MIName values and convert to a set for comparison
        
        # Check if there is at least one MIName and all are within REQUIRED_MINAMES
        return bool(existing_minames) and existing_minames.issubset(REQUIRED_MINAMES)

    except Exception as e:
        print(f"Error querying database {db_path}: {e}")
    return False

def locate_archive_db(raw_file_path):
    """
    Locate the archive.db two directories up from the .raw file.
    """
    # Navigate two directories up from the .raw file
    parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(raw_file_path)))))
    db_path = os.path.join(parent_dir, 'archive.db')
    return db_path

def find_raw_files(root_dir):
    """
    Recursively search for .raw files in the given directory and return a list of file paths.
    """
    raw_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for file in filenames:
            if file.lower().endswith('.raw'):
                raw_files.append(os.path.join(dirpath, file))
    return raw_files

def extract_patient_id(file):
    """
    Extract patient ID from the HDF5 file.
    """
    try:
        with h5py.File(file, 'r') as f:
            patient_id = ''.join(np.char.mod('%c', np.array(f['PreviewInformation']['TitleBarDataGroup']['TB_PatientID'], dtype=np.int8).astype(np.uint8)))
            return patient_id
    except Exception as e:
        print(f"Error extracting patient ID from file {file}: {e}")
    return None

def extract_date(file):
    """
    Extract date from the HDF5 file.
    """
    try:
        with h5py.File(file, 'r') as f:
            date_str = ''.join(np.char.mod('%c', list(f['PreviewInformation']['TitleBarDataGroup']['TB_Date'])))
            date_obj = datetime.strptime(date_str, "%Y%m%d")
            return date_obj.strftime('%Y-%m-%d')
    except Exception as e:
        print(f"Error extracting date from file {file}: {e}")
    return None

def extract_scale(file):
    """
    Extract scale from the HDF5 file.
    """
    try:
        with h5py.File(file, 'r') as f:
            scale = f['PreviewInformation']['MeasureDataGroup']['MeasureRegion_YScale'][()][0]
            return scale
    except Exception as e:
        print(f"Error extracting scale from file {file}: {e}")
    return None

def get_measurement_size(file):
    """
    Get the size of the Measure_vCompressedBmpData dataset.
    """
    try:
        with h5py.File(file, 'r') as f:
            if ('PreviewInformation' in f and 'MeasureDataGroup' in f['PreviewInformation'] and 'Measure_vCompressedBmpData' in f['PreviewInformation']['MeasureDataGroup']):
                return f['PreviewInformation']['MeasureDataGroup']['Measure_vCompressedBmpData'].shape
    except Exception as e:
        print(f"Error reading file {file}: {e}")
    return None

def main(root_directory, output_csv):
    raw_files = find_raw_files(root_directory)
    measurements = []

    for file in raw_files:
        patient_id = extract_patient_id(file)
        date = extract_date(file)
        size = get_measurement_size(file)
        scale = extract_scale(file)
        if size:
            measurements.append((patient_id, date, file, size, scale))

    # Group by directories and find the minimum size in each directory
    dir_measurements = {}
    for patient_id, date, file, size, scale in measurements:
        dirpath = os.path.dirname(file)
        if dirpath not in dir_measurements:
            dir_measurements[dirpath] = []
        dir_measurements[dirpath].append((patient_id, date, file, size, scale))

    results = []

    for dirpath, files in dir_measurements.items():
        min_size = 14019 #min(files, key=lambda x: x[3][0] if x[3] else float('inf'))[3][0]
        print(min_size)
        for patient_id, date, file, size, scale in files:
            has_measurement = size[0] > min_size
            db_path = locate_archive_db(file)
            has_measurement_safe = size[0] > min_size and check_minames_in_db(db_path)
            has_single_distance = size[0] > min_size and has_single_gendist_measurement(db_path)
            has_any_relevant_in_exam = has_any_relevant_measurement(db_path)
            results.append((patient_id, date, file, has_measurement, has_measurement_safe, has_single_distance, scale, has_any_relevant_in_exam))

    with open(output_csv, mode='w', newline='') as csv_file:
        fieldnames = ['PatientID', 'Date', 'FilePath', 'HasMeasurement', 'HasMeasurementSafe', 'HasSingleDistance', 'Scale', 'HasAnyRelevantInExam']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for patient_id, date, file, has_measurement, has_measurement_safe, has_single_distance, scale, has_any_relevant_in_exam in results:
            writer.writerow({
                'PatientID': patient_id,
                'Date': date,
                'FilePath': file,
                'HasMeasurementSafe': has_measurement_safe,
                'HasMeasurement': has_measurement,
                'HasSingleDistance': has_single_distance,
                'Scale': scale,
                'HasAnyRelevantInExam': has_any_relevant_in_exam
            })

    print(f"Results saved to {output_csv}")

if __name__ == "__main__":
    # Update 'root_directory' to the path where your .raw files are located.
    # Update 'output_csv' to your desired output CSV filename/path.
    root_directory = "/Users/maukap/Documents/Samples_24_11/"
    output_csv = "/Users/maukap/Documents/Samples_24_11/measurement_data.csv"
    main(root_directory, output_csv)