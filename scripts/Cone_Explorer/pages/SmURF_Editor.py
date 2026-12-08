from pathlib import Path
from datetime import datetime
from shutil import rmtree
import os
import re
import pandas as pd
import json
import zipfile
import numpy as np
import sys
import streamlit as st
import shutil
from scipy.signal import savgol_filter
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from Cone_Explorer.const import (
    INPUT_DATA_PATH, 
    PARSED_DATA_PATH,
    PREPARED_DATA_PATH,
    PARSED_METADATA_PATH, 
    PREPARED_DATA_PATH, 
    PREPARED_METADATA_PATH, 
    SCRIPT_DIR
)


def normalize_path(path_string):
    """Convert any path string to use the correct OS separator"""
    if path_string is None:
        return Path(".")
    return Path(path_string.replace("\\", "/"))
def safe_savgol_filter(
    data: np.ndarray,
    window_length: int,
    polyorder: int,
    deriv: int,
    delta: float,
) -> np.ndarray:
    """
    Apply Savitzky-Golay filter handling NaN values.

    - If NaNs are only at the beginning or end, filter the valid chunk
    - If NaNs are in the middle, interpolate, filter, then restore NaNs
    """
    nan_mask = np.isnan(data)

    if not nan_mask.any():
        return savgol_filter(
            data,
            window_length=window_length,
            polyorder=polyorder,
            deriv=deriv,
            delta=delta,
        )

    if nan_mask.all():
        return np.full_like(data, np.nan)

    valid_indices = np.where(~nan_mask)[0]
    first_valid = valid_indices[0]
    last_valid = valid_indices[-1]

    middle_section = data[first_valid : last_valid + 1]
    middle_nan_mask = np.isnan(middle_section)

    if not middle_nan_mask.any():
        result = np.full_like(data, np.nan)
        if len(middle_section) >= window_length:
            filtered_middle = savgol_filter(
                middle_section,
                window_length=window_length,
                polyorder=polyorder,
                deriv=deriv,
                delta=delta,
            )
            result[first_valid : last_valid + 1] = filtered_middle
        else:
            result[first_valid : last_valid + 1] = np.gradient(middle_section, delta)
        return result
    else:
        result = np.full_like(data, np.nan)
        data_interp = data.copy()
        valid_mask = ~nan_mask
        x_valid = np.where(valid_mask)[0]
        y_valid = data[valid_mask]
        x_interp = np.arange(first_valid, last_valid + 1)
        data_interp[first_valid : last_valid + 1] = np.interp(
            x_interp, x_valid, y_valid
        )
        middle_interp = data_interp[first_valid : last_valid + 1]

        if len(middle_interp) >= window_length:
            filtered_middle = savgol_filter(
                middle_interp,
                window_length=window_length,
                polyorder=polyorder,
                deriv=deriv,
                delta=delta,
            )
        else:
            filtered_middle = np.gradient(middle_interp, delta)

        result[first_valid : last_valid + 1] = filtered_middle
        result[nan_mask] = np.nan
        return result

################################ Title of Page #####################################################
st.set_page_config(page_title="SmURF Editor", page_icon="📊", layout="wide")
st.title("SmURF Editor")

#####################################################################################################
if st.button("Clear Explorer Data"):
    if INPUT_DATA_PATH.exists():
        shutil.rmtree(INPUT_DATA_PATH)
        st.success("Explorer data cleared successfully")
    else:
        st.info("Explorer data folder is already empty")


if st.button("Import Data To Explorer"):
    INPUT_DATA_PATH.mkdir(parents=True, exist_ok=True)

    for file in PARSED_METADATA_PATH.rglob("*.json"):
        with open(file, "r", encoding="utf-8") as w:  
            metadata = json.load(w)

        smurf = metadata.get("SmURF")
        bad = metadata.get("Bad Data")
        prepared_name = metadata.get("Testname")
        ogform = metadata["Original Source"]
        folder = ogform.split("/")[0]
        if "FTT" in ogform:
            parse_script = "Parse_Cone-FTT.py"
        elif "md_A" in ogform:
            parse_script = "Parse_Cone-mdA.py"
        elif "md_B" in ogform:
            parse_script = "Parse_Cone-mdB.py"
        elif "md_C" in ogform:
            parse_script = "Parse_Cone-mdC.py"
        new_file = INPUT_DATA_PATH / file.name

        parsed_csv_file = file.with_suffix(".csv").name
        prepared_csv_file = prepared_name + ".csv" if prepared_name else None
        if prepared_csv_file:
            src_csv_path = PREPARED_DATA_PATH / folder /prepared_csv_file
        else:
            src_csv_path = PARSED_DATA_PATH / ogform /parsed_csv_file

        if bad is not None:
            m = False
            c = False
            if new_file.exists():
                new_file.unlink()
                m = True
            csv_in_explorer = new_file.with_suffix(".csv")
            if csv_in_explorer.exists():
                csv_in_explorer.unlink()
                c = True
            if m or c:    
                st.sidebar.warning(f"{new_file.stem} has been removed from the explorer, as it was deemed a bad test.")
            continue

        if new_file.exists():
            with open(new_file, "r", encoding="utf-8") as r:
                new_metadata = json.load(r)
            badkey = next((key for key in new_metadata if metadata.get(key) != new_metadata.get(key)), None)
            if badkey is not None and smurf is None:
                st.sidebar.error(f"Warning: please export or revert changes to {file.stem}. Difference detected in {badkey}.")
                continue

        if src_csv_path.exists():
            shutil.copy(src_csv_path, new_file.with_suffix(".csv"))
            shutil.copy(file, new_file)
        else:
            if smurf:
                st.sidebar.warning(f"{prepared_name} ({file.stem}) is marked as SmURFed, but the CSV file is missing. Please ensure the CSV file is present in the prepared data folder.")
            else:
             st.sidebar.warning(f"CSV file for {file.stem} is not found in the parsed data folder. Please run {parse_script} to generate the csv file for this test.")
            continue
    st.success("Data and Metadata imported successfully")

metadata_path_map = {p.stem: p for p in list(INPUT_DATA_PATH.rglob("*.json"))}
data_path_map = {p.stem: p for p in list(INPUT_DATA_PATH.rglob("*.csv"))}

if "test_queue" not in st.session_state:
    st.session_state.test_queue = []

st.sidebar.markdown("### Filter Tests")

include_smurfed = st.sidebar.checkbox('Include SmURFed Tests', value=False)

use_queue_only = st.sidebar.checkbox(
    'Show Queued Tests Only', 
    value=False,
    disabled=len(st.session_state.test_queue) == 0,
    help="Select tests on the Metadata Search page to populate the queue"
)

if st.session_state.test_queue:
    st.sidebar.success(f"📋 {len(st.session_state.test_queue)} test(s) in queue")
    with st.sidebar.expander("View Queue"):
        for test in st.session_state.test_queue:
            st.text(f"• {test}")
        if st.button("Clear Queue", key="sidebar_clear_queue"):
            st.session_state.test_queue = []
            st.rerun()
else:
    st.sidebar.info("📋 Queue is empty")

if not include_smurfed:
    filtered_tests = []
    for test_name, test_value in metadata_path_map.items():     
        with open(test_value, 'r') as f:
            metadata = json.load(f)
        if metadata.get("SmURF") is None:
            filtered_tests.append(test_name)
    metadata_path_map = {test: metadata_path_map[test] for test in filtered_tests if test in metadata_path_map}
    data_path_map = {test: metadata_path_map[test].with_suffix('.csv') for test in filtered_tests if test in metadata_path_map}

if use_queue_only and st.session_state.test_queue:
    queued_tests = [test for test in st.session_state.test_queue if test in metadata_path_map]
    metadata_path_map = {test: metadata_path_map[test] for test in queued_tests}
    data_path_map = {test: metadata_path_map[test].with_suffix('.csv') for test in queued_tests if test in metadata_path_map}
    
    if not queued_tests:
        st.warning("None of the queued tests are available with current filters. Try enabling 'Include SmURFed Tests' or check if tests have been imported.")

if "metadata_loaded_once" not in st.session_state:
    st.session_state.metadata_loaded_once = False

test_names = list(metadata_path_map.keys())
n_tests = len(test_names)

if n_tests > 0:
    if "test_idx" not in st.session_state or st.session_state.test_idx >= n_tests or st.session_state.test_idx < 0:
        st.session_state.test_idx = 0
else:
    st.warning("No tests found.")
    st.stop()
def sync_idx_from_select():
    st.session_state.test_idx = test_names.index(st.session_state.test_selectbox)
st.sidebar.markdown("### Navigate Tests")
prev_btn = st.sidebar.button("⬅️ Previous", disabled=st.session_state.test_idx == 0)
next_btn = st.sidebar.button("Next ➡️", disabled=st.session_state.test_idx == n_tests - 1)

if prev_btn:
    st.session_state.test_idx = max(0, st.session_state.test_idx - 1)
if next_btn:
    st.session_state.test_idx = min(n_tests - 1, st.session_state.test_idx + 1)

# Force the selectbox's internal state to match test_idx before it renders
st.session_state.test_selectbox = test_names[st.session_state.test_idx]

selected_test = st.selectbox(
    "Select a test to view/edit",
    options=test_names,
    key="test_selectbox",
    on_change=sync_idx_from_select,
)

test_selection = metadata_path_map[selected_test]
data_selection = data_path_map[selected_test]

#region data editor
st.divider()
st.subheader("Data Modification")
date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if test_selection:
    test_metadata = json.load(open(test_selection))
    
    if st.button("Revert Data Modifications"):
        ogform = test_metadata["Original Source"]
        ogform_path = normalize_path(ogform)
        parsed_data_path = PARSED_DATA_PATH / ogform_path
        original_data = parsed_data_path / data_selection.name
        shutil.copy(original_data, data_selection)
        test_metadata["Data Corrections"].append(f"{date}: Data reverted to original")
        with open(test_selection, "w") as f:
            json.dump(test_metadata, f, indent=4)
        st.sidebar.success(f"Data in {data_selection} reverted to original.")
        
    data = pd.read_csv(data_selection)
    surf_area = test_metadata.get("Surface Area (m2)")
    mass = test_metadata.get("Sample Mass (g)")
    X_O2_i = test_metadata.get("X_O2 Initial")
    X_CO2_i = test_metadata.get("X_CO2 Initial")
    X_CO_i = test_metadata.get("X_CO Initial")
    rel_humid = test_metadata.get('Relative Humidity (%)')
    amb_temp = test_metadata.get("Ambient Temperature (°C)")
    amb_pressure = test_metadata.get("Barometric Pressure (Pa)")
    duct_diam = test_metadata.get("Duct Diameter (m)")
    data['dt'] = data["Time (s)"].diff()
    
    if "HRRPUA (kW/m2)" not in data.columns:
        data["HRRPUA (kW/m2)"] = data["HRR (kW)"] / surf_area if surf_area is not None else None
    else:
        data["HRR (kW)"] = data["HRRPUA (kW/m2)"] * surf_area if surf_area is not None else None
    data["QPUA (MJ/m2)"] = (data['HRRPUA (kW/m2)'] * data['dt']) / 1000
    data["THRPUA (MJ/m2)"] = data["QPUA (MJ/m2)"].cumsum()
    data['Q (MJ)'] = (data['HRR (kW)'] * data['dt']) / 1000
    data['THR (MJ)'] = data["Q (MJ)"].cumsum()

    if "MLR (g/s)" in data.columns:
        data["MLRPUA (g/s-m2)"] = data["MLR (g/s)"] / surf_area if surf_area is not None else None
        data["MassPUA (g/m2)"] = None
        data['Mass Loss (g)'] = None
        data['Mass LossPUA (g/m2)'] = None
    elif "MLRPUA (g/s-m2)" in data.columns:
        data["MLR (g/s)"] = data["MLRPUA (g/s-m2)"] * surf_area if surf_area is not None else None
        data["MassPUA (g/m2)"] = None
        data['Mass Loss (g)'] = None
        data['Mass LossPUA (g/m2)'] = None
    elif "Mass Loss (g)" in data.columns:
        data['Mass (g)'] = (mass - data["Mass Loss (g)"]) if mass is not None else None
        data['MLR (g/s)'] = None
        data['MLRPUA (g/s-m2)'] = None
        data["MassPUA (g/m2)"] = data['Mass (g)'] / surf_area if surf_area is not None else None
    elif "Mass LossPUA (g/m2)" in data.columns:
        data["MassPUA (g/m2)"] = mass - (data["Mass LossPUA (g/m2)"]) if mass is not None else None
        data['Mass (g)'] = data["MassPUA (g/m2)"] * surf_area if surf_area is not None else None
        data['Mass Loss (g)'] = data["Mass LossPUA (g/m2)"] * surf_area if surf_area is not None else None
        data['MLR (g/s)'] = None
        data['MLRPUA (g/s-m2)'] = None
    
    if not data["Mass (g)"].isnull().all():
        dm_dt = safe_savgol_filter(
                            data["Mass (g)"].values,
                            window_length=int(0.08*len(data)) if len(data) >= 50 else 3,  # Adjust window length based on data size, minimum of 3
                            polyorder=2,
                            deriv=1,
                            delta=data['Time (s)'].diff().median(),
                        )# Parameters for savgol filter based on Staggs paper
        data['MLR (g/s)'] = (-1)*dm_dt
        data["MLRPUA (g/s-m2)"] = data["MLR (g/s)"] / surf_area if surf_area is not None else None 
        data["MassPUA (g/m2)"] = data["Mass (g)"] / surf_area if surf_area is not None else None
        data['Mass Loss (g)'] = mass - data["Mass (g)"] if mass is not None else None
        data['Mass LossPUA (g/m2)'] = (mass / surf_area) - data["MassPUA (g/m2)"] if mass is not None and surf_area is not None else None
    elif not data['MassPUA (g/m2)'].isnull().all():
        dm_dt = safe_savgol_filter(
                            data["MassPUA (g/m2)"].values,
                            window_length=int(0.08*len(data)) if len(data) >= 50 else 3,  # Adjust window length based on data size, minimum of 3
                            polyorder=2,
                            deriv=1,
                            delta=data['Time (s)'].diff().median(),
                        )
        data['MLRPUA (g/s-m2)'] = (-1)*dm_dt
        data["MLR (g/s)"] = data["MLRPUA (g/s-m2)"] * surf_area if surf_area is not None else None 
        data["Mass (g)"] = data["MassPUA (g/m2)"] * surf_area if surf_area is not None else None
        data['Mass Loss (g)'] = mass - data["Mass (g)"] if mass is not None else None
        data['Mass LossPUA (g/m2)'] = (mass / surf_area) - data["MassPUA (g/m2)"] if mass is not None and surf_area is not None else None

    W_air = 28.97
    if amb_pressure:
        data['Rho_Air (kg/m3)'] = ((amb_pressure / 1000) * W_air) / (8.314 * data['T Duct (K)'])
    else:
        data['Rho_Air (kg/m3)'] = None

    if "V Duct (m3/s)" not in data.columns:
        data["V Duct (m3/s)"] = data['MFR (kg/s)'] / data["Rho_Air (kg/m3)"]
    
    if data['K Smoke (1/m)'].isna().all():
        if 'Extinction Area (m2/kg)' in data.columns:
            data['MLR (kg/s)'] = data['MLR (g/s)'] / 1000
            data['K Smoke (1/m)'] =  (data["MLR (kg/s)"]* data["Extinction Area (m2/kg)"])/data["V Duct (m3/s)"]
    if 'Extinction Area (m2/kg)' not in data.columns:
        data["Extinction Area (m2/kg)"] = np.divide(
            (data['V Duct (m3/s)'].astype(float) * data['K Smoke (1/m)'].astype(float)).values,
            (data['MLR (g/s)'].astype(float) / 1000).values,
            out=np.zeros(data.shape[0], dtype=float),
            where=(data['MLR (g/s)'].astype(float).values != 0)
        )

    if 'Smoke Production (m2/s)' not in data.columns:
        data['Smoke Production (m2/s)'] = data["K Smoke (1/m)"] * data['V Duct (m3/s)']
    data['Smoke ProductionPUA ((m2/s)/m2)'] = data['Smoke Production (m2/s)'] / surf_area if surf_area is not None else None
    data['Soot Production (g/s)'] = 1 / 8.7 * data['Smoke Production (m2/s)']
    data['Soot ProductionPUA (g/s-m2)'] = data['Soot Production (g/s)'] / surf_area if surf_area is not None else None
    data["HoC (MJ/kg)"] = data["HRRPUA (kW/m2)"] / data["MLRPUA (g/s-m2)"]

    W_CO2 = 44.01
    W_CO = 28.01
    W_O2 = 32
    if X_CO2_i: # Just FTT files where we have initials for everything and an MFR
        data['CO2 Production (g/s)'] = (W_CO2 / W_air) * (data['CO2 (Vol fr)'] - X_CO2_i) * data['MFR (kg/s)'] * 1000
        data['CO Production (g/s)'] = (W_CO / W_air) * (data['CO (Vol fr)'] - X_CO_i) * data['MFR (kg/s)'] * 1000
        data['O2 Consumption (g/s)'] = (W_O2 / W_air) * (X_O2_i - data['O2 (Vol fr)']) * data['MFR (kg/s)'] * 1000
        data['CO ProductionPUA (g/s-m2)'] = data['CO Production (g/s)'] / surf_area if surf_area is not None else None
        data['CO2 ProductionPUA (g/s-m2)'] = data['CO2 Production (g/s)'] / surf_area if surf_area is not None else None
        data['O2 ConsumptionPUA (g/s-m2)'] = data['O2 Consumption (g/s)'] / surf_area if surf_area is not None else None
        
        data['O2'] = (data['O2 Consumption (g/s)'] * data['dt'])
        data['Total O2'] = data['O2'].cumsum()
        data['CO'] = data['CO Production (g/s)'] * data['dt']
        data['Total CO'] = data['CO'].cumsum()
        data['CO2'] = data['CO2 Production (g/s)'] * data['dt']
        data['Total CO2'] = data['CO2'].cumsum()

        data['CO2 (kg/kg)'] = np.divide(
            data['CO2 Production (g/s)'].astype(float).values,
            data['MLR (g/s)'].astype(float).values,
            out=np.zeros(data.shape[0], dtype=float),
            where=(data['MLR (g/s)'].astype(float).values != 0)
        )
        data['CO (kg/kg)'] = np.divide(
            data['CO Production (g/s)'].astype(float).values,
            data['MLR (g/s)'].astype(float).values,
            out=np.zeros(data.shape[0], dtype=float),
            where=(data['MLR (g/s)'].astype(float).values != 0)
        )
    else:
        data['CO2 Production (g/s)'] = None
        data['CO Production (g/s)'] = None
        data['O2 Consumption (g/s)'] = None
        data['CO2 ProductionPUA (g/s-m2)'] = None
        data['CO ProductionPUA (g/s-m2)'] = None
        data['O2 ConsumptionPUA (g/s-m2)'] = None

    data['Soot'] = data['Soot Production (g/s)'] * data['dt']
    data['Total Soot'] = data['Soot'].cumsum()
    data['Smoke'] = data['Smoke Production (m2/s)'] * data['dt']
    data['Total Smoke'] = data['Smoke'].cumsum()

    for gas in ["CO2 (kg/kg)", "CO (kg/kg)", "H2O (kg/kg)", "HCl (kg/kg)", "H'carbs (kg/kg)", "H2O (Vol fr)",
            "HCl (Vol fr)", "H'carbs (Vol fr)","H2O (kg/kg)"]:
        if gas not in data.columns:
            data[gas] = None
    test_data = data.copy()

    ############################################### Generate Plot #########################################################                 
    normalize = st.checkbox("Normalize Y-Axis Data by Surface Area (m2)")
    additional = st.checkbox("View Additional Calculated Properties")
    if not normalize and not additional:
        options = [
            'HRR (kW)', 'Mass (g)', "MLR (g/s)", "THR (MJ)", 
            "O2 (Vol fr)", "CO2 (Vol fr)", "CO (Vol fr)", "K Smoke (1/m)", "T Duct (K)"
        ]
        default_value = 'HRR (kW)'
        default_index = options.index(default_value) if default_value in options else 0
        columns_to_graph = st.selectbox(
            "Select data to graph across tests",
            options=options,
            index=default_index
        )
    elif normalize and not additional:
        options = [
            'HRRPUA (kW/m2)', 'MassPUA (g/m2)', "MLRPUA (g/s-m2)", "THRPUA (MJ/m2)", 
            "O2 (Vol fr)", "CO2 (Vol fr)", "CO (Vol fr)", "K Smoke (1/m)","T Duct (K)"
        ] 
        default_value = 'HRRPUA (kW/m2)'
        default_index = options.index(default_value) if default_value in options else 0
        columns_to_graph = st.selectbox(
            "Select data to graph across tests",
            options=options,
            index=default_index
        )
    elif not normalize and additional:
        options = [
            'Mass Loss (g)', 'HoC (MJ/kg)',
            "CO2 Production (g/s)", 'CO2 (kg/kg)', "CO Production (g/s)", "CO2 (kg/kg)", "O2 Consumption (g/s)", "H2O (Vol fr)",
            "HCl (Vol fr)", "H'carbs (Vol fr)","H2O (kg/kg)",
            "HCl (kg/kg)", "H'carbs (kg/kg)",
            "Soot Production (g/s)", 'Smoke Production (m2/s)', "Extinction Area (m2/kg)", "MFR (kg/s)", 'V Duct (m3/s)'
        ]
        default_value = 'Mass Loss (g)'
        default_index = options.index(default_value) if default_value in options else 0
        columns_to_graph = st.selectbox(
            "Select data to graph across tests",
            options=options,
            index=default_index
        )
    else:
        options = [
            'Mass LossPUA (g/m2)',
            "CO2 ProductionPUA (g/s-m2)", 'CO2 (kg/kg)', "CO ProductionPUA (g/s-m2)", "CO2 (kg/kg)", "O2 ConsumptionPUA (g/s-m2)","H2O (Vol fr)",
            "HCl (Vol fr)", "H'carbs (Vol fr)", "H2O (kg/kg)",
            "HCl (kg/kg)", "H'carbs (kg/kg)",
            "Soot ProductionPUA (g/s-m2)", 'Smoke ProductionPUA ((m2/s)/m2)', "Extinction Area (m2/kg)", "MFR (kg/s)", 'V Duct (m3/s)'
        ]
        default_value = 'Mass LossPUA (g/m2)'
        default_index = options.index(default_value) if default_value in options else 0
        columns_to_graph = st.selectbox(
            "Select data to graph across tests",
            options=options,
            index=default_index
        )
    
    st.caption('Legacy Data May Be Missing Several Data Columns')
    
    if not test_data[columns_to_graph].isnull().all():
        x_min = 0
        x_max = np.max(test_data['Time (s)'])
        y_min = np.min(test_data[columns_to_graph])
        y_max = np.max(test_data[columns_to_graph])

        column_cutoff_ranges = {}

        st.sidebar.header("Data Modification")
        st.sidebar.subheader("Data Clipping")
        st.sidebar.write("Enter the time range of the data you would like to remove. \n Selections are inclusive.")

        cutoff_start = st.sidebar.number_input("Cut Off Data From Time (s)", value=-1)
        cutoff_end = st.sidebar.number_input("Cut Off Data To Time (s)", value=-1)
        column_cutoff_ranges = (cutoff_start, cutoff_end)
        
        data_copy = test_data.copy()
        for column in data_copy.columns:
            if column != 'Time (s)':
                cutoff_start, cutoff_end = column_cutoff_ranges
                cutoff_index = ((test_data['Time (s)'] >= cutoff_start) & (test_data['Time (s)'] <= cutoff_end))  
                data_copy.loc[cutoff_index, column] = float('nan')
        
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=data_copy['Time (s)'],
                y=data_copy[columns_to_graph],
                name=f"{test_selection} - {columns_to_graph}",
            )
        )
        fig.update_layout(
            yaxis_title=columns_to_graph,
            xaxis_title="Time (s)",
            xaxis_range=[x_min, x_max],
            yaxis_range=[y_min, y_max]
        )
        st.plotly_chart(fig)
        
        st.sidebar.markdown("This button only saves data clipping, csv file modifications and data taring are saved separately")
        if st.sidebar.button("Save Clipped Data"):
            save_path = data_selection
            save_dir = save_path.parent
            save_dir.mkdir(parents=True, exist_ok=True)
            columns = pd.read_csv(data_selection, nrows=0).columns.tolist()
            data_out = data_copy[columns].copy()
            data_out.dropna(how='all', inplace=True)
            data_out.to_csv(
                save_path,
                index=False,
            )

            if cutoff_start != -1 or cutoff_end != -1:
                if cutoff_start <0:
                    lowerbound = 0
                else:
                    lowerbound = cutoff_start
                if cutoff_end > data_copy['Time (s)'].max():
                    upperbound = data_copy['Time (s)'].max()
                else:
                    upperbound = cutoff_end
                test_metadata["Data Corrections"].append(f"{date}: Data from {lowerbound}s to {upperbound}s was removed")
                test_metadata['Manually Prepared'] = date
                with open(test_selection, "w") as f:
                    json.dump(test_metadata, f, indent=4)

            st.sidebar.success(f"Data saved to {save_path}.")
            st.rerun()
        
        if columns_to_graph in ['Mass (g)', 'MassPUA (g/m2)']:
            st.sidebar.markdown("Mass Taring")
            st.sidebar.write("Enter the sample mass and the time of the mass tare. The mass at this time will be tared to the entered sample mass. The offset will be applied to all mass data.")
            mass_tare = st.sidebar.number_input("Enter Sample Mass (g)", value=mass)
            valid_times = test_data["Time (s)"].dropna()
            time_step = valid_times.diff().dropna().mode().iloc[0]

            default_time = (
                float(test_data.loc[test_data["Mass (g)"].first_valid_index(), "Time (s)"])
                if test_data["Mass (g)"].first_valid_index() is not None
                else float(valid_times.iloc[0])
            )

            tare_time = st.sidebar.number_input(
                "Enter Time (s) of Mass Tare",
                min_value=float(valid_times.iloc[0]),
                max_value=float(valid_times.iloc[-1]),
                value=default_time,
                step=float(time_step),
            )
            if st.sidebar.button("Tare Mass"):
                if mass_tare is not None and tare_time is not None:
                    tare_index = data_copy['Time (s)'] == tare_time
                    if tare_index.any() and not data_copy.loc[tare_index, 'Mass (g)'].isnull().any():
                        save_path = data_selection
                        save_dir = save_path.parent
                        save_dir.mkdir(parents=True, exist_ok=True)
                        columns = pd.read_csv(data_selection, nrows=0).columns.tolist()
                        data_out = data_copy[columns].copy()
                        original_mass_at_tare = data_copy.loc[tare_index, 'Mass (g)'].values[0]
                        mass_offset = mass_tare - original_mass_at_tare
                        data_out['Mass (g)'] += mass_offset
                        data_out.dropna(how='all', inplace=True)
                        data_out.to_csv(
                            save_path,
                            index=False,
                        )
                        test_metadata["Data Corrections"].append(f"{date}: Mass data manually tared by {mass_offset:+.2f} g")
                        test_metadata['Manually Prepared'] = date
                        with open(test_selection, "w") as f:
                            json.dump(test_metadata, f, indent=4)
                        st.success(f"Mass data tared to {mass_tare} g at {tare_time} s.")
                        st.rerun()
                    else:
                        st.error(f"No data point found at {tare_time} s for mass taring.")
                else:
                    st.error("Please enter both sample mass and time of mass tare.")
    else:
        st.caption(f"⚠️ Warning: **{test_selection.stem}** does not contain **{columns_to_graph}** data.")


    if st.checkbox("Modify CSV File"):
        raw_data = pd.read_csv(data_selection)
        view = st.data_editor(raw_data)
        change = st.text_input("Enter Data Correction Performed")
        if st.button("Save Modified CSV"):
            if change:
                save_path = data_selection
                save_dir = save_path.parent
                save_dir.mkdir(parents=True, exist_ok=True)
                view.to_csv(
                    save_path,
                    float_format="%.4e",
                    index=False,
                )

                st.success(f"Data saved to {save_path}.")
                with open(test_selection, 'r') as f:
                    metadata = json.load(f)
                test_metadata["Data Corrections"].append(f"{date}: {change}")
                test_metadata['Manually Prepared'] = date
                with open(test_selection, "w") as f:
                    json.dump(test_metadata, f, indent=4)
                st.success(f"Metadata for {test_selection} updated.")
            else:
                st.warning("Please enter the change performed before saving")

st.sidebar.divider()
st.divider()

st.subheader("Metadata Adjustment")


# region load_metadata
@st.cache_data(show_spinner=False)
def load_metadata(show_bar=False):
    with open(test_selection, 'r') as f:
        metadata = json.load(f)
    if "Material ID" not in metadata:
        metadata["Material ID"] = None
    
    # Insert "Ignition Source" after "Edge Frame" if it doesn't exist
    if "Ignition Source" not in metadata:
        ordered_metadata = {}
        for key, value in metadata.items():
            ordered_metadata[key] = value
            if key == "Edge Frame":
                ordered_metadata["Ignition Source"] = None
        metadata = ordered_metadata
    
    properties = []
    values = []
    
    for key, value in metadata.items():
        properties.append(key)
        if isinstance(value, list):
            values.append("\n".join(str(x) for x in value))
        elif value is None:
            values.append("")
        else:
            values.append(str(value))
    
    df = pd.DataFrame({
        "Property": properties,
        "Value": values
    })
    
    return df, metadata


def restore_types(edited_df, original_metadata):
    restored = {}
    edited_metadata = dict(zip(edited_df["Property"], edited_df["Value"]))
    error = False
    
    for key in edited_metadata:

        original_val = original_metadata.get(key)
        edited_val = edited_metadata.get(key)
        orig_type = type(original_val)
        if key == "Heat Flux (kW/m2)":
            orig_type = float
        
        if original_val is None:
            if edited_val in ["", None, "None", "null", "NaN", "Nan", "nan"] or edited_val.strip().lower() in ["none", "null", "nan", ""]:
                restored[key] = None
            elif key in ["Heat Flux (kW/m2)","Sample Mass (g)", "Residual Mass (g)", "Thickness (mm)", "C Factor", "Surface Area (m2)", "Seperation (mm)", 
                         "Heat of Combustion O2 (MJ/kg)", "OD Correction Factor", "Duct Diameter (m)", "Ambient Temperature (°C)", 
                         "Barometric Pressure (Pa)", "Relative Humidity (%)"]:
                try:
                    restored[key] = float(edited_val)
                except Exception:
                    st.error(f"Input Error: Value for {key} must be convertible to a float. Please change this field or press **Reload** to remove input.")
                    error = True
                    break
            elif key in ["Replicate", "Test Start Time (s)", "Test End Time (s)",
                         "O2 Delay Time (s)", "CO2 Delay Time (s)", "CO Delay Tme (s)", "t_ignition (s)", "t_flameout (s)"]:
                try:
                    restored[key] = int(edited_val)
                except Exception:
                    st.error(f"Input Error: Value for {key} must be convertible to an integer. Please change this field or press **Reload** to remove input.")
                    error = True
                    break
            elif key in ["Grid","Edge Frame"]:
                    if isinstance(edited_val, bool):
                        restored[key] = edited_val
                    elif str(edited_val).lower() in ['true', '1']:
                        restored[key] = True
                    elif str(edited_val).lower() in ['false', '0']:
                        restored[key] = False
                    else:
                        st.error(f"Input Error: Value for {key} must be convertible to a boolean. Please change this field or press **Reload** to remove input.")
                        error = True
                        break
            else:
                restored[key] = edited_val
        elif orig_type is int:
            if edited_val in ["", None, "None", "null", "NaN", "Nan", "nan"] or edited_val.strip().lower() in ["none", "null", "nan", ""]:
                restored[key] = None
            else:
                try:
                    restored[key] = int(edited_val)
                except Exception:
                    st.error(f"Input Error: Value for {key} must be convertible to an integer. Please change this field or press **Reload** to remove input.")
                    error = True
                    break
        elif orig_type is float:
            if edited_val in ["", None, "None", "null", "NaN", "Nan", "nan"] or edited_val.strip().lower() in ["none", "null", "nan", ""]:
                restored[key] = None
            else:
                try:
                    restored[key] = float(edited_val)
                except Exception:
                    st.error(f"Input Error: Value for {key} must be convertible to a float. Please change this field or press **Reload** to remove input.")
                    error = True
                    break
        elif orig_type is bool:
            if edited_val in ["", None, "None", "null", "NaN", "Nan", "nan"] or edited_val.strip().lower() in ["none", "null", "nan", ""]:
                restored[key] = None
            else:           
                if isinstance(edited_val, bool):
                    restored[key] = edited_val
                elif str(edited_val).lower() in ['true', '1']:
                    restored[key] = True
                elif str(edited_val).lower() in ['false', '0']:
                    restored[key] = False
                else:
                    st.error(f"Input Error: Value for {key} must be convertible to a boolean. Please change this field or press **Reload** to remove input.")
                    error = True
                    break
        elif orig_type is list:
            if isinstance(edited_val, list):
                restored[key] = edited_val
            else:
                if edited_val is None or edited_val == "":
                    restored[key] = []
                else:
                    restored[key] = [item.strip() for item in str(edited_val).split("\n") if item.strip()]
        else:
            restored[key] = str(edited_val)

    return restored, error


# region save_metadata
def save_metadata(edited_df, original_metadata):
    metadata_save, error = restore_types(edited_df, original_metadata)
    if error:
        return
    st.success('Metadata Saved to Local Explorer')
    with open(test_selection, 'w') as f:
        json.dump(metadata_save, f, indent=4)


def refresh_meta():
    st.cache_data.clear()
    df, ogmeta = load_metadata()
    return df, ogmeta


if "editor_key" not in st.session_state:
    st.session_state.editor_key = 0

if "use_reload_df" not in st.session_state:
    st.session_state.use_reload_df = False
if "reload_df" not in st.session_state:
    st.session_state.reload_df = None


def reload_metadata():
    st.session_state.reload_df = load_metadata(show_bar=False)
    st.session_state.use_reload_df = True
    st.session_state.editor_key += 1


df, ogmeta = refresh_meta()

if st.session_state.use_reload_df:
    df = st.session_state.reload_df[0].copy()
    st.session_state.use_reload_df = False


def revert_to_parsed():
    metadata = json.load(open(metadata_path_map[selected_test]))
    ogform = metadata["Original Source"]
    ogform_path = normalize_path(ogform)
    parsed_path = PARSED_METADATA_PATH / ogform_path
    original_file = parsed_path / metadata_path_map[selected_test].name
    save_path = metadata_path_map[selected_test]
    shutil.copy(original_file, save_path)
    st.success(f"Metadata for {selected_test} reverted to parsed")


# region delete_files
def delete_files():
    active_file = metadata_path_map[selected_test]
    metadata = json.load(open(active_file))
    SmURF = metadata.get("SmURF")
    if SmURF:
        st.error(f"⚠️ {selected_test} has already been SmURFed and cannot be deleted")
        return
    ogform = metadata["Original Source"]
    ogform_path = normalize_path(ogform)
    parsed_path = PARSED_METADATA_PATH / ogform_path
    parsed_file = parsed_path / active_file.name
    with open(parsed_file, "r", encoding="utf-8") as w:  
        parsed = json.load(w) 
    parsed["Bad Data"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(parsed_file, "w", encoding="utf-8") as w:
        json.dump(parsed, w, indent=4)
    metadata_path_map[selected_test].unlink()
    metadata_path_map[selected_test].with_suffix(".csv").unlink()
    st.cache_data.clear()
    st.success(f"{selected_test} files deleted")


if 'df_original' not in st.session_state:
    st.session_state.df_original = df.copy()
st.session_state.df = df

st.button("Reload Metadata", on_click=reload_metadata, use_container_width=True)

if test_selection:
    edited_df = st.data_editor(
        df,
        key=st.session_state.editor_key,
        use_container_width=True,
        num_rows="fixed",
        disabled=["Property"],
    )

st.button("Save Metadata", on_click=lambda: save_metadata(edited_df, ogmeta), use_container_width=True)
st.button("Revert Metadata", on_click=revert_to_parsed, use_container_width=True)
st.button("Delete files", on_click=delete_files, use_container_width=True)


# region export_metadata
def round_thickness_to_half_mm(thickness_str):
    """
    Round thickness to nearest 0.5mm and format for filename.
    Input: '12p3' or '12p75' or '12'
    Output: '12p5' or '13' or '12'
    """
    try:
        # Convert 'p' to '.' for calculation
        numeric_value = float(thickness_str.replace('p', '.'))
        
        # Round to nearest 0.5
        rounded = round(numeric_value * 2) / 2
        
        # Format for filename
        if rounded == int(rounded):
            return str(int(rounded))
        else:
            return str(rounded).replace('.', 'p')
    except (ValueError, AttributeError):
        return thickness_str


def round_thickness_in_string(text):
    """
    Find thickness pattern in string (e.g., '12p3mm' or '25mm') and round to nearest 0.5mm.
    Returns the modified string.
    """
    import re
    
    # Pattern to match thickness: number with optional decimal (using 'p') followed by 'mm'
    # Examples: 12mm, 12p5mm, 12p25mm, 12p375mm
    pattern = r'(\d+(?:p\d+)?)mm'
    
    def replace_thickness(match):
        old_thickness = match.group(1)
        new_thickness = round_thickness_to_half_mm(old_thickness)
        return f'{new_thickness}mm'
    
    return re.sub(pattern, replace_thickness, text)


@st.dialog("Confirm Export")
def export_dialog(edited_df, original_metadata):
    """Dialog that handles the entire export process."""
    
    # Run validation first
    row, error = restore_types(edited_df, original_metadata)
    if error:
        st.error("Validation error. Close this dialog and fix the issues.")
        return
    
    with open(test_selection, 'r') as f:
        metadata = json.load(f)

    # Check for differences
    for key in metadata:
        v1 = metadata.get(key)
        v2 = row.get(key)
        if v1 != v2:
            st.error(f"Difference detected for key '{key}'.\nOriginal: {v1}\nEdited: {v2}.\n\nPlease save or reload the metadata prior to export.")
            return
    
    # Validate required fields
    if metadata.get("Material ID") is None or metadata.get("Material ID") in ["nan", ""]:
        st.error("Please enter a valid Material ID")
        return
    
    if (metadata.get("Heat Flux (kW/m2)") is None) or metadata.get("Heat Flux (kW/m2)") == "Not found":
        st.error("Please enter a Heat Flux")
        return
    
    ogform = metadata["Original Source"]
    folder = ogform.split("/")[0]
    ogform_path = normalize_path(ogform)
    
    # Parse date
    date = metadata["Test Date"]
    dt_obj = None
    if isinstance(date, datetime):
        dt_obj = date
    else:
        formats = ["%d %b %Y", "%d %b %y", "%d %B %Y", "%d %B %y", "%m/%d/%y", "%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%d-%m-%Y"]
        for fmt in formats:
            try:
                dt_obj = datetime.strptime(str(date), fmt)
                break
            except (ValueError, TypeError):
                continue

    if dt_obj is None:
        st.error(f"Unrecognized date format: {date}")
        return
    
    try:
        metadata['Replicate'] = int(metadata.get('Replicate')) 
    except (TypeError, ValueError):
        st.error("Please enter an integer Replicate number")
        return
    
    metadata['Test Date'] = dt_obj.strftime("%Y-%m-%d")
    # Infer Edge Frame and Surface Area from each other
    if metadata.get('Surface Area (m2)') == 0.01 and metadata.get("Edge Frame") is None:
        metadata['Edge Frame'] = False
    elif metadata.get("Edge Frame") is None and metadata.get('Surface Area (m2)') is not None:
        if metadata['Surface Area (m2)'] <= 0.009 and metadata['Surface Area (m2)'] > 0.008:
            metadata['Edge Frame'] = True
    
    if metadata.get("Edge Frame") is True and metadata.get('Surface Area (m2)') is None:
        metadata['Surface Area (m2)'] = 0.0088
    elif metadata.get("Edge Frame") is False and metadata.get('Surface Area (m2)') is None:
        metadata['Surface Area (m2)'] = 0.01
    
    # Set up paths
    parsed_path = PARSED_METADATA_PATH / ogform_path
    prepared_path = PREPARED_METADATA_PATH / folder
    prepared_data_path = PREPARED_DATA_PATH / folder
    
    if not prepared_path.exists():
        prepared_path.mkdir(parents=True, exist_ok=True)
    if not prepared_data_path.exists():
        prepared_data_path.mkdir(parents=True, exist_ok=True)
    
    material_id = metadata.get("Material ID")    

    heatflux = str(metadata.get("Heat Flux (kW/m2)"))
    if ".0" in heatflux:
        heatflux = heatflux.split(".0", 1)[0]
    try:
        heatflux = int(heatflux)
    except (TypeError, ValueError):
        heatflux = heatflux.replace(".", "p").replace(" ", "")
        
    # Build filename parts
    filename_parts = [
        material_id,
        "Cone",
        f"{heatflux}kW",
        "vert" if "VERT" in metadata["Orientation"].upper() else "hor" if "HOR" in metadata["Orientation"].upper() else "unkn",
    ]
    
    if "unkn" in filename_parts[3]:
        st.error(f"Unrecognized Orientation: {metadata['Orientation']}. Please specify an orientation containing 'vert' or 'hor'")
        return

    # Build optional extras string (now with correct Edge Frame value)
    optional_extras = build_optional_extras_string(metadata)
    missing_params = get_missing_optional_params(metadata)
    
    if optional_extras:
        # Round thickness in optional extras before adding to filename
        optional_extras_rounded = round_thickness_in_string(optional_extras)
        filename_parts.append(optional_extras_rounded)
    
    if metadata.get("Replicate") is not None and metadata.get("Replicate") != "":
        filename_parts.append(f"R{metadata['Replicate']}")

    new_filename = "_".join(filename_parts) + ".json"
    old_filename = metadata["Original Testname"] + '.json'
    
    # Check for existing file
    prep_save = prepared_path / new_filename
    if prep_save.exists():
        existing_json = json.load(open(prep_save))
        oldname2 = existing_json.get("Original Testname")
        if oldname2 != metadata["Original Testname"]:
            st.error(f"A test with the filename {new_filename} already exists. Please adjust the Material ID or Replicate number.")
            return
    
    # Check if thickness was rounded (for display purposes)
    thickness_rounded = False
    original_extras = build_optional_extras_string(metadata)
    if original_extras:
        rounded_extras = round_thickness_in_string(original_extras)
        if original_extras != rounded_extras:
            thickness_rounded = True

    #Check if mass needs to be tared and by what
    #Tare Mass Column to Sample mass:
    data = pd.read_csv(data_selection)

    if "HRRPUA (kW/m2)" in data.columns and metadata.get("Surface Area (m2)"):
        data["HRR (kW)"] = data["HRRPUA (kW/m2)"] * metadata["Surface Area (m2)"]
        data.drop("HRRPUA (kW/m2)", inplace=True, axis=1)
    if "MassPUA (g/m2)" in data.columns and metadata.get("Surface Area (m2)"):
        data["Mass (g)"] = data["MassPUA (g/m2)"] * metadata["Surface Area (m2)"]
        data.drop("MassPUA (g/m2)", inplace=True, axis=1)
    elif "Mass LossPUA (g/m2)" in data.columns and metadata.get("Surface Area (m2)"):
        data["Mass Loss (g)"] = data["Mass LossPUA (g/m2)"] * metadata["Surface Area (m2)"]
        data.drop("Mass LossPUA (g/m2)", inplace=True, axis=1)
    elif "MLRPUA (g/s-m2)" in data.columns and metadata.get("Surface Area (m2)"):
        data["MLR (g/s)"] = data["MLRPUA (g/s-m2)"] * metadata["Surface Area (m2)"]
        data.drop("MLRPUA (g/s-m2)", inplace=True, axis=1)
    if "Mass Loss (g)" in data.columns and metadata.get("Sample Mass (g)"):
        data["Mass (g)"] = metadata["Sample Mass (g)"] - data["Mass Loss (g)"]  
        data.drop("Mass Loss (g)", inplace=True, axis=1)
    if "Extinction Area (m2/kg)" in data.columns and "V Duct (m3/s)" in data.columns:
            if "MLR (g/s)" not in data.columns:
                dm_dt = safe_savgol_filter(
                data["Mass (g)"].values,
                window_length=int(0.08*len(data)) if len(data) >= 50 else 3,  # Adjust window length based on data size, minimum of 3
                polyorder=2,
                deriv=1,
                delta=data['Time (s)'].diff().median(),
                    )# Parameters for savgol filter based on Staggs paper
                data['MLR (g/s)'] = (-1)*dm_dt

            data['MLR (kg/s)'] = data['MLR (g/s)'] / 1000
            data['K Smoke (1/m)'] =  (data["MLR (kg/s)"]* data["Extinction Area (m2/kg)"])/data["V Duct (m3/s)"]
            if not data['K Smoke (1/m)'].isnull().all():
                data.drop("Extinction Area (m2/kg)" ,inplace=True, axis=1)
    elif "Smoke Production (m2/s)" in data.columns and "V Duct (m3/s)" in data.columns:
        data['K Smoke (1/m)'] = data['Smoke Production (m2/s)'] / data['V Duct (m3/s)']
        data.drop('Smoke Production (m2/s)' ,inplace=True, axis=1)

    
    max_column_order = [
        "Time (s)", "Mass (g)", "HRR (kW)", "MFR (kg/s)", "T Duct (K)", "O2 (Vol fr)", "CO2 (Vol fr)", "CO (Vol fr)",
        "K Smoke (1/m)", "V Duct (m3/s)", "Extinction Area (m2/kg)", "Smoke Production (m2/s)", "Mass Loss (g)", "Mass LossPUA (g/m2)", "MLR (g/s)", "MLRPUA (g/s-m2)",
        "HRRPUA (kW/m2)", "H2O (Vol fr)", "H'Carbs (Vol fr)", "HCl (Vol fr)", "CO2 (kg/kg)", "CO (kg/kg)", "H2O (kg/kg)", "H'carbs (kg/kg)", "HCl (kg/kg)"
    ]

    extra_columns = ["V Duct (m3/s)", "Extinction Area (m2/kg)", "Smoke Production (m2/s)", "Mass Loss (g)", "Mass LossPUA (g/m2)", "MLR (g/s)", "MLRPUA (g/s-m2)",
        "HRRPUA (kW/m2)", "H2O (Vol fr)", "H'Carbs (Vol fr)", "HCl (Vol fr)", "CO2 (kg/kg)", "CO (kg/kg)", "H2O (kg/kg)", "H'carbs (kg/kg)", "HCl (kg/kg)"
    ]
    reordered_data = pd.DataFrame()
    for c in max_column_order:
        if c in data.columns:
            reordered_data[c] = data[c]
    reordered_data.dropna(how='all', inplace=True)

    sample_mass = metadata.get("Sample Mass (g)")
    mass_offset = None
    no_mass = None
    no_mass_data = None
    if sample_mass is not None and not any("tared by" in s for s in metadata.get("Data Corrections", [])) and reordered_data["Mass (g)"].notnull().all():
        first_mass = reordered_data.loc[reordered_data["Mass (g)"].first_valid_index(), "Mass (g)"]
        if first_mass is not None:
            mass_offset = sample_mass - first_mass
            reordered_data["Mass (g)"] += mass_offset
            metadata["Data Corrections"].append(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Mass data automatically tared by {mass_offset:+.2f} g")
            metadata['Auto Prepared'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    elif reordered_data["Mass (g)"].isnull().all():
        no_mass_data = True
    elif sample_mass is None:
        no_mass = True
    
    
    # Show export summary
    st.subheader("Export Summary")
    st.write(f"**New filename:** {new_filename}")
    st.write(f"**Material ID:** {material_id}")
    st.write(f"**Heat Flux:** {metadata['Heat Flux (kW/m2)']} kW/m²")
    st.write(f"**Replicate:** {metadata['Replicate']}")
    
    if thickness_rounded:
        st.info(f"ℹ️ Thickness rounded to nearest 0.5mm: {original_extras} → {rounded_extras}")
    
    if not metadata.get("Report Name"):
        st.warning("⚠️ No Report Name provided, this test will not be marked as Published")
    else:
        st.success(f"✓ Report Name provided, test will be connected to {metadata['Report Name']}")
    if missing_params:
        st.warning(f"⚠️ Missing optional parameters: {', '.join(missing_params)}")
    else:
        st.success("✓ All optional parameters present")
    
    if mass_offset is not None:
        st.info(f"ℹ️ Mass data will be automatically tared by {mass_offset:+.2f} g to match Sample Mass (g) of {sample_mass} g. If this is incorrect, please manually tare the mass data.")
    elif any("tared by" in s for s in metadata.get("Data Corrections", [])):
        tare_note = next(s for s in metadata["Data Corrections"] if "tared by" in s)
        st.success(f"✓ {tare_note}")
    elif no_mass_data:
        st.warning("⚠️ This test does not contain time resolved mass data.")
    elif no_mass:
        st.warning("⚠️ Sample Mass (g) is not provided, mass data will not be tared.")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("✓ Confirm Export", type="primary", use_container_width=True):
            # Perform the export
            try:
                # Build testname with rounded thickness
                testname_parts = [
                    material_id,
                    "Cone",
                    f"{heatflux}kW",
                    "vert" if "VERT" in metadata["Orientation"].upper() else "hor",
                ]
                
                if optional_extras:
                    optional_extras_rounded = round_thickness_in_string(optional_extras)
                    testname_parts.append(optional_extras_rounded)
                
                if metadata.get("Replicate") is not None and metadata.get("Replicate") != "":
                    testname_parts.append(f"R{metadata['Replicate']}")
                
                metadata['Testname'] = "_".join(testname_parts)
                metadata['SmURF'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if metadata.get("Report Name") is not None and metadata.get("Report Name") != "":
                    metadata['Published'] = True

                # Extract report id from report name 
                if metadata.get("Report Name") and ":" in metadata["Report Name"]:
                    report = metadata["Report Name"].split(":")[0]  # Take part before colon
                    report = report.strip()  # Remove leading/trailing whitespace
                    report = report.replace(" ", "")  # Remove spaces
                    report = report.replace("-", "")  # Remove hyphens
                    print(f"REPORT {report}")
                elif metadata.get("Report Name") and ":" not in metadata["Report Name"]:
                    st.error(f"No Report ID found in Report Name: {metadata['Report Name']}. Please ensure the format is 'ReportID: Report Title'.")
                    return

                #Remove extra columns if they are all NaN
                for c in extra_columns:
                    if c in reordered_data.columns and reordered_data[c].isnull().all():
                        reordered_data.drop(c, inplace=True, axis=1)

                csv_filename = new_filename.replace(".json", ".csv")
                reordered_data.to_csv(prepared_data_path / csv_filename, index=False)
                # Rebuild metadata with Publications after Published
                ordered_metadata = {}
                for key, value in metadata.items():
                    ordered_metadata[key] = value
                    if key == 'Published' and metadata.get('Published') is True:
                        ordered_metadata['Publications'] = [report]

                metadata = ordered_metadata
                with open(prepared_path / new_filename, "w") as f:
                    json.dump(metadata, f, indent=4)
                with open(parsed_path / old_filename, "w") as f:
                    json.dump(metadata, f, indent=4)
                with open(INPUT_DATA_PATH / old_filename, "w") as f:
                    json.dump(metadata, f, indent=4)
                
                if "test_queue" in st.session_state and selected_test in st.session_state.test_queue:
                    st.session_state.test_queue.remove(selected_test)
                
                st.session_state.export_success = new_filename
                st.rerun()
                    
            except Exception as e:
                st.error(f"Export failed: {e}")
    
    with col2:
        if st.button("✗ Cancel", use_container_width=True):
            st.rerun()


def export_metadata(edited_df, original_metadata):
    """Main export function - just opens the dialog."""
    
    # Check for success message from previous export
    if "export_success" in st.session_state and st.session_state.export_success:
        st.success(f"Data and Metadata for {st.session_state.export_success} Exported Successfully")
        st.session_state.export_success = None
    
    # Open the export dialog
    export_dialog(edited_df, original_metadata)

# endregion

def get_thickness_string(metadata):
    """
    Get the thickness string for the testname.
    Returns format like '12mm' or '12p5mm' for decimals.
    Returns None if thickness is not available.
    """
    thickness = metadata.get("Thickness (mm)")
    
    if thickness is None:
        return None
    
    # Convert to int if it's a whole number, otherwise format with 'p' for decimal
    if isinstance(thickness, float):
        if thickness.is_integer():
            return f"{int(thickness)}mm"
        else:
            # Replace decimal point with 'p'
            thickness_str = str(thickness).replace(".", "p")
            return f"{thickness_str}mm"
    else:
        return f"{thickness}mm"


def build_optional_extras_string(metadata):
    """
    Build the optional extras string for the testname based on
    Thickness, Ignition Source, Edge Frame, and Grid values.
    
    Format: thickness-igniter-frame-grid (only include non-None values)
    Example: 12mm-Spk-nF-nG
    """
    parts = []
    
    # Thickness
    thickness_str = get_thickness_string(metadata)
    if thickness_str:
        parts.append(thickness_str)
    
    # Ignition Source mapping
    ignition_source = metadata.get("Ignition Source")
    if ignition_source == "Spark Igniter":
        parts.append("Spk")
    elif ignition_source == "Pilot Flame":
        parts.append("Pilot")
    elif ignition_source == "No Source":
        parts.append("nIgn")
    # If None, skip
    
    # Edge Frame mapping
    edge_frame = metadata.get("Edge Frame")
    if edge_frame is True:
        parts.append("F")
    elif edge_frame is False:
        parts.append("nF")
    # If None, skip
    
    # Grid mapping
    grid = metadata.get("Grid")
    if grid is True:
        parts.append("G")
    elif grid is False:
        parts.append("nG")
    # If None, skip
    
    if parts:
        return "-".join(parts)
    return None


def get_missing_optional_params(metadata):
    """
    Check for missing optional parameters and return a list of missing ones.
    """
    missing = []
    
    if metadata.get("Thickness (mm)") is None:
        missing.append("Thickness (mm)")
    
    if metadata.get("Ignition Source") is None:
        missing.append("Ignition Source")
    
    if metadata.get("Edge Frame") is None:
        missing.append("Edge Frame")
    
    if metadata.get("Grid") is None:
        missing.append("Grid")
    
    return missing
# endregion


st.sidebar.button("Export Data and Metadata", on_click=lambda: export_metadata(edited_df, ogmeta), use_container_width=True)
st.sidebar.markdown("Selected files are renamed, and their data and metadata are exported to the prepared stage")

st.divider()

st.markdown("#### Notes")
readme = SCRIPT_DIR / "README.md"
section_title = "### SmURF Editor"

with open(readme, "r", encoding="utf-8") as f:
    lines = f.readlines()

start_idx, end_idx = None, None
for i, line in enumerate(lines):
    if line.strip() == section_title:
        start_idx = i + 1
        break

if start_idx is not None:
    for j in range(start_idx + 1, len(lines)):
        if lines[j].startswith("### ") or lines[j].startswith("## "):
            end_idx = j
            break
    if end_idx is None:
        end_idx = len(lines)
    subsection = "".join(lines[start_idx:end_idx])
    st.markdown(subsection)