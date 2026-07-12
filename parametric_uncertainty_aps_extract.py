"""
==================================
Parametric uncertainty simulations
==================================

Module description
------------------
Parametric simulation tool for uncertainty analyses; requires parametric_utils.py

This script operates on the current model. The script generates a list of unique
simulations based on combinations of one variable taken from each of the lists of
independent model changes. If you want the current model state to be included as a
baseline include it in the lists at index[0].

Large numbers of simulations can be generated. Plan each analysis; consider a series of
considered analyses rather one big one with every possible variable e.g. geometry or
shades or systems etc. Decide which output metric(s) will be used to define 'best'.

The lists of independent model changes are defined by the user; these are of
two types: numeric or by-reference. Examples are given in the script. Take care not to
define independent model changes that have no value e.g. changing glazing % and shade
size independently or changing asp files & ap systems.

The script can be used for compliance actual/proposed etc models.

The script outputs a csv file containing the scenario run #, model changes and multiple
output metrics; this is saved after each iteration so that the results are safe should
a simulation error occur. The csv can be viewed & processed in Excel e.g. using sort.
The csv can be edited e.g. deleting the control row or output metric columns that are
not wanted then parallel coordinate charted using parallel_chart.py,
TM_54_uncertainty_chart.py and TM_54_range_of_outcomes_chart.py.

Notes
-----
Metric units only

Setup a model with templates, constructions, air exchanges, gains, ApSys or ApHVAC
systems, local shades, parametric or freestanding PV panels etc. Set inner volumes
representation (this affects returned floor area; UK Part L = OFF). Create new items
(constructions, gains, air exchanges, asp / ap systems etc.) in the VE to reference
from the parametric change lists. If you are changing shades name them appropriately
in Model-iT so that they will work with the function (north, south, east, west
(lower case matters)).

Set apache simulation options; unless overwritten by the script (asp file) these are
used by all the sims so set HVAC, Suncast, RadianceIES & Macroflo options and make sure
your setpoints for multiple parameter options are set so that clashes do not occur. For
UK Compliance sim options are set within UK Compliance view not in Apache.

We advise using a 6 min simulation step to avoid thermal instability issues. Try running
some check simulations before running parametric simulations; ensure that the model works
before committing to mass simulations. For UK Compliance the TER will be visible in
compliance view following sims.

In the main loop section:
- Define the output metrics required
- Define the parametric input lists ; comment-out input lines to be excluded
- Set the simulation route
- Set if you want room & system sizing runs
- Set the model to edit (normally the real model)
- Remember to set the options on the Apachesim dialog!

Decide if you do not want to delete each aps/asp file after each iteration; comment-out.
If you do not delete each aps/asp file before you repeat a parametric simulation on the
same project you must manually delete the previous parametric aps/asp (Vista folder)
files.

The script will archive the model before making any changes.

"""

import iesve
import importlib
import utils_parametric as utils_parametric
import utils_model_mod
import csv
import os
import time
import numpy as np
from datetime import datetime
from pathlib import Path

# Reload pu to pick up any edits in the current session
importlib.reload(utils_parametric)
importlib.reload(utils_model_mod)


BUILDING_VARS = [
    ("ApHVAC distr fans energy", "e"),
    ("Equip electricity", "e"),
    ("ApHVAC distr pumps energy", "e"),
    ("ApHVAC heat rej fans/pumps energy", "e"),
    ("Chillers energy", "e"),
    ("Lights electricity", "e"),
    ("Total electricity", "e"),
    ("Chillers load", "l"),
]

ROOM_VARS = [
    ("ApHVAC air supply", "z"),
    ("Infiltration lat gain", "z"),
    ("Solar gain", "z"),
    ("Infiltration gain", "z"),
    ("People latent gain", "z"),
    ("Conduction gain - external walls", "z"),
    ("Conduction gain - ground/exposed floors", "z"),
    ("Conduction gain - external windows", "z"),
    ("Conduction gain - roofs", "z"),
    ("People gain", "z"),
]


def find_variable(variables, name, level):
    for variable in variables:
        if variable["display_name"] == name and variable["model_level"] == level:
            return variable
    return None


def _normalise_room_list(room_list):
    rooms = []
    for index, record in enumerate(room_list):
        values = list(record) if isinstance(record, (list, tuple)) else [record]
        room_name = values[0] if len(values) >= 1 else f"room_{index}"
        room_id = values[1] if len(values) >= 2 else values[0]
        rooms.append((room_id, str(room_name)))
    return rooms


def _wait_for_readable_file(path_obj, timeout_seconds=300):
    start = time.time()
    while True:
        try:
            with open(path_obj, "rb"):
                return
        except PermissionError:
            if time.time() - start > timeout_seconds:
                raise TimeoutError(f"APS remained locked too long: {path_obj}")
            time.sleep(1)


def _format_float(value):
    return format(float(value), ".17g")


def extract_detailed_aps_results(project, aps_name, output_csv):
    """
    Read detailed APS variables before the original utility deletes the APS file.

    Units match the comparison script:
    - Building/room gains and energy-like values:
      peak = kW, total = MWh using timestep hours.
    - ApHVAC air supply:
      peak = raw APS units, total = raw APS units-hours.
    """
    aps_path = Path(project.path, "Vista", aps_name)
    if not aps_path.exists():
        aps_path = Path(aps_name)
    if not aps_path.exists():
        print("Detailed APS extraction skipped, file not found:", aps_name)
        return

    _wait_for_readable_file(aps_path)

    reader = None
    try:
        reader = iesve.ResultsReader()
        reader.open_aps_data(str(aps_path))

        variables = reader.get_variables()
        rpd = reader.results_per_day if reader.results_per_day else 24
        timestep_hours = 24.0 / float(rpd)
        rooms = _normalise_room_list(reader.get_room_list())

        exists = os.path.exists(output_csv)
        with open(output_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow([
                    "APS_File",
                    "Variable",
                    "Level",
                    "Room",
                    "Peak",
                    "Total",
                    "Peak_Unit",
                    "Total_Unit",
                    "Results_Per_Day",
                    "Timestep_Hours",
                    "Count",
                ])

            for name, level in BUILDING_VARS:
                var = find_variable(variables, name, level)
                if not var:
                    print("Detailed APS variable not found:", name, level)
                    continue
                data = reader.get_results(
                    var["aps_varname"],
                    var["display_name"],
                    var["model_level"],
                )
                if data is None:
                    continue

                peak_val = float(np.max(data)) / 1000.0
                total_val = float(np.sum(data * timestep_hours)) / 1_000_000.0
                writer.writerow([
                    aps_name,
                    name,
                    "Building",
                    "-",
                    _format_float(peak_val),
                    _format_float(total_val),
                    "kW",
                    "MWh",
                    rpd,
                    _format_float(timestep_hours),
                    len(data),
                ])

            for name, level in ROOM_VARS:
                var = find_variable(variables, name, level)
                if not var:
                    print("Detailed APS variable not found:", name, level)
                    continue

                for room_id, room_name in rooms:
                    data = reader.get_room_results(
                        room_id,
                        var["aps_varname"],
                        var["display_name"],
                        var["model_level"],
                    )
                    if data is None:
                        continue

                    if name == "ApHVAC air supply":
                        peak_val = float(np.max(data))
                        total_val = float(np.sum(data * timestep_hours))
                        peak_unit = "raw APS air supply units"
                        total_unit = "raw APS air supply units-hours"
                    else:
                        peak_val = float(np.max(data)) / 1000.0
                        total_val = float(np.sum(data * timestep_hours)) / 1_000_000.0
                        peak_unit = "kW"
                        total_unit = "MWh"

                    writer.writerow([
                        aps_name,
                        name,
                        "Room",
                        room_name,
                        _format_float(peak_val),
                        _format_float(total_val),
                        peak_unit,
                        total_unit,
                        rpd,
                        _format_float(timestep_hours),
                        len(data),
                    ])

        print("Detailed APS results appended:", output_csv)

    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def install_detailed_aps_extractor(project):
    """
    Keep the original simulation process unchanged by wrapping only the existing
    result extraction call. utils_parametric.simulations() still runs and deletes
    files exactly as before.
    """
    original_get_results = utils_parametric.utils_model_mod.get_results
    output_csv = os.path.join(project.path, "Para_sim_detailed_aps_results.csv")
    if os.path.exists(output_csv):
        os.remove(output_csv)

    def get_results_with_detailed_extract(project_arg, aps_name, results_list):
        output = original_get_results(project_arg, aps_name, results_list)
        try:
            extract_detailed_aps_results(project_arg, aps_name, output_csv)
        except Exception as exc:
            print("Detailed APS extraction failed:", exc)
        return output

    utils_parametric.utils_model_mod.get_results = get_results_with_detailed_extract
    utils_model_mod.get_results = get_results_with_detailed_extract
    print("Detailed APS extraction enabled:", output_csv)

# Main loop
if __name__ == "__main__":

    # Get the current project
    project = iesve.VEProject.get_current_project()

    # Archive the project before we run parametric changes to the model
    print('Archiving project ...')
    project_folder = project.path
    time_stamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    path = Path(project_folder, 'Backups', f'{project.name}_{time_stamp}.zip')
    project.archive_project(str(path), False)
    print('Project archived to project backups folder')

    install_detailed_aps_extractor(project)

    ### Define the output metrics
    # For df column names use snake_case. Spaces are not permitted, example coded list
    # Summary entries:
    # 'Gas_MWh',
    # 'Elec_MWh',
    # 'Gas_kWh/m2',
    # 'Elec_kWh/m2'
    # 'Boilers_MWh',
    # 'Chillers_MWh',
    # 'Boilers_kWh/m2',
    # 'Chillers_kWh/m2'
    # 'CE_kgCO2/m2',
    # 'UK_BER_kgCO2/m2',
    # 'EUI_kWh/m2'
    # 'Ta_max_degC',
    # 'Boiler_max_kW',
    # 'Chiller_max_kW'

    # Energy end use breakdown entries:
    #'Interior_lighting_kWh/m2',
    #'Exterior_lighting_kWh/m2',
    #'Space_heating_(gas)_kWh/m2',
    #'Space_heating_(elec)_kWh/m2',
    #'Space_cooling_kWh/m2',
    #'Pumps_kWh/m2',
    #'Fans_interior_kWh/m2',
    #'DHW_heating_kWh/m2',
    #'Receptacle_equipment_kWh/m2',
    #'Elevators_escalators_kWh/m2',
    #'Data_center_equipment_kWh/m2',
    #'Cooking_(gas)_kWh/m2',
    #'Cooking_(elec)_kWh/m2',
    #'Refrigeration_kWh/m2',
    #'Wind_PV_kWh/m2'

    outputs = [
                'Gas_MWh',
                'Elec_MWh',
                'Gas_kWh/m2',
                'Elec_kWh/m2',
                'Boilers_MWh',
                'Chillers_MWh',
                'Boilers_kWh/m2',
                'Chillers_kWh/m2',
                'CE_kgCO2/m2',
                'UK_BER_kgCO2/m2',
                'EUI_kWh/m2',
                'Ta_max_degC',
                'Boiler_max_kW',
                'Chiller_max_kW',

                'Interior_lighting_kWh/m2',
                'Exterior_lighting_kWh/m2',
                'Space_heating_(gas)_kWh/m2',
                'Space_heating_(elec)_kWh/m2',
                'Space_cooling_kWh/m2',
                'Pumps_kWh/m2',
                'Fans_interior_kWh/m2',
                'DHW_heating_kWh/m2',
                'Receptacle_equipment_kWh/m2',
                'Elevators_escalators_kWh/m2',
                'Data_center_equipment_kWh/m2',
                'Cooking_(gas)_kWh/m2',
                'Cooking_(elec)_kWh/m2',
                'Refrigeration_kWh/m2',
                'Wind_PV_kWh/m2'
                ]

    ### Define the parametric inputs in a dict
    # Example coded dict entries [list 1 ...n]; comment-out inputs not required
    inputs = {}

    # ... numeric inputs
    #inputs['building_orientation'] = [90.0, 135.0, 180.0]
    #inputs['room_heating_setpoint'] = [19.0, 21.0, 22.0]
    #inputs['room_cooling_setpoint'] = [25.0, 26.0, 28.0]
    #inputs['apsys_scop'] = [0.7, 0.8, 0.9]
    #inputs['apsys_sseer'] = [2.0, 2.5, 3.0]
    #inputs['sys_free_cooling'] = [4.0, 5.0]
    #inputs['ncm_terminal_sfp'] = [0.1, 0.5]            # NCM only
    #inputs['ncm_localexhaust_sfp'] = [0.1, 0.5]        # NCM only
    #inputs['ncm_light_pho_parasit'] = [0.01, 0.05]     # NCM only
    #inputs['ncm_light_occ_parasit'] = [0.01, 0.05]     # NCM only
    #inputs['window_openable_area'] = [25.0, 30.0, 35.0]
    inputs['ext_wall_glazing'] = [70, 30, 50, 40, 90]
    #inputs['wall_const_u_value'] = [0.1, 0.3]
    #inputs['window_const_u_value'] = [1.0, 1.2, 1.5]
    #inputs['roof_const_u_value'] = [0.1, 0.2, 0.3]
    #inputs['floor_const_u_value'] = [0.1, 0.2, 0.3]
    #inputs['outer_pane_transmittance'] = [0.2, 0.3, 0.4]
    #inputs['outer_pane_reflectance'] = [0.6, 0.8]
    #inputs['local_shade_overhang'] = [-0.1, 0.1, 0.1, 0.1, 0.1]    # NB. cumulative
    #inputs['local_shade_depth'] = [-0.1, 0.1, 0.1]       # NB. cumulative
    #inputs['pv_area'] = [10.0, 50.0, 100.0]

    # ... string id by integer index (maps to id, name or filename)
    #inputs['weather_file'] = ['LondonDSY2020H.fwt', 'LondonDSY2050H.fwt', 'LondonDSY2080H.fwt']
    #inputs['ap_system'] = ['SYST0001', 'SYST0002', 'SYST0003']
    #inputs['infiltration_rate'] = ['Infiltration 0.5', 'Infiltration 0.75']
    #inputs['gen_lighting_gain'] = ['General Lighting 5','General Lighting 10']
    #inputs['computer_gain'] = ['Computers 3','Computers 5']
    #inputs['wall_construction'] = ['STD_WAL2','STD_WAL3']
    #inputs['window_construction'] = ['STD_EXT1','STD_EXT2']
    #inputs['roof_construction'] = ['STD_ROO1', 'STD_ROO2']
    #inputs['floor_construction'] = ['STD_FLO2', 'STD_FLO3']
    #inputs['asp_file'] = ['CAV.asp', 'VAV.asp', 'UFAD.asp']

    ### Define the simulation choice
    # 0 is run_simulation() i.e. Apache
    # 1 is run_compliance_simulation () i.e. UK Part L
    route = 0

    ### Define loads sims (asp_file must be defined)
    # True for ON, False for off. Set to False for UK Compliance
    loads_on = False

    ### Set the model to edit
    #   The Real model is index 0 in the project.models list
    #   The Real, Actual & Proposed models are the same model; actual/proposed room model
    #   data is updated following edits in accordance with relevant compliance rules
    model_index = 0

    # Create dataframe of scenarios
    scenarios_df = utils_parametric.scenarios(inputs)
    # ... optionally export the scenarios
    scenarios_output_name = project_folder + 'Scenarios.xlsx'
    scenarios_df.to_excel(scenarios_output_name)

    # Run parametric simulations
    simulations_output_name = project_folder + 'Para_sim_table_run_12_new_script.csv'
    utils_parametric.simulations( project,
                                    model_index,
                                    route,
                                    loads_on,
                                    scenarios_df,
                                    simulations_output_name,
                                    outputs)
